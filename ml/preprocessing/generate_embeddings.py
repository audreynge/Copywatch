import functools
import io
import os
import numpy as np
import pandas as pd
import requests
from PIL import Image
import pillow_avif
import torch
from transformers import AutoImageProcessor, AutoModel

device = "cuda" if torch.cuda.is_available() else "cpu"

# use DINOv2 for fine grained image embeddings
model_name = "facebook/dinov2-base"

# saved between runs so unchanged reference products aren't downloaded and embedded again
REFERENCE_EMBEDDINGS_PATH = 'data/reference_embeddings.npz'


@functools.cache
def load_model():
    """
    Loads DINOv2 once, on first use, so runs where every reference is saved stay fast to start.
    """
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()
    return processor, model


def generate_embedding(image: Image.Image):
    """
    Returns a 1D embedding vector for an image.
    """
    processor, model = load_model()
    inputs = processor(images=image, return_tensors="pt").to(device)

    # generate embeddings
    with torch.no_grad():
        outputs = model(**inputs)

    # CLS token embedding usually used as img representation
    # last_hidden_state (1, num_patches+1, 768) -> contains CLS token at idx 0
    embedding = outputs.last_hidden_state[:, 0, :].squeeze() # squeeze gives tensor of shape (768,)
    return embedding.cpu().numpy()


# collage listings put several products in one image, so candidates are also compared tile by tile
CROP_GRIDS = (1, 2, 3)

def crop_image(image: Image.Image) -> list[tuple[str, Image.Image]]:
    """
    Returns (label, crop) pairs: the whole image, then its 2x2 and 3x3 grid cells.
    """
    width, height = image.size
    crops = []
    for n in CROP_GRIDS:
        for row in range(n):
            for col in range(n):
                label = 'whole' if n == 1 else f'{n}x{n} r{row}c{col}'
                box = (col * width // n, row * height // n, (col + 1) * width // n, (row + 1) * height // n)
                crops.append((label, image.crop(box)))
    return crops


def generate_crop_embeddings(image_path: str) -> tuple[list[str], np.ndarray]:
    """
    Loads an image and returns the crop labels and one embedding per crop.
    """
    processor, model = load_model()
    labels, crops = zip(*crop_image(Image.open(image_path).convert('RGB')))
    inputs = processor(images=list(crops), return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    return list(labels), outputs.last_hidden_state[:, 0, :].cpu().numpy()


def download_image(url: str) -> Image.Image:
    res = requests.get(url, timeout=20)
    res.raise_for_status()
    return Image.open(io.BytesIO(res.content))


def embed_references(image_urls: list[str], saved: dict) -> tuple[np.ndarray, int]:
    """
    Returns one embedding per image URL, in order, and how many had to be embedded.
    URLs found in saved (image URL -> embedding) are reused. The shop's image URLs
    carry a version number, so a replaced photo gets a new URL and is embedded again.
    """
    embeddings = []
    new = 0
    for url in image_urls:
        if url not in saved:
            saved[url] = generate_embedding(download_image(url))
            new += 1
        embeddings.append(saved[url])
    return np.array(embeddings), new


def load_saved_reference_embeddings() -> dict:
    if not os.path.exists(REFERENCE_EMBEDDINGS_PATH):
        return {}
    saved = np.load(REFERENCE_EMBEDDINGS_PATH)
    return dict(zip(saved['image_urls'], saved['embeddings']))


if __name__ == "__main__":
    candidate_images_dir = 'data/candidate_images'

    candidate_embeddings = []
    candidate_images = sorted([f for f in os.listdir(candidate_images_dir)])

    candidate_crops = []
    for i in candidate_images:
        path = os.path.join(candidate_images_dir, i)
        labels, embeddings = generate_crop_embeddings(path)
        candidate_embeddings.extend(embeddings)
        candidate_crops.extend({'candidate_id': os.path.splitext(i)[0], 'crop': label} for label in labels)

    np.save('data/candidate_embeddings.npy', np.array(candidate_embeddings))
    # one row per embedding row, so matches can be traced back to their listing and tile
    pd.DataFrame(candidate_crops).to_csv('data/candidate_crops.csv', index=False)

    references = pd.read_csv('data/reference_products.csv', dtype=str)
    reference_embeddings, new = embed_references(list(references['image_url']), load_saved_reference_embeddings())
    print(f'Reference embeddings: {new} new, {len(references) - new} reused')
    # only current products are saved, so removed products drop out
    np.savez(
        REFERENCE_EMBEDDINGS_PATH,
        product_ids=references['product_id'].to_numpy(dtype=str),
        image_urls=references['image_url'].to_numpy(dtype=str),
        embeddings=reference_embeddings,
    )