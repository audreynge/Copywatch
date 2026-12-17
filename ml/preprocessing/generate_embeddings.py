import functools
import io
import numpy as np
import requests
from PIL import Image
import pillow_avif
import torch
from transformers import AutoImageProcessor, AutoModel
import db

device = "cuda" if torch.cuda.is_available() else "cpu"

# use DINOv2 for fine grained image embeddings
model_name = "facebook/dinov2-base"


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


def generate_crop_embeddings(image: Image.Image) -> tuple[list[str], np.ndarray]:
    """
    Returns the crop labels of an image and one embedding per crop.
    """
    processor, model = load_model()
    labels, crops = zip(*crop_image(image.convert('RGB')))
    inputs = processor(images=list(crops), return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    return list(labels), outputs.last_hidden_state[:, 0, :].cpu().numpy()


def download_image(url: str) -> Image.Image:
    res = requests.get(url, timeout=20)
    res.raise_for_status()
    return Image.open(io.BytesIO(res.content))


if __name__ == "__main__":
    # embeddings are saved, so only new listings and new or changed reference photos are embedded
    conn = db.connect()

    listings = db.listings_needing_crops(conn)
    for listing in listings:
        labels, embeddings = generate_crop_embeddings(download_image(listing['image_url']))
        db.save_listing_crops(conn, listing['listing_id'], listing['image_url'], labels, embeddings)
        conn.commit()

    references = db.references_needing_embeddings(conn)
    for reference in references:
        db.save_reference_embedding(conn, reference['product_id'], generate_embedding(download_image(reference['image_url'])))
        conn.commit()  # after each one, so an interrupted first run keeps its progress

    print(f'Embedded {len(listings)} new listing(s) and {len(references)} new reference product(s)')
