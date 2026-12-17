import os
import numpy as np
import pandas as pd
from PIL import Image
import pillow_avif
import torch
from transformers import AutoImageProcessor, AutoModel

device = "cuda" if torch.cuda.is_available() else "cpu"

# use DINOv2 for fine grained image embeddings
model_name = "facebook/dinov2-base"
processor = AutoImageProcessor.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name).to(device)
model.eval()

def generate_embedding(image_path: str):
    """
    Loads an image and returns a 1D embedding vector.
    """
    image = Image.open(image_path)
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
    labels, crops = zip(*crop_image(Image.open(image_path).convert('RGB')))
    inputs = processor(images=list(crops), return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    return list(labels), outputs.last_hidden_state[:, 0, :].cpu().numpy()


if __name__ == "__main__":
    candidate_images_dir = 'data/candidate_images'
    reference_images_dir = 'data/reference_images'

    candidate_embeddings = []
    reference_embeddings = []

    candidate_images = sorted([f for f in os.listdir(candidate_images_dir)])
    reference_images = sorted([f for f in os.listdir(reference_images_dir)])

    candidate_crops = []
    for i in candidate_images:
        path = os.path.join(candidate_images_dir, i)
        labels, embeddings = generate_crop_embeddings(path)
        candidate_embeddings.extend(embeddings)
        candidate_crops.extend({'candidate_id': os.path.splitext(i)[0], 'crop': label} for label in labels)

    for i in reference_images:
        path = os.path.join(reference_images_dir, i)
        reference_embeddings.append(generate_embedding(path))

    candidate_embeddings = np.array(candidate_embeddings)
    reference_embeddings = np.array(reference_embeddings)

    np.save('data/candidate_embeddings.npy', candidate_embeddings)
    # one row per embedding row, so matches can be traced back to their listing and tile
    pd.DataFrame(candidate_crops).to_csv('data/candidate_crops.csv', index=False)
    np.save('data/reference_embeddings.npy', reference_embeddings)