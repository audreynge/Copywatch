# Copywatch - Copyright Infringement Detector

Small art businesses often find their designs copied and resold cheaply on third-party sites. Copywatch scrapes AliExpress for lookalike products, pulls the originals from the artist's shop, and compares product images with DINOv2 embeddings to flag likely copies.

## Setup

Requires Python 3.10+ and Google Chrome (`patchright install chrome` installs it if missing).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

This installs the `copywatch` command. Run it from the repo root.

## Run

```bash
copywatch run
```

A Chrome window opens. Pass the bot check, wait for results to load, then press **Enter** in the terminal. The rest runs automatically and prints likely copies. The first run downloads the DINOv2 model (~350 MB) and embeds every reference product, which takes several minutes. Later runs reuse the saved reference embeddings (`data/reference_embeddings.npz`) and only embed new or changed products. Delete that file to rebuild them from scratch.

To re-check matches without scraping again: `copywatch flag`

See all options: `copywatch --help`

Run tests: `python -m unittest`

All outputs go to `data/` (gitignored).

## Configuration

- Search URL: `copywatch run --url <url>`, or change the default `ALIEXPRESS_URL` in `main.py`
- Reference collections (stamps and creative cuts): `REFERENCE_COLLECTIONS` in `ml/preprocessing/clean_reference_data.py`
- Match threshold: `SIMILARITY_THRESHOLD` in `ml/inference/flag_infringements.py`

## Pipeline

1. `scraper/`: scrapes AliExpress search results
2. `ml/preprocessing/`: fetches reference products, cleans data, downloads full-size listing images, generates embeddings. Each listing image is also cut into a 2×2 and 3×3 grid, because many listings are collages of several products.
3. `ml/inference/flag_infringements.py`: matches each crop to its single most similar reference and flags it at cosine similarity ≥ 0.85
