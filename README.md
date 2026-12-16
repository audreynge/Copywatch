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

A Chrome window opens. Pass the bot check, wait for results to load, then press **Enter** in the terminal. The rest runs automatically and prints likely copies. The first run downloads the DINOv2 model (~350 MB).

To re-check matches without scraping again: `copywatch flag`

See all options: `copywatch --help`

Run tests: `python -m unittest discover scraper`

All outputs go to `data/` (gitignored).

## Configuration

- Search URL: `copywatch run --url <url>`, or change the default `ALIEXPRESS_URL` in `main.py`
- Reference shop: `url` in `ml/preprocessing/clean_reference_data.py`
- Match threshold: `SIMILARITY_THRESHOLD` in `ml/inference/flag_infringements.py`

## Pipeline

1. `scraper/`: scrapes AliExpress search results
2. `ml/preprocessing/`: fetches reference products, cleans data, downloads images, generates embeddings
3. `ml/inference/flag_infringements.py`: flags pairs with cosine similarity ≥ 0.85
