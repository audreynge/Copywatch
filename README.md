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

This installs the `copywatch` command. Run it from the repo root. Re-run `pip install -e .` after pulling changes that add new top-level modules.

## Run

```bash
copywatch run
```

A Chrome window opens and closes by itself once the search results have loaded. If AliExpress ever shows a bot check, solve it in that window within a minute and the run continues. The rest runs automatically and prints the matches found in this run. The first run downloads the DINOv2 model (~350 MB) and embeds every reference product, which takes several minutes. Later runs only embed new listings and new or changed reference products.

Everything is kept in one SQLite database, `data/copywatch.db`: reference products, every listing ever scraped (with first and last seen dates and the search that found it), their embeddings, and all matches. Results from different searches add up instead of replacing each other. Delete the file to start from scratch.

## Review matches

```bash
copywatch matches --status new          # matches you haven't reviewed
copywatch mark <listing_id> <reference_id> confirmed       # or false_positive
copywatch matches --status confirmed
```

Each match prints its two ids. Your verdicts are never overwritten by later runs, and over time they become a labelled set for tuning the threshold.

To re-check matches without scraping again (for example after changing the threshold): `copywatch flag`

See all options: `copywatch --help`

Run tests: `python -m unittest`

All data goes to `data/` (gitignored).

## Configuration

- Searches: `copywatch run --search "mama elephant stamps" --search "mama elephant dies" --pages 2`, or change `DEFAULT_SEARCHES` and `DEFAULT_PAGES` in `main.py`. Each page has about 60 listings; new listings take about 2.5 seconds each to embed the first time.
- Reference collections (stamps and creative cuts): `REFERENCE_COLLECTIONS` in `ml/preprocessing/clean_reference_data.py`
- Match threshold: `SIMILARITY_THRESHOLD` in `ml/inference/flag_infringements.py`

## Pipeline

1. `scraper/`: scrapes AliExpress search results
2. `ml/preprocessing/clean_reference_data.py`: fetches the shop's reference products
3. `ml/preprocessing/generate_embeddings.py`: downloads and embeds new listings and reference products. Each listing image is also cut into a 2×2 and 3×3 grid, because many listings are collages of several products.
4. `ml/inference/flag_infringements.py`: matches each crop to its single most similar reference, flags it at cosine similarity ≥ 0.85 and saves the match
5. `db.py`: the SQLite database all steps read from and write to

Each step can also be run on its own from the repo root, e.g. `python -m ml.preprocessing.generate_embeddings`.
