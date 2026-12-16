import json
import os
import subprocess
import sys
import argparse

from scraper.parse_aliexpress_products import parse_products
from scraper.scrape import scrape_html

ALIEXPRESS_URL = 'https://www.aliexpress.us/w/wholesale-mama-elephant-cute-clear-stamps.html?page=1&g=y&SearchText=mama+elephant+cute+clear+stamps'

STEPS = [
  'ml/preprocessing/clean_reference_data.py',
  'ml/preprocessing/clean_candidate_data.py',
  'ml/preprocessing/download_images.py',
  'ml/preprocessing/generate_embeddings.py',
  'ml/inference/flag_infringements.py',
]


def main(url):
  products = parse_products(scrape_html(url))
  os.makedirs('data', exist_ok=True)
  with open('data/products_raw_aliexpress.json', 'w') as f:
    json.dump(products, f, indent=2)

  for step in STEPS:
    # sys.executable runs each step with this same Python, so the venv's packages are used
    subprocess.run([sys.executable, step], check=True)


def cli():
  parser = argparse.ArgumentParser(
    prog="copywatch",
    description="Find copies of an artist's products on AliExpress."
  )
  subcommands = parser.add_subparsers(dest='command', required=True)

  run_parser = subcommands.add_parser('run', help='scrape AliExpress and run the full pipeline')
  run_parser.add_argument('--url', default=ALIEXPRESS_URL, help='AliExpress search URL (mamaelephant)')

  subcommands.add_parser('flag', help='re-check matches using saved embeddings')
  args = parser.parse_args()

  try:
    if args.command == 'run':
      main(args.url)
    elif args.command == 'flag':
      subprocess.run([sys.executable, 'ml/inference/flag_infringements.py'], check=True)
  except Exception as error:
    print(f'Error: {error}', file=sys.stderr)
    sys.exit(1)


if __name__ == '__main__':
  cli()
