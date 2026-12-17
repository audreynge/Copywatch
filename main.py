import subprocess
import sys
import argparse

import db
from scraper.parse_aliexpress_products import parse_products
from scraper.scrape import scrape_pages, search_url

# each term is searched on AliExpress, pages 1 to DEFAULT_PAGES
DEFAULT_SEARCHES = [
  'mama elephant cute clear stamps',
  'mama elephant stamps',
  'mama elephant cutting dies',
]
DEFAULT_PAGES = 3

# run as modules (-m) so each step can import db from the repo root
STEPS = [
  'ml.preprocessing.clean_reference_data',
  'ml.preprocessing.generate_embeddings',
  'ml.inference.flag_infringements',
]


def run_step(step):
  # sys.executable runs each step with this same Python, so the venv's packages are used
  subprocess.run([sys.executable, '-m', step], check=True)


def main(searches, pages):
  urls = [search_url(term, page) for term in searches for page in range(1, pages + 1)]
  conn = db.connect()
  total = 0
  for url, html in scrape_pages(urls):
    if html is None:
      continue
    products = parse_products(html)
    db.upsert_listings(conn, products, url)
    conn.commit()
    total += len(products)
  conn.close()
  if not total:
    raise RuntimeError('No listings found on any search page')
  print(f'{total} listing(s) saved from {len(urls)} search page(s), duplicates included')

  for step in STEPS:
    run_step(step)


def show_matches(status):
  matches = db.list_matches(db.connect(), status)
  print(f'{len(matches)} match(es){f" with status {status}" if status else ""}:\n')
  for match in matches:
    print(db.format_match(match))


def mark_match(listing_id, reference_id, status):
  conn = db.connect()
  db.set_match_status(conn, listing_id, reference_id, status)
  conn.commit()
  print(f'Marked listing {listing_id} / reference {reference_id} as {status}')


def cli():
  parser = argparse.ArgumentParser(
    prog="copywatch",
    description="Find copies of an artist's products on AliExpress."
  )
  subcommands = parser.add_subparsers(dest='command', required=True)

  run_parser = subcommands.add_parser('run', help='scrape AliExpress and run the full pipeline')
  run_parser.add_argument('--search', action='append', help='AliExpress search term; repeat for several (default: DEFAULT_SEARCHES in main.py)')
  run_parser.add_argument('--pages', type=int, default=DEFAULT_PAGES, help=f'result pages per search term (default {DEFAULT_PAGES})')

  subcommands.add_parser('flag', help='re-check matches using saved embeddings')

  matches_parser = subcommands.add_parser('matches', help='list saved matches')
  matches_parser.add_argument('--status', choices=db.MATCH_STATUSES, help='only show matches with this status')

  mark_parser = subcommands.add_parser('mark', help='record your verdict on a match')
  mark_parser.add_argument('listing_id')
  mark_parser.add_argument('reference_id')
  mark_parser.add_argument('status', choices=db.MATCH_STATUSES)
  args = parser.parse_args()

  try:
    if args.command == 'run':
      main(args.search or DEFAULT_SEARCHES, args.pages)
    elif args.command == 'flag':
      run_step('ml.inference.flag_infringements')
    elif args.command == 'matches':
      show_matches(args.status)
    elif args.command == 'mark':
      mark_match(args.listing_id, args.reference_id, args.status)
  except Exception as error:
    print(f'Error: {error}', file=sys.stderr)
    sys.exit(1)


if __name__ == '__main__':
  cli()
