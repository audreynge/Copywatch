import requests
import db

REFERENCE_COLLECTIONS = [
  'https://mamaelephant.com/collections/stamps/products.json',
  'https://mamaelephant.com/collections/creative-cuts/products.json',
]

def get_reference_products(url: str) -> list[dict]:
  # the feed returns at most 250 products per page. page through until one comes back empty
  products = []
  page = 1
  while True:
    res = requests.get(url, params={'limit': 250, 'page': page}, timeout=10)
    res.raise_for_status()
    batch = res.json().get('products', [])
    if not batch:
      break
    products.extend(batch)
    page += 1

  rows = []

  for product in products:
    images = product.get('images', [])
    if not images:
      continue
    first_image_url = images[0].get('src', '')

    rows.append({
      'product_id': product.get('id'),
      'title': product.get('title'),
      'image_url': first_image_url,
      'url': f'https://mamaelephant.com/products/{product.get("handle")}'
    })

  return rows

if __name__ == '__main__':
  rows = [row for url in REFERENCE_COLLECTIONS for row in get_reference_products(url)]
  conn = db.connect()
  # a product in more than one collection is simply updated twice
  db.upsert_references(conn, rows)
  conn.commit()
  print(f'Reference products: {len(rows)} fetched')
