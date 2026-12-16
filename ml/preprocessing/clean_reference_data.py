import requests
import pandas as pd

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

  df = pd.DataFrame(rows)
  df.to_csv('data/reference_products.csv', index=False)

if __name__ == '__main__':
  url = 'https://mamaelephant.com/collections/stamps/products.json'
  get_reference_products(url)