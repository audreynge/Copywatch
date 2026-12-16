import re
from bs4 import BeautifulSoup


def parse_products(html: str) -> list[dict]:
  """
  Parses an AliExpress search results page into a list of products
  with product_id, title, image_url and url.
  """
  soup = BeautifulSoup(html, 'html.parser')
  products = []
  seen_ids = set()

  for card in soup.select('a.search-card-item'):
    href = card.get('href', '')

    match = re.search(r'item/(\d+)\.html', href) or re.search(r'product/(\d+)', href)
    product_id = match.group(1) if match else ''
    if not product_id or product_id in seen_ids:
      continue
    seen_ids.add(product_id)

    img = card.find('img')
    image_url = (img.get('src') or img.get('data-src') or '') if img else ''
    title = (img.get('alt') if img else None) or card.get('title') or ''

    if href.startswith('//'):
      url = f'https:{href}'
    elif href.startswith('http'):
      url = href
    else:
      url = f'https://www.aliexpress.com{href}'

    if title and image_url:
      products.append({
        'product_id': product_id,
        'title': title.strip(),
        'image_url': f'https:{image_url}' if image_url.startswith('//') else image_url,
        'url': url,
      })

  return products
