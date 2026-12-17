import unittest
from scraper.parse_aliexpress_products import full_size_image_url, parse_products


class ParseProductsTest(unittest.TestCase):
  def test_parses_cards_and_skips_duplicates_and_incomplete(self):
    html = '''
      <a class="search-card-item" href="//www.aliexpress.us/item/111.html"><img src="//img/a.jpg" alt=" Stamp A "></a>
      <a class="search-card-item" href="/item/111.html"><img src="//img/dup.jpg" alt="Duplicate"></a>
      <a class="search-card-item" href="https://www.aliexpress.us/product/222" title="Stamp B"><img data-src="https://img/b.jpg"></a>
      <a class="search-card-item" href="/item/333.html"><img alt="No image"></a>
      <a class="search-card-item" href="/item/555.html"><img src="https://img/e.jpg_480x480q75.jpg_.avif" alt="Relative"></a>
      <a class="search-card-item" href="/store/444"><img src="//img/c.jpg" alt="No id"></a>
    '''
    self.assertEqual(parse_products(html), [
      {
        'product_id': '111',
        'title': 'Stamp A',
        'image_url': 'https://img/a.jpg',
        'url': 'https://www.aliexpress.us/item/111.html',
      },
      {
        'product_id': '222',
        'title': 'Stamp B',
        'image_url': 'https://img/b.jpg',
        'url': 'https://www.aliexpress.us/product/222',
      },
      {
        'product_id': '555',
        'title': 'Relative',
        'image_url': 'https://img/e.jpg',
        'url': 'https://www.aliexpress.com/item/555.html',
      },
    ])

  def test_full_size_image_url_strips_thumbnail_suffix(self):
    self.assertEqual(full_size_image_url('https://ae-pic-a1.aliexpress-media.com/kf/Sa3.jpg_480x480q75.jpg_.avif'), 'https://ae-pic-a1.aliexpress-media.com/kf/Sa3.jpg')
    self.assertEqual(full_size_image_url('https://ae-pic-a1.aliexpress-media.com/kf/Sf9.png_480x480.png_.avif'), 'https://ae-pic-a1.aliexpress-media.com/kf/Sf9.png')
    self.assertEqual(full_size_image_url('https://img/plain.jpg'), 'https://img/plain.jpg')


if __name__ == '__main__':
  unittest.main()
