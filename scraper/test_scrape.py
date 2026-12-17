import unittest
from scraper.scrape import search_url


class SearchUrlTest(unittest.TestCase):
  def test_builds_the_same_url_as_the_aliexpress_search_box(self):
    self.assertEqual(
      search_url('mama elephant cute clear stamps', 1),
      'https://www.aliexpress.us/w/wholesale-mama-elephant-cute-clear-stamps.html?page=1&g=y&SearchText=mama+elephant+cute+clear+stamps',
    )

  def test_page_number_and_special_characters(self):
    self.assertEqual(
      search_url(' Mama Elephant & Dies ', 3),
      'https://www.aliexpress.us/w/wholesale-mama-elephant-%26-dies.html?page=3&g=y&SearchText=Mama+Elephant+%26+Dies',
    )


if __name__ == '__main__':
  unittest.main()
