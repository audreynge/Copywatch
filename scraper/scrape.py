import random
from urllib.parse import quote, quote_plus
from patchright.sync_api import TimeoutError as PlaywrightTimeoutError, sync_playwright
from scraper.parse_aliexpress_products import PRODUCT_CARD_SELECTOR

# Reusing one profile keeps the cookies from a passed bot check, so later runs get fewer checks.
PROFILE_DIR = 'data/browser_profile'

# long enough to solve a bot check by hand in the open window, if one ever appears
RESULTS_TIMEOUT_MS = 60_000

# AliExpress only renders product cards near the visible part of the page, so the page is scrolled
# in steps until no new cards appear (about 60 per page)
SCROLL_STEP_PX = 800
SCROLL_PAUSE_MS = 700
MAX_SCROLL_STEPS = 40


def search_url(term: str, page: int) -> str:
  """
  Builds an AliExpress search results URL for a search term and page number (from 1).
  """
  slug = quote(term.strip().lower().replace(' ', '-'))
  return f'https://www.aliexpress.us/w/wholesale-{slug}.html?page={page}&g=y&SearchText={quote_plus(term.strip())}'


def load_all_results(page) -> int:
  """
  Scrolls down until the number of product cards stops growing at the bottom of the page.
  Returns the number of cards loaded.
  """
  count = page.locator(PRODUCT_CARD_SELECTOR).count()
  unchanged_steps = 0
  for _ in range(MAX_SCROLL_STEPS):
    page.mouse.wheel(0, SCROLL_STEP_PX)
    page.wait_for_timeout(SCROLL_PAUSE_MS)
    new_count = page.locator(PRODUCT_CARD_SELECTOR).count()
    at_bottom = page.evaluate('window.innerHeight + window.scrollY >= document.body.scrollHeight - 5')
    unchanged_steps = unchanged_steps + 1 if new_count == count and at_bottom else 0
    count = new_count
    if unchanged_steps >= 3:
      break
  return count


def scrape_pages(urls: list[str]) -> list[tuple[str, str | None]]:
  """
  Opens each search URL in turn in one real Chrome window and returns (url, html) pairs.
  html is None for a page where no results appeared, such as a page past the last one.
  """
  results = []
  with sync_playwright() as p:
    # Patchright's stealth setup: real Chrome, visible window, no custom headers or viewport.
    context = p.chromium.launch_persistent_context(
      user_data_dir=PROFILE_DIR,
      channel='chrome',
      headless=False,
      no_viewport=True,
    )
    page = context.new_page()
    for i, url in enumerate(urls):
      if i:
        # a short, irregular pause between pages looks less like a bot
        page.wait_for_timeout(random.randint(2000, 5000))
      page.goto(url, wait_until='domcontentloaded')
      try:
        page.wait_for_selector(PRODUCT_CARD_SELECTOR, timeout=RESULTS_TIMEOUT_MS)
      except PlaywrightTimeoutError:
        print(f'No results within {RESULTS_TIMEOUT_MS // 1000}s (past the last page, or a bot check): {url}')
        results.append((url, None))
        continue
      print(f'Loaded {load_all_results(page)} product cards: {url}')
      results.append((url, page.content()))
    context.close()

  return results
