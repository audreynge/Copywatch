from patchright.sync_api import TimeoutError as PlaywrightTimeoutError, sync_playwright
from scraper.parse_aliexpress_products import PRODUCT_CARD_SELECTOR

# Reusing one profile keeps the cookies from a passed bot check, so later runs get fewer checks.
PROFILE_DIR = 'data/browser_profile'

# long enough to solve a bot check by hand in the open window, if one ever appears
RESULTS_TIMEOUT_MS = 60_000


def scrape_html(url: str) -> str:
  """
  Opens the URL in a real Chrome window, waits for the search results to load,
  then returns the page HTML.
  """
  with sync_playwright() as p:
    # Patchright's stealth setup: real Chrome, visible window, no custom headers or viewport.
    context = p.chromium.launch_persistent_context(
      user_data_dir=PROFILE_DIR,
      channel='chrome',
      headless=False,
      no_viewport=True,
    )
    page = context.new_page()
    page.goto(url, wait_until='domcontentloaded')

    try:
      page.wait_for_selector(PRODUCT_CARD_SELECTOR, timeout=RESULTS_TIMEOUT_MS)
    except PlaywrightTimeoutError:
      context.close()
      raise RuntimeError(
        f'No search results appeared within {RESULTS_TIMEOUT_MS // 1000}s. '
        'AliExpress may be showing a bot check: run again and solve it in the browser window.'
      )

    # trigger lazy loading with scrolling
    page.evaluate('window.scrollTo(0, document.body.scrollHeight)')
    page.wait_for_timeout(1000)

    html = page.content()
    print('Page scraped successfully')
    context.close()

  return html
