from patchright.sync_api import sync_playwright

# Reusing one profile keeps the cookies from a passed bot check, so later runs get fewer checks.
PROFILE_DIR = 'data/browser_profile'


def scrape_html(url: str) -> str:
  """
  Opens the URL in a real Chrome window, waits for the user to pass the bot check,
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

    print('\nPlease complete the bot check in the browser window.')
    input('\nPress Enter in the terminal once you have completed the bot check and the page has loaded.\n')
    page.wait_for_timeout(2000)

    # trigger lazy loading with scrolling
    page.evaluate('window.scrollTo(0, document.body.scrollHeight)')
    page.wait_for_timeout(1000)

    html = page.content()
    print('Page scraped successfully')
    context.close()

  return html
