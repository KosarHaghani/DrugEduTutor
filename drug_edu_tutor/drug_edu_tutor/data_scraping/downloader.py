"""HTTP downloader with rate limiting and error handling."""

import requests
import time
import random
import logging
from urllib.parse import urljoin
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.common.by import By
from webdriver_manager.chrome import ChromeDriverManager

from . import config

logger = logging.getLogger(__name__)


class PDFDownloader:
    """Handles downloading PDFs with proper rate limiting using Selenium."""

    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update(config.HEADERS)
        self.session.headers.update({"User-Agent": config.USER_AGENT})
        self.last_request_time = 0
        self.driver = None
        self._setup_selenium()

    def _rate_limit(self):
        """Ensure we don't make requests too quickly."""
        current_time = time.time()
        time_since_last = current_time - self.last_request_time

        if time_since_last < config.REQUEST_DELAY:
            # Add random jitter to make it look more human
            jitter = random.uniform(0.5, 1.5)
            sleep_time = config.REQUEST_DELAY - time_since_last + jitter
            time.sleep(sleep_time)

        self.last_request_time = time.time()

    def _setup_selenium(self):
        """Setup Selenium WebDriver with Chrome options."""
        try:
            chrome_options = Options()
            chrome_options.add_argument("--headless")  # Run in background
            chrome_options.add_argument("--no-sandbox")
            chrome_options.add_argument("--disable-dev-shm-usage")
            chrome_options.add_argument("--disable-gpu")
            chrome_options.add_argument("--window-size=1920,1080")
            chrome_options.add_argument(f"--user-agent={config.USER_AGENT}")

            # Disable images and CSS for faster loading
            prefs = {
                "profile.managed_default_content_settings.images": 2,
                "profile.default_content_setting_values.notifications": 2,
            }
            chrome_options.add_experimental_option("prefs", prefs)

            service = Service(ChromeDriverManager().install())
            self.driver = webdriver.Chrome(service=service, options=chrome_options)
            logger.info("Selenium WebDriver initialized successfully")

        except Exception as e:
            logger.error(f"Failed to initialize Selenium WebDriver: {e}")
            self.driver = None

    def get_page_content(self, url: str) -> str | None:
        """Fetch HTML content from a URL using Selenium."""
        self._rate_limit()

        if not self.driver:
            logger.error("Selenium WebDriver not initialized")
            return None

        try:
            self.driver.get(url)

            # Wait for page to load
            WebDriverWait(self.driver, 10).until(
                EC.presence_of_element_located((By.TAG_NAME, "body"))
            )

            # Get page source
            page_source = self.driver.page_source
            logger.info(f"Successfully fetched content from {url}")
            return page_source

        except Exception as e:
            logger.error(f"Failed to fetch {url} with Selenium: {e}")
            return None

    def download_pdf(self, pdf_url: str, filename: str) -> bool:
        """Download a PDF file using Selenium."""
        self._rate_limit()

        if not self.driver:
            logger.error("Selenium WebDriver not initialized")
            return False

        try:
            # Navigate to PDF URL
            self.driver.get(pdf_url)

            # Wait a bit for the PDF to load
            time.sleep(2)

            # Get the page source to check if it's actually a PDF
            page_source = self.driver.page_source

            # If it's a PDF, the page source will be minimal or contain PDF content
            if len(page_source) < 1000:  # PDFs typically have minimal HTML
                # Try to get the PDF content via JavaScript
                try:
                    # Execute JavaScript to get the PDF content
                    pdf_content = self.driver.execute_script("""
                        return document.body.innerText || document.body.textContent || '';
                    """)

                    if pdf_content and len(pdf_content) > 100:
                        # Save the content
                        file_path = config.RAW_DIR / filename
                        file_path.parent.mkdir(parents=True, exist_ok=True)

                        with open(file_path, "w", encoding="utf-8") as f:
                            f.write(pdf_content)

                        logger.info(f"Downloaded {filename} (text content)")
                        return True
                except Exception as e:
                    logger.warning(f"Could not extract PDF content: {e}")

            # Fallback: try to download via requests with the session cookies from Selenium
            cookies = self.driver.get_cookies()
            session_cookies = {cookie["name"]: cookie["value"] for cookie in cookies}

            response = self.session.get(
                pdf_url, cookies=session_cookies, timeout=config.TIMEOUT
            )
            response.raise_for_status()

            # Check if it's actually a PDF
            content_type = response.headers.get("content-type", "")
            if "pdf" not in content_type.lower():
                logger.warning(f"URL {pdf_url} doesn't appear to be a PDF")
                return False

            # Save the file
            file_path = config.RAW_DIR / filename
            file_path.parent.mkdir(parents=True, exist_ok=True)

            with open(file_path, "wb") as f:
                f.write(response.content)

            logger.info(f"Downloaded {filename} ({len(response.content)} bytes)")
            return True

        except Exception as e:
            logger.error(f"Failed to download {pdf_url}: {e}")
            return False

    def normalize_url(self, url: str, base_url: str) -> str:
        """Convert relative URLs to absolute URLs."""
        return urljoin(base_url, url)

    def close(self):
        """Close the Selenium WebDriver."""
        if self.driver:
            self.driver.quit()
            logger.info("Selenium WebDriver closed")
