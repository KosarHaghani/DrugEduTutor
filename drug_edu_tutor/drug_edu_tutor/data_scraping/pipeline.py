"""Main pipeline that orchestrates the PDF scraping process."""

import logging
from datetime import datetime

from . import config
from .models import PDFMetadata
from .downloader import PDFDownloader
from .parser import PDFLinkParser
from .metadata_manager import MetadataManager

logger = logging.getLogger(__name__)


class ScrapingPipeline:
    """Main pipeline for scraping PDFs from URLs."""

    def __init__(self):
        self.downloader = PDFDownloader()
        self.parser = PDFLinkParser()
        self.metadata_manager = MetadataManager()
        self.processed_urls = self.metadata_manager.load_existing_urls()

    def run(self):
        """Run the complete scraping pipeline."""
        logger.info("Starting PDF scraping pipeline")

        # Read URLs from links.txt
        urls = self._read_urls()
        if not urls:
            logger.warning("No URLs found in links.txt")
            return

        logger.info(f"Processing {len(urls)} URLs")

        # Process each URL
        for url in urls:
            self._process_url(url)

        logger.info("Pipeline completed")

        # Close the downloader to clean up resources
        self.downloader.close()

    def _read_urls(self) -> list[str]:
        """Read URLs from links.txt file."""
        urls = []

        if not config.LINKS_FILE.exists():
            logger.error(f"Links file not found: {config.LINKS_FILE}")
            return urls

        try:
            with open(config.LINKS_FILE, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#"):
                        urls.append(line)

            logger.info(f"Read {len(urls)} URLs from {config.LINKS_FILE}")

        except Exception as e:
            logger.error(f"Error reading links file: {e}")

        return urls

    def _process_url(self, url: str):
        """Process a single URL."""
        logger.info(f"Processing URL: {url}")

        # Check if already processed
        if url in self.processed_urls:
            logger.info(f"URL already processed: {url}")
            return

        # Fetch page content
        html_content = self.downloader.get_page_content(url)
        if not html_content:
            logger.error(f"Failed to fetch content from {url}")
            return

        # Extract PDF links
        pdf_links = self.parser.extract_pdf_links(html_content, url)
        if not pdf_links:
            logger.info(f"No PDF links found on {url}")
            return

        # Download each PDF
        downloaded_count = 0
        for pdf_url in pdf_links:
            if self._download_pdf(pdf_url, url):
                downloaded_count += 1

        logger.info(f"Downloaded {downloaded_count}/{len(pdf_links)} PDFs from {url}")

    def _download_pdf(self, pdf_url: str, source_url: str) -> bool:
        """Download a single PDF and update metadata."""
        filename = self.parser.extract_filename_from_url(pdf_url)

        # Check if file already exists
        file_path = config.RAW_DIR / filename
        if file_path.exists():
            logger.info(f"PDF already exists: {filename}")
            return True

        # Download the PDF
        success = self.downloader.download_pdf(pdf_url, filename)

        # Update metadata
        file_size = self.metadata_manager.get_file_size(filename)
        status = "success" if success else "failed"

        metadata = PDFMetadata(
            filename=filename,
            source_url=source_url,
            scraped_at=datetime.now(),
            file_size=file_size,
            status=status,
        )

        self.metadata_manager.add_metadata(metadata)

        if success:
            self.processed_urls.add(source_url)
            logger.info(f"Successfully downloaded: {filename}")
        else:
            logger.error(f"Failed to download: {filename}")

        return success
