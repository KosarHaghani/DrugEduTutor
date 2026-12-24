"""HTML parser for extracting PDF links."""

import re
import logging
from urllib.parse import urljoin, urlparse

logger = logging.getLogger(__name__)


class PDFLinkParser:
    """Extracts PDF links from HTML content."""

    def __init__(self):
        # Pattern to match PDF links in href attributes
        self.pdf_pattern = re.compile(
            r'href=["\']([^"\']*\.pdf[^"\']*)["\']', re.IGNORECASE
        )

    def extract_pdf_links(self, html_content: str, base_url: str) -> list[str]:
        """Extract all PDF links from HTML content."""
        pdf_links = []

        # Find all href attributes that contain .pdf
        matches = self.pdf_pattern.findall(html_content)

        for match in matches:
            # Convert relative URLs to absolute
            absolute_url = urljoin(base_url, match)

            # Only include actual PDF files
            if self._is_pdf_url(absolute_url):
                pdf_links.append(absolute_url)

        logger.info(f"Found {len(pdf_links)} PDF links on {base_url}")
        return pdf_links

    def _is_pdf_url(self, url: str) -> bool:
        """Check if URL points to a PDF file."""
        parsed = urlparse(url)
        path = parsed.path.lower()
        return path.endswith(".pdf")

    def extract_filename_from_url(self, pdf_url: str) -> str:
        """Extract filename from PDF URL."""
        parsed = urlparse(pdf_url)
        filename = parsed.path.split("/")[-1]

        # Clean up the filename
        filename = filename.replace("%20", " ").replace("%", "")

        # Ensure it has .pdf extension
        if not filename.lower().endswith(".pdf"):
            filename += ".pdf"

        return filename
