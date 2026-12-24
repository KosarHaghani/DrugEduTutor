"""Manages CSV metadata for scraped PDFs."""

import csv
import logging

from . import config
from .models import PDFMetadata

logger = logging.getLogger(__name__)


class MetadataManager:
    """Handles reading and writing metadata CSV file."""

    def __init__(self):
        self.csv_path = config.METADATA_FILE
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_csv_exists()

    def _ensure_csv_exists(self):
        """Create CSV file with headers if it doesn't exist."""
        if not self.csv_path.exists():
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(config.CSV_COLUMNS)
            logger.info(f"Created metadata file: {self.csv_path}")

    def load_existing_urls(self) -> set[str]:
        """Load all previously processed URLs."""
        processed_urls = set()

        if not self.csv_path.exists():
            return processed_urls

        try:
            with open(self.csv_path, "r", encoding="utf-8") as f:
                reader = csv.reader(f)
                next(reader)  # Skip header

                for row in reader:
                    if len(row) >= 2:
                        processed_urls.add(row[1])  # source_url column

            logger.info(f"Loaded {len(processed_urls)} existing URLs from metadata")
            return processed_urls

        except Exception as e:
            logger.error(f"Error reading metadata file: {e}")
            return set()

    def add_metadata(self, metadata: PDFMetadata):
        """Add new metadata entry to CSV."""
        try:
            with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(metadata.to_csv_row())

            logger.info(f"Added metadata for {metadata.filename}")

        except Exception as e:
            logger.error(f"Error writing metadata: {e}")

    def is_already_processed(self, url: str) -> bool:
        """Check if URL has already been processed."""
        existing_urls = self.load_existing_urls()
        return url in existing_urls

    def get_file_size(self, filename: str) -> int:
        """Get file size in bytes."""
        file_path = config.RAW_DIR / filename
        if file_path.exists():
            return file_path.stat().st_size
        return 0
