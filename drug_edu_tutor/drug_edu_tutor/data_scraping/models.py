"""Data models for the PDF scraping system."""

from datetime import datetime


class PDFMetadata:
    """Simple data class for PDF metadata."""

    def __init__(
        self,
        filename: str,
        source_url: str,
        scraped_at: datetime,
        file_size: int,
        status: str,
    ):
        self.filename = filename
        self.source_url = source_url
        self.scraped_at = scraped_at
        self.file_size = file_size
        self.status = status

    def to_csv_row(self) -> list[str]:
        """Convert to CSV row format."""
        return [
            self.filename,
            self.source_url,
            self.scraped_at.isoformat(),
            str(self.file_size),
            self.status,
        ]

    @classmethod
    def from_csv_row(cls, row: list[str]) -> "PDFMetadata":
        """Create from CSV row."""
        return cls(
            filename=row[0],
            source_url=row[1],
            scraped_at=datetime.fromisoformat(row[2]),
            file_size=int(row[3]),
            status=row[4],
        )


class ScrapingResult:
    """Result of processing a single URL."""

    def __init__(
        self, url: str, pdfs_found: list[str], status: str, error_message: str = None
    ):
        self.url = url
        self.pdfs_found = pdfs_found
        self.status = status
        self.error_message = error_message
