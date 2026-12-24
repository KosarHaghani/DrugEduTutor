"""Main entry point for the PDF scraping system."""

import logging
import sys

from .pipeline import ScrapingPipeline

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler("scraping.log")],
)

logger = logging.getLogger(__name__)


def main():
    """Main function to run the scraping pipeline."""
    try:
        logger.info("Starting PDF scraping system")

        pipeline = ScrapingPipeline()
        pipeline.run()

        logger.info("Scraping completed successfully")

    except KeyboardInterrupt:
        logger.info("Scraping interrupted by user")
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

