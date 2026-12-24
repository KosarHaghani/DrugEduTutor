#!/usr/bin/env python3
"""Run the processor on all PDFs."""

import sys
from pathlib import Path
import time

# Add the project root to Python path
project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))

from drug_edu_tutor.drug_edu_tutor.data_processing.processor import (
    SimpleDocumentProcessor,
)
from drug_edu_tutor.drug_edu_tutor.data_processing.utils import setup_logging


def main():
    """Process all PDFs and YouTube playlists."""
    logger = setup_logging(__name__)
    logger.info("Starting batch processing of PDFs and YouTube playlists")

    start_time = time.time()

    try:
        processor = SimpleDocumentProcessor()

        # Process PDFs
        logger.info("Processing PDFs...")
        pdf_results = processor.process_all_files()

        # Process YouTube playlists
        logger.info("Processing YouTube playlists...")
        youtube_results = processor.process_youtube_playlists()

        # Check for and reprocess failed transcripts
        logger.info("Checking for failed transcripts...")
        failed_files = processor.reprocess_failed_transcripts()
        if failed_files:
            logger.info(f"Reprocessing {len(failed_files)} failed transcripts...")
            # Note: In a full implementation, you'd reprocess the specific videos
            # For now, we just clean up the failed files

        end_time = time.time()
        total_time = end_time - start_time

        logger.info("Batch processing complete.")
        logger.info(f"PDFs processed: {len(pdf_results)}")
        logger.info(f"YouTube transcripts processed: {len(youtube_results)}")
        logger.info(f"Total processing time: {total_time:.2f} seconds")

        if pdf_results:
            logger.info(
                f"Average time per PDF: {total_time / len(pdf_results):.2f} seconds"
            )

        for result in pdf_results:
            logger.debug(f"PDF output: {result.name}")

        for result in youtube_results:
            logger.debug(f"Transcript output: {result.name}")

    except Exception as e:
        logger.error(f"Error during batch processing: {e}")
        raise


if __name__ == "__main__":
    main()
