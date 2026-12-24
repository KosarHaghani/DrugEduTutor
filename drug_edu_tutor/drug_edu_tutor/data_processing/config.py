"""Configuration settings for document processing pipeline."""

from pathlib import Path

# Base paths - use absolute paths
BASE_DIR = Path("/Users/zahra.kolagar/Desktop/DrugEduTutor")
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MD_OUTPUT_DIR = PROCESSED_DIR / "pdf_md"
TRANSCRIPTS_OUTPUT_DIR = PROCESSED_DIR / "transcripts_md"

# Supported file extensions
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".doc", ".txt"}

# Logging
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
