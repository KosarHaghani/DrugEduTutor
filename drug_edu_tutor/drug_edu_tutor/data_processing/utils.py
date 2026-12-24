"""Utility functions for document processing pipeline."""

import logging
from pathlib import Path
from typing import Iterator

from drug_edu_tutor.drug_edu_tutor.data_processing.config import (
    LOG_FORMAT,
    LOG_LEVEL,
    RAW_DIR,
    SUPPORTED_EXTENSIONS,
)


def setup_logging(name: str) -> logging.Logger:
    """Set up logging configuration."""
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, LOG_LEVEL))

    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(LOG_FORMAT)
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger


def get_input_files() -> Iterator[Path]:
    """Get all supported files from the raw directory."""
    if not RAW_DIR.exists():
        raise FileNotFoundError(f"Raw directory not found: {RAW_DIR}")

    for file_path in RAW_DIR.iterdir():
        if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
            yield file_path


def get_output_paths(
    input_file: Path, json_dir: Path, md_dir: Path
) -> tuple[Path, Path]:
    """Generate output paths for JSON and Markdown files."""
    base_name = input_file.stem

    json_path = json_dir / f"{base_name}.json"
    md_path = md_dir / f"{base_name}.md"

    return json_path, md_path


def ensure_output_dirs(json_dir: Path, md_dir: Path) -> None:
    """Ensure output directories exist."""
    json_dir.mkdir(parents=True, exist_ok=True)
    md_dir.mkdir(parents=True, exist_ok=True)


def is_processed(input_file: Path, json_dir: Path, md_dir: Path) -> bool:
    """Check if a file has already been processed."""
    json_path, md_path = get_output_paths(input_file, json_dir, md_dir)
    return json_path.exists() and md_path.exists()
