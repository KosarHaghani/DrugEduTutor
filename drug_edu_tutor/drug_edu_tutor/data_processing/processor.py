import subprocess
import time
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pymupdf4llm
import yt_dlp
from docling.document_converter import DocumentConverter

from drug_edu_tutor.drug_edu_tutor.data_processing.config import (
    MD_OUTPUT_DIR,
    TRANSCRIPTS_OUTPUT_DIR,
)
from drug_edu_tutor.drug_edu_tutor.data_processing.utils import (
    ensure_output_dirs,
    get_input_files,
    setup_logging,
)


class SimpleDocumentProcessor:
    """Fast processor for converting documents to Markdown using PyMuPDF4LLM with OCRmyPDF and Docling fallbacks."""

    def __init__(self):
        self.logger = setup_logging(__name__)
        ensure_output_dirs(MD_OUTPUT_DIR, MD_OUTPUT_DIR)  # PDF output
        ensure_output_dirs(
            TRANSCRIPTS_OUTPUT_DIR, TRANSCRIPTS_OUTPUT_DIR
        )  # Transcripts output

    def _extract_with_ocrmypdf(self, input_file: Path) -> str:
        """Extract text using OCRmyPDF as fallback for corrupted PDFs."""
        self.logger.info(f"Using OCRmyPDF fallback for {input_file.name}")

        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as temp_pdf:
            temp_pdf_path = Path(temp_pdf.name)

        try:
            # Use OCRmyPDF to create a searchable PDF
            cmd = [
                "ocrmypdf",
                "--force-ocr",  # Force OCR even if text exists
                "--output-type",
                "pdf",  # Output as PDF
                "--language",
                "eng",  # English language
                str(input_file),
                str(temp_pdf_path),
            ]

            result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)

            if result.returncode != 0:
                self.logger.error(f"OCRmyPDF failed: {result.stderr}")
                raise RuntimeError(f"OCRmyPDF failed: {result.stderr}")

            # Now extract text from the OCR'd PDF using pymupdf4llm
            markdown_content = pymupdf4llm.to_markdown(str(temp_pdf_path))
            return markdown_content

        finally:
            # Clean up temporary file
            if temp_pdf_path.exists():
                temp_pdf_path.unlink()

    def _extract_with_docling(self, input_file: Path) -> str:
        """Extract text using Docling as final fallback for problematic PDFs."""
        self.logger.info(f"Using Docling fallback for {input_file.name}")

        try:
            # Use Docling to convert the document
            converter = DocumentConverter()
            doc = converter.convert(str(input_file)).document
            markdown_content = doc.export_to_markdown()
            return markdown_content

        except Exception as e:
            self.logger.error(f"Docling failed for {input_file.name}: {e}")
            raise RuntimeError(f"Docling failed: {e}")

    def _extract_youtube_transcript(self, video_url: str) -> tuple[str, str]:
        """Extract transcript from a YouTube video URL."""
        self.logger.info(f"Extracting transcript from: {video_url}")

        ydl_opts = {
            "writesubtitles": True,
            "writeautomaticsub": True,
            "subtitleslangs": ["en"],
            "skip_download": True,
            "quiet": True,
            # Add headers to avoid bot detection
            "http_headers": {
                "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
            },
        }

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(video_url, download=False)
                video_title = info.get("title", "Unknown Title")
                video_id = info.get("id", "unknown")

                # Try to get subtitles
                subtitles = info.get("subtitles", {})
                automatic_captions = info.get("automatic_captions", {})

                # Look for English subtitles
                subtitle_url = None
                if "en" in subtitles:
                    subtitle_url = subtitles["en"][0]["url"]
                elif "en" in automatic_captions:
                    subtitle_url = automatic_captions["en"][0]["url"]

                if subtitle_url:
                    # Download and parse the subtitle with retry logic
                    import requests
                    import time

                    headers = {
                        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
                    }

                    # Different user agents to rotate through
                    user_agents = [
                        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36",
                        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36",
                        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36",
                        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/14.1.1 Safari/605.1.15",
                        "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:89.0) Gecko/20100101 Firefox/89.0",
                    ]

                    for attempt in range(5):  # Increased attempts
                        try:
                            # Use different user agent for each attempt
                            current_headers = {
                                "User-Agent": user_agents[attempt % len(user_agents)],
                                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
                                "Accept-Language": "en-US,en;q=0.5",
                                "Accept-Encoding": "gzip, deflate",
                                "Connection": "keep-alive",
                                "Upgrade-Insecure-Requests": "1",
                            }

                            # Add progressive delays
                            if attempt > 0:
                                delay = 10 + (attempt * 5)  # 10, 15, 20, 25 seconds
                                self.logger.info(
                                    f"Waiting {delay} seconds before retry {attempt + 1}..."
                                )
                                time.sleep(delay)

                            response = requests.get(
                                subtitle_url, headers=current_headers, timeout=60
                            )
                            subtitle_data = response.text

                            # Check if we got a bot detection page
                            if (
                                "automated queries" in subtitle_data
                                or "Google" in subtitle_data[:200]
                                or "Sorry" in subtitle_data[:100]
                            ):
                                self.logger.warning(
                                    f"Bot detection triggered for {video_title}, attempt {attempt + 1}"
                                )
                                if attempt < 4:  # Try all 5 attempts
                                    continue
                                else:
                                    return (
                                        video_title,
                                        f"# {video_title}\n\n*Transcript extraction blocked by YouTube's anti-bot protection after 5 attempts.*",
                                    )

                            # Parse subtitle format and convert to markdown
                            transcript_text = self._parse_subtitle_to_markdown(
                                subtitle_data, video_title
                            )
                            self.logger.info(
                                f"Successfully extracted transcript for {video_title} on attempt {attempt + 1}"
                            )
                            return video_title, transcript_text

                        except requests.RequestException as e:
                            self.logger.warning(
                                f"Request failed for {video_title}, attempt {attempt + 1}: {e}"
                            )
                            if attempt < 4:
                                continue
                            else:
                                return (
                                    video_title,
                                    f"# {video_title}\n\n*Failed to download transcript after 5 attempts: {e}*",
                                )
                else:
                    self.logger.warning(f"No English subtitles found for {video_title}")
                    return (
                        video_title,
                        f"# {video_title}\n\n*No English subtitles available for this video.*",
                    )

        except Exception as e:
            self.logger.error(f"Failed to extract transcript from {video_url}: {e}")
            return "Unknown Title", f"# Error\n\n*Failed to extract transcript: {e}*"

    def _parse_subtitle_to_markdown(
        self, subtitle_content: str, video_title: str
    ) -> str:
        """Parse subtitle format (VTT or JSON) and convert to markdown."""
        transcript_lines = []

        # Add title
        transcript_lines.append(f"# {video_title}\n")

        # Try to parse as JSON first (YouTube's format)
        try:
            import json

            subtitle_json = json.loads(subtitle_content)

            # Extract text from JSON format
            current_text = ""
            if "events" in subtitle_json:
                for event in subtitle_json["events"]:
                    if "segs" in event:
                        for seg in event["segs"]:
                            if "utf8" in seg:
                                current_text += seg["utf8"] + " "

            if current_text.strip():
                transcript_lines.append(current_text.strip())
            else:
                transcript_lines.append("*No transcript content found in JSON format.*")

        except json.JSONDecodeError:
            # Fall back to VTT parsing
            lines = subtitle_content.split("\n")
            current_text = ""

            for line in lines:
                line = line.strip()
                # Skip VTT headers and timing lines
                if (
                    line.startswith("WEBVTT")
                    or "-->" in line
                    or line.isdigit()
                    or not line
                ):
                    continue

                # Clean up subtitle text
                if line:
                    # Remove HTML tags and clean up text
                    import re

                    clean_line = re.sub(r"<[^>]+>", "", line)
                    clean_line = clean_line.strip()
                    if clean_line:
                        current_text += clean_line + " "

            # Add the transcript text
            if current_text.strip():
                transcript_lines.append(current_text.strip())
            else:
                transcript_lines.append("*No transcript content found in VTT format.*")

        return "\n".join(transcript_lines)

    def _get_playlist_videos(self, playlist_url: str) -> list[str]:
        """Get all video URLs from a YouTube playlist."""
        self.logger.info(f"Getting videos from playlist: {playlist_url}")

        ydl_opts = {
            "quiet": True,
            "extract_flat": True,
        }

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(playlist_url, download=False)
                video_urls = []

                for entry in info.get("entries", []):
                    if entry:
                        video_id = entry.get("id")
                        if video_id:
                            video_urls.append(
                                f"https://www.youtube.com/watch?v={video_id}"
                            )

                self.logger.info(f"Found {len(video_urls)} videos in playlist")
                return video_urls

        except Exception as e:
            self.logger.error(f"Failed to get playlist videos: {e}")
            return []

    def process_youtube_playlist(self, playlist_url: str) -> list[Path]:
        """Process all videos in a YouTube playlist and extract transcripts."""
        self.logger.info(f"Processing YouTube playlist: {playlist_url}")

        video_urls = self._get_playlist_videos(playlist_url)
        results = []

        for i, video_url in enumerate(video_urls):
            try:
                # Add delay between videos to avoid overwhelming YouTube
                if i > 0:
                    delay = 3  # 3 seconds between videos
                    self.logger.info(
                        f"Waiting {delay} seconds before processing next video..."
                    )
                    time.sleep(delay)

                video_title, transcript_text = self._extract_youtube_transcript(
                    video_url
                )

                # Clean filename
                safe_filename = "".join(
                    c for c in video_title if c.isalnum() or c in (" ", "-", "_")
                ).rstrip()
                safe_filename = safe_filename[:100]  # Limit length

                # Save transcript
                output_path = TRANSCRIPTS_OUTPUT_DIR / f"{safe_filename}.md"
                with open(output_path, "w", encoding="utf-8") as f:
                    f.write(transcript_text)

                results.append(output_path)
                self.logger.info(f"Saved transcript: {output_path.name}")

            except Exception as e:
                self.logger.error(f"Failed to process video {video_url}: {e}")
                continue

        return results

    def process_youtube_playlists(self) -> list[Path]:
        """Process the specified YouTube playlists for transcripts."""
        playlist_urls = [
            "https://youtube.com/playlist?list=PLvp0lECTl98n9i9BZgmmKJslLgHSZfKQK",
            "https://youtube.com/playlist?list=PLvp0lECTl98mJ_otcn0aEtDD63F0UoiFn",
        ]

        all_results = []
        for playlist_url in playlist_urls:
            try:
                results = self.process_youtube_playlist(playlist_url)
                all_results.extend(results)
            except Exception as e:
                self.logger.error(f"Failed to process playlist {playlist_url}: {e}")
                continue

        self.logger.info(
            f"Processed {len(all_results)} transcripts from YouTube playlists"
        )
        return all_results

    def reprocess_failed_transcripts(self) -> list[Path]:
        """Reprocess transcript files that contain bot detection messages."""
        self.logger.info("Checking for failed transcript files to reprocess...")

        failed_files = []
        for transcript_file in TRANSCRIPTS_OUTPUT_DIR.glob("*.md"):
            try:
                with open(transcript_file, "r", encoding="utf-8") as f:
                    content = f.read()

                # Check if this is a bot detection or error file
                if (
                    "automated queries" in content
                    or "anti-bot protection" in content
                    or "Failed to extract" in content
                ):
                    failed_files.append(transcript_file)
                    self.logger.info(f"Found failed transcript: {transcript_file.name}")

            except Exception as e:
                self.logger.warning(f"Error reading {transcript_file.name}: {e}")

        if not failed_files:
            self.logger.info("No failed transcript files found")
            return []

        self.logger.info(
            f"Found {len(failed_files)} failed transcript files to reprocess"
        )

        # Instead of deleting, we'll try to reprocess them with better bot detection handling
        # This is a simplified approach - in reality you'd need to map filenames back to video URLs
        self.logger.info(
            "Note: To fully reprocess failed transcripts, you would need to map filenames back to video URLs"
        )
        self.logger.info(
            "For now, these files will be left as-is. Consider running the processor again with delays between requests."
        )

        return failed_files

    def process_file(self, input_file: Path) -> Path:
        """Process a single file and return the markdown output path."""
        self.logger.info(f"Processing: {input_file.name}")

        try:
            # Convert PDF to Markdown using PyMuPDF4LLM
            markdown_content = pymupdf4llm.to_markdown(str(input_file))

            # Check if content is too short (likely empty or failed extraction)
            if len(markdown_content.strip()) < 100:
                self.logger.warning(
                    f"Very short content extracted from {input_file.name} ({len(markdown_content)} chars), trying Docling fallback"
                )
                try:
                    markdown_content = self._extract_with_docling(input_file)
                    self.logger.info(
                        f"Successfully extracted text using Docling for {input_file.name}"
                    )
                except Exception as docling_error:
                    self.logger.error(
                        f"Docling fallback failed for {input_file.name}: {docling_error}"
                    )
                    # Keep the original short content if Docling fails

            # Check for encoding issues (Unicode replacement characters indicate corrupted text)
            replacement_char = "\ufffd"  # Unicode replacement character
            if replacement_char in markdown_content and len(markdown_content) > 100:
                # If more than 10% of characters are replacement characters, it's likely corrupted
                replacement_ratio = markdown_content.count(replacement_char) / len(
                    markdown_content
                )
                if replacement_ratio > 0.1:
                    self.logger.warning(
                        f"High corruption detected in {input_file.name} ({replacement_ratio:.1%} replacement characters)"
                    )
                    # Try OCRmyPDF fallback for corrupted PDFs
                    try:
                        markdown_content = self._extract_with_ocrmypdf(input_file)
                        self.logger.info(
                            f"Successfully extracted text using OCRmyPDF for {input_file.name}"
                        )
                    except Exception as ocr_error:
                        self.logger.error(
                            f"OCRmyPDF fallback failed for {input_file.name}: {ocr_error}"
                        )
                        # Try Docling as final fallback
                        try:
                            markdown_content = self._extract_with_docling(input_file)
                            self.logger.info(
                                f"Successfully extracted text using Docling for {input_file.name}"
                            )
                        except Exception as docling_error:
                            self.logger.error(
                                f"Docling fallback also failed for {input_file.name}: {docling_error}"
                            )
                            # If all methods fail, create a minimal output
                            markdown_content = f"# {input_file.stem}\n\n*Note: This PDF could not be processed by any method (PyMuPDF4LLM, OCRmyPDF, or Docling).*\n\n*Original file: {input_file.name}*\n*Errors: OCRmyPDF: {ocr_error}, Docling: {docling_error}*"

            # Save to markdown file
            output_path = MD_OUTPUT_DIR / f"{input_file.stem}.md"
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(markdown_content)

            self.logger.info(f"Saved: {output_path.name}")
            return output_path

        except Exception as e:
            self.logger.error(f"Failed to process {input_file.name}: {e}")
            raise

    def process_all_files(self, max_workers: int = 4) -> list[Path]:
        """Process all files in the raw directory using parallel processing."""
        results = []
        input_files = list(get_input_files())

        self.logger.info(
            f"Found {len(input_files)} files to process with {max_workers} workers"
        )

        # Use ThreadPoolExecutor for parallel processing
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all files for processing
            future_to_file = {
                executor.submit(self.process_file, input_file): input_file
                for input_file in input_files
            }

            # Collect results as they complete
            for future in as_completed(future_to_file):
                input_file = future_to_file[future]
                try:
                    output_path = future.result()
                    results.append(output_path)
                    self.logger.info(f"Completed: {input_file.name}")
                except Exception as e:
                    self.logger.error(f"Failed to process {input_file.name}: {e}")

        self.logger.info(
            f"Processing complete. {len(results)} files processed successfully"
        )
        return results
