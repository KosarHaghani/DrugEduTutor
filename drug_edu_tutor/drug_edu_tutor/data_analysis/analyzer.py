from pathlib import Path
from typing import Dict, List
from drug_edu_tutor.drug_edu_tutor.data_analysis.text_processor import TextProcessor


class DataAnalyzer:
    """Unified analyzer for processing PDF markdown and transcript files."""

    def __init__(
        self,
        data_dir: str = "/Users/zahra.kolagar/Desktop/DrugEduTutor/data/processed",
        use_llm: bool = False,
        model_name: str = "microsoft/DialoGPT-medium",
    ):
        """Initialize analyzer with data directory path and processing method."""
        self.data_dir = Path(data_dir)
        self.pdf_md_dir = self.data_dir / "pdf_md"
        self.transcripts_md_dir = self.data_dir / "transcripts_md"
        self.processor = TextProcessor(use_llm=use_llm, model_name=model_name)
        self.use_llm = use_llm
        self.model_name = model_name

    def get_file_counts(self) -> Dict[str, int]:
        """Get count of PDF and transcript files."""
        pdf_count = (
            len(list(self.pdf_md_dir.glob("*.md"))) if self.pdf_md_dir.exists() else 0
        )
        transcript_count = (
            len(list(self.transcripts_md_dir.glob("*.md")))
            if self.transcripts_md_dir.exists()
            else 0
        )

        return {
            "pdf_md_files": pdf_count,
            "transcripts_md_files": transcript_count,
            "total_files": pdf_count + transcript_count,
        }

    def get_file_paths(self) -> Dict[str, List[Path]]:
        """Get all file paths for PDF and transcript files."""
        pdf_files = (
            list(self.pdf_md_dir.glob("*.md")) if self.pdf_md_dir.exists() else []
        )
        transcript_files = (
            list(self.transcripts_md_dir.glob("*.md"))
            if self.transcripts_md_dir.exists()
            else []
        )

        return {"pdf_files": pdf_files, "transcript_files": transcript_files}

    def analyze_pdf_files(self) -> Dict:
        """Analyze all PDF markdown files."""
        file_paths = self.get_file_paths()["pdf_files"]
        if not file_paths:
            return {"error": "No PDF files found"}

        return self.processor.analyze_documents(file_paths)

    def analyze_transcript_files(self) -> Dict:
        """Analyze all transcript markdown files."""
        file_paths = self.get_file_paths()["transcript_files"]
        if not file_paths:
            return {"error": "No transcript files found"}

        return self.processor.analyze_documents(file_paths)

    def analyze_all_files(self) -> Dict:
        """Analyze all files (PDFs and transcripts combined)."""
        file_paths = self.get_file_paths()
        all_files = file_paths["pdf_files"] + file_paths["transcript_files"]

        if not all_files:
            return {"error": "No files found"}

        return self.processor.analyze_documents(all_files)

    def generate_report(self) -> str:
        """Generate a comprehensive analysis report."""
        file_counts = self.get_file_counts()
        pdf_analysis = self.analyze_pdf_files()
        transcript_analysis = self.analyze_transcript_files()
        all_analysis = self.analyze_all_files()

        report = []
        report.append("=" * 80)
        report.append("DRUG EDUCATION TUTOR - DATA ANALYSIS REPORT")
        report.append("=" * 80)
        report.append("")

        # Processing method info
        report.append("PROCESSING METHOD")
        report.append("-" * 40)
        if self.use_llm:
            report.append(
                f"Using LLM-based lemmatization with model: {self.model_name}"
            )
        else:
            report.append("Using standard spaCy lemmatization")
        report.append("")

        # File counts
        report.append("1. FILE COUNTS")
        report.append("-" * 40)
        report.append(f"PDF markdown files: {file_counts['pdf_md_files']}")
        report.append(
            f"Transcript markdown files: {file_counts['transcripts_md_files']}"
        )
        report.append(f"Total files: {file_counts['total_files']}")
        report.append("")

        # PDF Analysis
        if "error" not in pdf_analysis:
            report.append("2. PDF FILES ANALYSIS")
            report.append("-" * 40)
            report.append(f"Number of PDF documents: {pdf_analysis['total_documents']}")
            report.append(f"Total words: {pdf_analysis['total_words']:,}")
            report.append(f"Total sentences: {pdf_analysis['total_sentences']:,}")
            report.append(
                f"Total lemmas (after stop word removal): {pdf_analysis['total_lemmas']:,}"
            )
            report.append(
                f"Vocabulary size (unique lemmas): {pdf_analysis['vocabulary_size']:,}"
            )
            report.append("")

            report.append("PDF Word Count Statistics:")
            stats = pdf_analysis["word_count_stats"]
            report.append(f"  Mean: {stats['mean']:.1f}")
            report.append(f"  Median: {stats['median']:.1f}")
            report.append(f"  Min: {stats['min']}")
            report.append(f"  Max: {stats['max']}")
            report.append("")

            report.append("Top 10 Most Common Lemmas in PDFs:")
            for lemma, count in pdf_analysis["most_common_lemmas"]:
                report.append(f"  {lemma}: {count}")
            report.append("")

        # Transcript Analysis
        if "error" not in transcript_analysis:
            report.append("3. TRANSCRIPT FILES ANALYSIS")
            report.append("-" * 40)
            report.append(
                f"Number of transcript documents: {transcript_analysis['total_documents']}"
            )
            report.append(f"Total words: {transcript_analysis['total_words']:,}")
            report.append(
                f"Total sentences: {transcript_analysis['total_sentences']:,}"
            )
            report.append(
                f"Total lemmas (after stop word removal): {transcript_analysis['total_lemmas']:,}"
            )
            report.append(
                f"Vocabulary size (unique lemmas): {transcript_analysis['vocabulary_size']:,}"
            )
            report.append("")

            report.append("Transcript Word Count Statistics:")
            stats = transcript_analysis["word_count_stats"]
            report.append(f"  Mean: {stats['mean']:.1f}")
            report.append(f"  Median: {stats['median']:.1f}")
            report.append(f"  Min: {stats['min']}")
            report.append(f"  Max: {stats['max']}")
            report.append("")

            report.append("Top 10 Most Common Lemmas in Transcripts:")
            for lemma, count in transcript_analysis["most_common_lemmas"]:
                report.append(f"  {lemma}: {count}")
            report.append("")

        # Combined Analysis
        if "error" not in all_analysis:
            report.append("4. COMBINED ANALYSIS (PDFs + Transcripts)")
            report.append("-" * 40)
            report.append(f"Total documents: {all_analysis['total_documents']}")
            report.append(f"Total words: {all_analysis['total_words']:,}")
            report.append(f"Total sentences: {all_analysis['total_sentences']:,}")
            report.append(
                f"Total lemmas (after stop word removal): {all_analysis['total_lemmas']:,}"
            )
            report.append(
                f"Overall vocabulary size (unique lemmas): {all_analysis['vocabulary_size']:,}"
            )
            report.append("")

            report.append("Overall Word Count Statistics:")
            stats = all_analysis["word_count_stats"]
            report.append(f"  Mean: {stats['mean']:.1f}")
            report.append(f"  Median: {stats['median']:.1f}")
            report.append(f"  Min: {stats['min']}")
            report.append(f"  Max: {stats['max']}")
            report.append("")

            report.append("Top 10 Most Common Lemmas Overall:")
            for lemma, count in all_analysis["most_common_lemmas"]:
                report.append(f"  {lemma}: {count}")
            report.append("")

        report.append("=" * 80)
        report.append("END OF REPORT")
        report.append("=" * 80)

        return "\n".join(report)

    def save_report(self, output_path: str = None) -> str:
        """Generate and save the analysis report to a file."""
        if output_path is None:
            suffix = "_llm" if self.use_llm else "_standard"
            output_path = self.data_dir / "analysis" / f"analysis_report{suffix}.txt"

        report = self.generate_report()

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(report)

        return str(output_path)
