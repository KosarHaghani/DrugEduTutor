#!/usr/bin/env python3
"""
Unified main script for analyzing PDF markdown and transcript files.
Supports both standard spaCy and LLM-based lemmatization.
"""

import sys
import argparse
from drug_edu_tutor.drug_edu_tutor.data_analysis.analyzer import DataAnalyzer


def main():
    """Main function to run the data analysis."""
    parser = argparse.ArgumentParser(
        description="Analyze drug education data with different lemmatization methods"
    )
    parser.add_argument(
        "--method",
        choices=["standard", "llm", "both"],
        default="standard",
        help="Lemmatization method to use (default: standard)",
    )
    parser.add_argument(
        "--model",
        default="meta-llama/Llama-2-7b-hf",
        help="HuggingFace model name for LLM lemmatization (default: meta-llama/Llama-2-7b-hf)",
    )
    parser.add_argument(
        "--output-dir", help="Output directory for reports (default: data/processed)"
    )

    args = parser.parse_args()

    print("Starting Drug Education Tutor Data Analysis...")
    print("=" * 60)

    try:
        if args.method in ["standard", "both"]:
            print("\n" + "=" * 60)
            print("RUNNING STANDARD SPACY ANALYSIS")
            print("=" * 60)

            # Initialize standard analyzer
            analyzer = DataAnalyzer(use_llm=False)

            # Generate and display report
            report = analyzer.generate_report()
            print(report)

            # Save report to file
            output_path = analyzer.save_report()
            print(f"\nStandard report saved to: {output_path}")

        if args.method in ["llm", "both"]:
            print("\n" + "=" * 60)
            print("RUNNING LLM-BASED ANALYSIS")
            print("=" * 60)
            print(f"Using model: {args.model}")

            # Initialize LLM analyzer
            llm_analyzer = DataAnalyzer(use_llm=True, model_name=args.model)

            # Generate and display report
            llm_report = llm_analyzer.generate_report()
            print(llm_report)

            # Save report to file
            llm_output_path = llm_analyzer.save_report()
            print(f"\nLLM report saved to: {llm_output_path}")

        print("\n" + "=" * 60)
        print("ANALYSIS COMPLETE")
        print("=" * 60)

    except Exception as e:
        print(f"Error during analysis: {e}")
        print("\nTroubleshooting tips:")
        print("1. Make sure you have installed the English spaCy model:")
        print("   python -m spacy download en_core_web_sm")
        print(
            "2. For LLM analysis, ensure you have internet connection for HuggingFace models"
        )
        print("3. Check that all dependencies are installed:")
        print("   uv sync")
        sys.exit(1)


if __name__ == "__main__":
    main()
