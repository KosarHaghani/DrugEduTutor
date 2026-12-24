# Data Analysis Module

This module provides text analysis capabilities for PDF markdown and transcript files in the Drug Education Tutor project.

## Features

- **File counting**: Count PDF and transcript markdown files
- **Text processing**: Extract and analyze text content
- **Lemmatization**: Two methods available:
  - Standard spaCy lemmatization (fast, local)
  - LLM-based lemmatization (more accurate, requires internet)
- **Statistics**: Comprehensive word, sentence, and vocabulary statistics
- **Report generation**: Detailed analysis reports

## Installation

1. Install dependencies:
```bash
uv sync
```

2. Install spaCy English model (for standard analysis):
```bash
python -m spacy download en_core_web_sm
```

## Usage

### Standard Analysis (spaCy)

Run standard spaCy-based analysis:
```bash
uv run analyze-data
```

### LLM-based Analysis

Run LLM-based lemmatization analysis:
```bash
uv run analyze-data --method llm
```

### Both Methods

Compare both standard and LLM-based analysis:
```bash
uv run analyze-data --method both
```

### Custom Model

Use a different HuggingFace model:
```bash
uv run analyze-data --method llm --model "microsoft/DialoGPT-large"
```

## Available Models

The LLM analysis supports various open-source models from HuggingFace:

- `microsoft/DialoGPT-medium` (default)
- `microsoft/DialoGPT-large`
- `microsoft/DialoGPT-small`
- `facebook/blenderbot-400M-distill`
- `facebook/blenderbot-1B-distill`

## Output

The analysis generates comprehensive reports including:

1. **File counts**: Number of PDF and transcript files
2. **Text statistics**: Word counts, sentence counts, vocabulary size
3. **Lemmatization results**: Most common lemmas after stop word removal
4. **Comparative analysis**: Statistics for PDFs, transcripts, and combined data

Reports are saved as text files in the data/processed directory:
- `analysis_report.txt` (standard analysis)
- `analysis_report_llm.txt` (LLM analysis)

## Configuration

The LLM configuration can be customized in `llm_config.cfg`:

```ini
[components.llm.model]
@llm_models = "spacy.HuggingFace.v1"
name = "your-preferred-model"
config = {"temperature": 0.0, "max_tokens": 1000}
```

## Requirements

- Python 3.13+
- spaCy with English model
- spacy-llm for LLM-based analysis
- Internet connection for HuggingFace models (LLM analysis only)
