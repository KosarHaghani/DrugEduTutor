# DrugEduTutor

Code and data for the paper:

> Kosar Haghani, Zahra Kolagar, Mohammed Atiquzzaman. *Agentic AI for Substance Use Education:
> Integrating Regulatory and Scientific Knowledge Sources.* arXiv:2605.00383.

Corresponding author: Kosar Haghani (Texas Woman's University).

**Disclaimer:** This tool is for educational purposes only. It is not a substitute for professional medical advice, diagnosis, or treatment.

## Data analysis

# Standard analysis
uv run analyze-data

# LLM analysis
uv run analyze-data --method llm

# Compare both methods
uv run analyze-data --method both

# Custom model
uv run analyze-data --method llm --model "microsoft/DialoGPT-large"

## RAG question-answering app

See [drug_edu_tutor/drug_edu_tutor/rag_app/README.md](drug_edu_tutor/drug_edu_tutor/rag_app/README.md). Answers come from a model chosen in the app: Anthropic Claude or any local Ollama model (the paper used Qwen3-32B).

## License

Released under the MIT License. See [LICENSE](LICENSE).
