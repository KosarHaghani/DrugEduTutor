"""Settings for the RAG question-answering app.

Every value can be overridden with an environment variable of the same name.
The answer model is Anthropic Claude; the published paper used Qwen3-32B.
Retrieval uses Qwen3-Embedding through a local Ollama server.
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
PROCESSED_DIR = REPO_ROOT / "data" / "processed"

# Corpus folders and the label each one gets in the source panel.
CORPUS_DIRS = {
    PROCESSED_DIR / "pdf_md": "DEA publication",
    PROCESSED_DIR / "transcripts_md": "DEA YouTube transcript",
}

VECTOR_STORE_DIR = Path(os.environ.get("VECTOR_STORE_DIR", REPO_ROOT / "data" / "vector_store"))
CHAT_DB_PATH = Path(os.environ.get("CHAT_DB_PATH", REPO_ROOT / "data" / "app_state" / "chat_history.sqlite"))

# Chunking: paragraph-aware, about 1,000 characters per chunk (paper, section 2).
CHUNK_TARGET_CHARS = int(os.environ.get("CHUNK_TARGET_CHARS", "1000"))

# Embeddings: Qwen3-Embedding served by Ollama. The paper used Qwen3-Embedding-8B
# at 1,024 dimensions; qwen3-embedding:0.6b produces 1,024 dimensions natively.
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "qwen3-embedding:0.6b")
EMBED_QUERY_INSTRUCTION = (
    "Given a question about substance use, drugs, or drug policy, "
    "retrieve passages that answer the question"
)

# Retrieval: top three local chunks plus PubMed abstracts (paper, section 2).
LOCAL_TOP_K = int(os.environ.get("LOCAL_TOP_K", "3"))
PUBMED_MAX_RESULTS = int(os.environ.get("PUBMED_MAX_RESULTS", "3"))
PUBMED_RECENT_DAYS = int(os.environ.get("PUBMED_RECENT_DAYS", str(5 * 365)))

# Generation: Anthropic Claude. The user picks one of these models in the app.
CLAUDE_MODELS = {
    "claude-opus-5-6": "Claude Opus 5.6",
    "claude-sonnet-5-6": "Claude Sonnet 5.6",
    "claude-haiku-5-5": "Claude Haiku 5.5",
}
CLAUDE_EFFORT = os.environ.get("CLAUDE_EFFORT", "medium")
HISTORY_TURNS = int(os.environ.get("HISTORY_TURNS", "6"))


def collection_name(embed_model: str) -> str:
    """One Chroma collection per embedding model, so indexes never mix models."""
    slug = "".join(ch if ch.isalnum() else "-" for ch in embed_model).strip("-")
    return f"dea-corpus-{slug}"
