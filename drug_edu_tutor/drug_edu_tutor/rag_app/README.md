# DrugEduTutor RAG app

A question-answering interface over the processed DEA corpus in `data/processed/`,
with live PubMed retrieval. It implements the retrieval, orchestration, generation
and presentation layers described in the paper.

## Difference from the published system

The published system generated answers with **Qwen3-32B** and embedded the corpus
with **Qwen3-Embedding-8B**. This implementation differs as follows:

| Layer | Paper | This implementation |
|---|---|---|
| Answer generation and question reformulation | Qwen3-32B | Chosen in the app: Anthropic Claude (Opus 5.6, Sonnet 5.6, Haiku 5.5) or any local Ollama model, including `qwen3:32b` |
| Embeddings | Qwen3-Embedding-8B, 1,024 dimensions | Qwen3-Embedding via Ollama (`EMBED_MODEL`, default `qwen3-embedding:0.6b`, 1,024 dimensions) |
| Vector store | ChromaDB, HNSW | ChromaDB, HNSW, cosine distance |
| Local retrieval | top 3 chunks | top 3 chunks (`LOCAL_TOP_K`) |
| PubMed | NCBI E-utilities through MCP | NCBI E-utilities through an MCP server (stdio, JSON-RPC 2.0) |
| Interface | Streamlit | Streamlit |

The app records which model wrote each answer and shows it under the answer.
The vector index stores the name of the embedding model that built it and refuses
queries from a different embedding model.

## Implementation notes

- **Chunking** (`chunking.py`): consecutive paragraphs are joined up to about 1,000
  characters and chunks end at paragraph boundaries. The video transcripts have no
  paragraph breaks (each is one block of subtitle lines), and large tables are one
  block of rows, so a block longer than the target is split at line boundaries, and
  a line longer than the target at word boundaries. The corpus gives 5,499 chunks
  from 102 documents (71 DEA publications, 31 DEA video transcripts).
- **Embeddings** (`vector_store.py`): queries carry the instruction prefix that the
  Qwen3-Embedding model card recommends; documents are embedded without a prefix.
- **Answer model** (`claude_backend.py`, `ollama_backend.py`): the user picks Anthropic
  Claude (with an API key) or a local Ollama model (no key) in the sidebar. Both get the
  same prompts (`generation.py`). Models with a thinking mode show their reasoning.
- **Question reformulation** (`generation.py`): the answer model rewrites each question into
  a standalone question using the conversation, and writes a PubMed search expression.
- **PubMed** (`pubmed_mcp_server.py`): systematic reviews and reviews from the last five
  years first (`PUBMED_RECENT_DAYS`); other recent articles when there are none.
  Abstracts only.
- **Answer** (`generation.py`): the model answers only from the retrieved sources, cites
  them as `[D1]` (DEA) and `[P1]` (PubMed), weights DEA sources for legal and policy
  questions and PubMed for mechanisms and clinical outcomes, and states when the
  sources are not enough. With Claude, server-side refusal fallbacks are on: if Claude
  declines, the API may answer with a fallback model. Every answer shows the name of the
  model that wrote it.
- **History** (`chat_store.py`): conversations are stored in SQLite
  (`data/app_state/chat_history.sqlite`) and can be reopened from the sidebar.

## Run it

Requirements: [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com/). For Claude
answers, an Anthropic API key ([platform.claude.com](https://platform.claude.com/settings/keys));
for local answers, any Ollama chat model.

```bash
# 1. Install dependencies
uv sync

# 2. Embedding model (about 0.6 GB)
ollama pull qwen3-embedding:0.6b

# 3. Build the vector index (data/vector_store/, about 3 minutes on an Apple M-series laptop)
uv run build-index

# 4. Start the app
uv run streamlit run drug_edu_tutor/drug_edu_tutor/rag_app/app.py
```

In the sidebar, choose where answers come from:

- **Anthropic Claude**: pick the model and paste your Anthropic API key. The key is kept in
  memory for the browser session only; it is not written to disk.
- **Ollama**: pick an installed model or type a model name. To use the paper's generator,
  run `ollama pull qwen3:32b` (about 20 GB) and type `qwen3:32b`.

To use the paper's embedding model, pull it and rebuild:

```bash
ollama pull qwen3-embedding:8b
EMBED_MODEL=qwen3-embedding:8b uv run build-index
EMBED_MODEL=qwen3-embedding:8b uv run streamlit run drug_edu_tutor/drug_edu_tutor/rag_app/app.py
```

Note: Ollama returns Qwen3-Embedding-8B vectors at its full 4,096 dimensions; the paper reports 1,024.

## Settings

All settings are environment variables; defaults are in `config.py`.

| Variable | Default | Meaning |
|---|---|---|
| `CLAUDE_EFFORT` | `medium` | Claude effort level for answers |
| `EMBED_MODEL` | `qwen3-embedding:0.6b` | Ollama embedding model |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server |
| `LOCAL_TOP_K` | `3` | DEA chunks per question |
| `PUBMED_MAX_RESULTS` | `3` | PubMed abstracts per question |
| `PUBMED_RECENT_DAYS` | `1825` | PubMed publication window |
| `NCBI_API_KEY`, `NCBI_EMAIL` | unset | Optional NCBI identification and higher rate limit |
| `CHUNK_TARGET_CHARS` | `1000` | Chunk size target |
| `HISTORY_TURNS` | `6` | Earlier turns sent with each question |
