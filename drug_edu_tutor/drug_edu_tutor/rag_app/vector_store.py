"""Qwen3-Embedding vectors in a ChromaDB collection with a cosine HNSW index."""

import hashlib

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_ollama import OllamaEmbeddings

from drug_edu_tutor.drug_edu_tutor.rag_app import config
from drug_edu_tutor.drug_edu_tutor.rag_app.chunking import Chunk


class Qwen3Embeddings(Embeddings):
    """Qwen3-Embedding via Ollama. Queries carry the instruction prefix the
    Qwen3-Embedding model card recommends; documents are embedded as-is."""

    def __init__(self, model: str, base_url: str, query_instruction: str) -> None:
        self._client = OllamaEmbeddings(model=model, base_url=base_url)
        self._query_instruction = query_instruction

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._client.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._client.embed_query(f"Instruct: {self._query_instruction}\nQuery: {text}")


class IndexModelMismatch(RuntimeError):
    pass


def _embeddings() -> Qwen3Embeddings:
    return Qwen3Embeddings(config.EMBED_MODEL, config.OLLAMA_BASE_URL, config.EMBED_QUERY_INSTRUCTION)


def open_store() -> Chroma:
    return Chroma(
        collection_name=config.collection_name(config.EMBED_MODEL),
        embedding_function=_embeddings(),
        persist_directory=str(config.VECTOR_STORE_DIR),
        collection_metadata={"hnsw:space": "cosine", "embedding_model": config.EMBED_MODEL},
    )


def open_store_for_queries() -> Chroma:
    """Open the index and refuse it if it was built with another embedding model."""
    store = open_store()
    built_with = (store._collection.metadata or {}).get("embedding_model")
    if built_with != config.EMBED_MODEL:
        raise IndexModelMismatch(
            f"Index was built with {built_with!r}, but EMBED_MODEL is {config.EMBED_MODEL!r}. "
            "Rebuild the index with build_index."
        )
    if store._collection.count() == 0:
        raise IndexModelMismatch("The index is empty. Run build_index first.")
    return store


def chunk_id(chunk: Chunk) -> str:
    return hashlib.sha1(f"{chunk.source_file}#{chunk.chunk_index}".encode()).hexdigest()


def to_document(chunk: Chunk) -> Document:
    return Document(
        page_content=chunk.text,
        metadata={
            "source_file": chunk.source_file,
            "title": chunk.title,
            "source_type": chunk.source_type,
            "chunk_index": chunk.chunk_index,
        },
    )
