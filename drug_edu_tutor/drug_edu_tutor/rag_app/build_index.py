"""Chunk the processed corpus, embed it with Qwen3-Embedding and store it in ChromaDB.

Usage:
    uv run build-index              # add chunks that are not in the index yet
    uv run build-index --rebuild    # drop the collection and embed everything again
    uv run build-index --limit 50   # embed only the first 50 chunks (quick check)
"""

import argparse
import time

from drug_edu_tutor.drug_edu_tutor.rag_app import config
from drug_edu_tutor.drug_edu_tutor.rag_app.chunking import chunk_corpus
from drug_edu_tutor.drug_edu_tutor.rag_app.vector_store import chunk_id, open_store, to_document

BATCH_SIZE = 32


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rebuild", action="store_true", help="delete the collection first")
    parser.add_argument("--limit", type=int, default=None, help="embed at most this many chunks")
    args = parser.parse_args()

    chunks = chunk_corpus(config.CORPUS_DIRS, config.REPO_ROOT, config.CHUNK_TARGET_CHARS)
    files = len({c.source_file for c in chunks})
    print(f"{len(chunks)} chunks from {files} documents (target {config.CHUNK_TARGET_CHARS} chars)")

    store = open_store()
    if args.rebuild:
        store.delete_collection()
        store = open_store()

    existing = set(store.get(include=[])["ids"])
    todo = [c for c in chunks if chunk_id(c) not in existing]
    if args.limit is not None:
        todo = todo[: args.limit]
    print(f"embedding {len(todo)} new chunks with {config.EMBED_MODEL} -> {config.VECTOR_STORE_DIR}")

    started = time.monotonic()
    for start in range(0, len(todo), BATCH_SIZE):
        batch = todo[start : start + BATCH_SIZE]
        store.add_documents([to_document(c) for c in batch], ids=[chunk_id(c) for c in batch])
        done = start + len(batch)
        print(f"  {done}/{len(todo)} chunks, {time.monotonic() - started:.0f}s", flush=True)

    print(f"index holds {store._collection.count()} chunks")


if __name__ == "__main__":
    main()
