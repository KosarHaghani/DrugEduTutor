"""Paragraph-aware chunking of the processed Markdown corpus.

Consecutive paragraphs are joined until the next one would push the chunk past
the target size, and a chunk ends at a paragraph boundary.

Some sources have no paragraph breaks: the video transcripts are one block of
subtitle lines, and large tables are one block of rows. A paragraph longer than
the target is therefore split at line boundaries, and a single line longer than
the target at word boundaries, so no chunk is far larger than the target.
"""

import re
from dataclasses import dataclass
from pathlib import Path

_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
_SEPARATOR = "\n\n"


@dataclass(frozen=True)
class Chunk:
    text: str
    source_file: str
    title: str
    source_type: str
    chunk_index: int


def split_paragraphs(text: str) -> list[str]:
    return [p.strip() for p in _PARAGRAPH_BREAK.split(text) if p.strip()]


def _pack(units: list[str], separator: str, target_chars: int) -> list[str]:
    """Join consecutive units with separator while the result stays within target."""
    packed: list[str] = []
    current: list[str] = []
    size = 0
    for unit in units:
        added = len(unit) + (len(separator) if current else 0)
        if current and size + added > target_chars:
            packed.append(separator.join(current))
            current, size = [], 0
            added = len(unit)
        current.append(unit)
        size += added
    if current:
        packed.append(separator.join(current))
    return packed


def _split_oversized(paragraph: str, target_chars: int) -> list[str]:
    if len(paragraph) <= target_chars:
        return [paragraph]
    lines = [line.strip() for line in paragraph.splitlines() if line.strip()]
    pieces: list[str] = []
    for line in lines:
        pieces.extend(_pack(line.split(), " ", target_chars) if len(line) > target_chars else [line])
    return _pack(pieces, "\n", target_chars)


def group_paragraphs(paragraphs: list[str], target_chars: int) -> list[str]:
    chunks: list[str] = []
    for block in _pack(paragraphs, _SEPARATOR, target_chars):
        chunks.extend(_split_oversized(block, target_chars))
    return chunks


def chunk_file(path: Path, source_type: str, repo_root: Path, target_chars: int) -> list[Chunk]:
    text = path.read_text(encoding="utf-8", errors="replace")
    pieces = group_paragraphs(split_paragraphs(text), target_chars)
    relative = str(path.relative_to(repo_root))
    return [
        Chunk(text=piece, source_file=relative, title=path.stem,
              source_type=source_type, chunk_index=i)
        for i, piece in enumerate(pieces)
    ]


def chunk_corpus(corpus_dirs: dict[Path, str], repo_root: Path, target_chars: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for directory, source_type in corpus_dirs.items():
        for path in sorted(directory.glob("*.md")):
            chunks.extend(chunk_file(path, source_type, repo_root, target_chars))
    return chunks
