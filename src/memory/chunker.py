"""
Chunker: text -> overlapping chunks with metadata.

Why chunk at all: embeddings have a fixed input window and a single vector
summarizes a whole chunk, so huge chunks blur meaning while tiny chunks lose
context. Overlap keeps a fact that straddles a boundary recoverable.

This is a recursive splitter: it prefers to break on paragraph, then sentence,
then word boundaries, and as a last resort splits a single oversized "word"
(a long URL, a base64 blob) by characters.

Sizes are measured with `count_tokens`, which should be the embedding model's
own tokenizer (EmbeddingClient.count_tokens). A word-count estimate isn't good
enough: URLs, numbers, code and non-English text take far more tokens per word
than prose, and any chunk over the model's window gets silently cut off.
Every count is taken on the exact text that will be stored, so
`token_count <= chunk_size` holds for every chunk. Fully deterministic, so
tests/test_chunker.py can assert on it.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

from src.config import settings

TokenCounter = Callable[[str], int]


@dataclass
class Chunk:
    content: str
    token_count: int
    metadata: dict = field(default_factory=dict)


def _split_paragraphs(text: str) -> list[str]:
    parts = re.split(r"\n\s*\n", text.strip())
    return [p.strip() for p in parts if p.strip()]


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def _split_chars(word: str, max_tokens: int, count: TokenCounter) -> list[str]:
    """Split one whitespace-free string into the longest prefixes that fit."""
    pieces: list[str] = []
    while word:
        # Binary search for the longest prefix within max_tokens. One character
        # is always kept so the loop progresses even for a pathological tokenizer.
        lo, hi = 1, len(word)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if count(word[:mid]) <= max_tokens:
                lo = mid
            else:
                hi = mid - 1
        pieces.append(word[:lo])
        word = word[lo:]
    return pieces


def _split_words(text: str, max_tokens: int, count: TokenCounter) -> list[str]:
    """Last-resort splitter for a unit with no paragraph/sentence boundaries."""
    pieces: list[str] = []
    current: list[str] = []
    for word in text.split():
        if count(word) > max_tokens:
            if current:
                pieces.append(" ".join(current))
                current = []
            pieces.extend(_split_chars(word, max_tokens, count))
        elif current and count(" ".join(current + [word])) > max_tokens:
            pieces.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        pieces.append(" ".join(current))
    return pieces


def chunk_text(
    text: str,
    *,
    count_tokens: TokenCounter,
    chunk_size: int | None = None,
    overlap: int | None = None,
    metadata: dict | None = None,
) -> list[Chunk]:
    # `is None`, not `or`: 0 is a valid overlap and must not become the default.
    chunk_size = settings.chunk_size_tokens if chunk_size is None else chunk_size
    overlap = settings.chunk_overlap_tokens if overlap is None else overlap
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if not 0 <= overlap < chunk_size:
        raise ValueError(f"overlap must be in [0, chunk_size), got {overlap}")
    metadata = metadata or {}

    text = re.sub(r"[ \t]+", " ", text or "").strip()
    if not text:
        return []

    # Build candidate units (paragraphs, then split oversized paragraphs into
    # sentences, then split still-oversized sentences by words) so no single
    # unit ever exceeds the chunk budget.
    units: list[str] = []
    for para in _split_paragraphs(text):
        if count_tokens(para) <= chunk_size:
            units.append(para)
            continue
        for sent in _split_sentences(para):
            if count_tokens(sent) <= chunk_size:
                units.append(sent)
            else:
                units.extend(_split_words(sent, chunk_size, count_tokens))

    def tokens(parts: list[str]) -> int:
        # Measure the joined text: token counts aren't always additive across
        # a join, so summing per-unit counts can drift from the real size.
        return count_tokens(" ".join(parts))

    chunks: list[Chunk] = []
    current: list[str] = []

    def flush():
        joined = " ".join(current).strip()
        chunks.append(
            Chunk(content=joined, token_count=count_tokens(joined), metadata=dict(metadata))
        )

    for unit in units:
        if current and tokens(current + [unit]) > chunk_size:
            flush()
            # Carry trailing units of the finished chunk into the next one: as
            # many as fit within `overlap` AND still leave room for this unit,
            # so the overlap can never push a chunk past chunk_size.
            tail: list[str] = []
            for u in reversed(current):
                candidate = [u] + tail
                if tokens(candidate) > overlap or tokens(candidate + [unit]) > chunk_size:
                    break
                tail = candidate
            current = tail
        current.append(unit)

    if current:
        flush()
    return chunks
