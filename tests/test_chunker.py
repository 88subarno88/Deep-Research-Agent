"""Tests for the deterministic recursive chunker.

Sizes are counted with tests.fakes.subword_tokens, a stand-in tokenizer where
long words cost several tokens. tests/test_chunker_tokenizer.py repeats the
size bound with the embedding model's real tokenizer.
"""

from __future__ import annotations

import functools
import random

import pytest

from src.memory import chunker
from tests.fakes import subword_tokens

chunk_text = functools.partial(chunker.chunk_text, count_tokens=subword_tokens)


def _paragraphs(n: int, seed: int = 0) -> str:
    """n paragraphs of varied-length sentences, reproducible from the seed."""
    rng = random.Random(seed)
    vocab = "retrieval vector chunk embedding rank fusion query index token model".split()
    paras = []
    for _ in range(n):
        sentences = [
            " ".join(rng.choice(vocab) for _ in range(rng.randint(4, 30))).capitalize() + "."
            for _ in range(rng.randint(1, 6))
        ]
        paras.append(" ".join(sentences))
    return "\n\n".join(paras)


@pytest.mark.parametrize("text", ["", "   ", "\n\n \t\n", None])
def test_empty_input_gives_no_chunks(text):
    assert chunk_text(text, chunk_size=50, overlap=10) == []


def test_short_paragraph_is_one_chunk_with_whitespace_normalised():
    chunks = chunk_text("Hybrid  search\tfuses rankings.", chunk_size=50, overlap=10)
    assert [c.content for c in chunks] == ["Hybrid search fuses rankings."]
    assert chunks[0].token_count == subword_tokens("Hybrid search fuses rankings.")


@pytest.mark.parametrize("chunk_size,overlap", [(40, 0), (40, 10), (80, 30), (120, 60)])
@pytest.mark.parametrize("seed", range(5))
def test_no_chunk_exceeds_chunk_size(chunk_size, overlap, seed):
    chunks = chunk_text(_paragraphs(12, seed), chunk_size=chunk_size, overlap=overlap)
    assert len(chunks) > 1
    for c in chunks:
        assert c.token_count == subword_tokens(c.content)
        assert c.token_count <= chunk_size, c.content


def test_overlap_repeats_the_end_of_the_previous_chunk():
    sentences = [f"Sentence number {i} talks about retrieval." for i in range(30)]
    chunks = chunk_text(" ".join(sentences), chunk_size=40, overlap=15)
    assert len(chunks) > 2
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        last_sentence_of_prev = prev.content.split(". ")[-1]
        assert nxt.content.startswith(last_sentence_of_prev.rstrip(".")), (
            prev.content,
            nxt.content,
        )


def test_zero_overlap_means_no_repeated_text():
    # Regression: `overlap or settings.chunk_overlap_tokens` turned 0 into the default.
    sentences = [f"Fact {i} is about vector search." for i in range(30)]
    chunks = chunk_text(" ".join(sentences), chunk_size=40, overlap=0)
    rebuilt = " ".join(c.content for c in chunks)
    assert rebuilt == " ".join(sentences)


def test_very_long_sentence_without_punctuation_splits_by_words():
    words = [f"w{i}" for i in range(500)]
    chunks = chunk_text(" ".join(words), chunk_size=30, overlap=0)
    assert len(chunks) > 1
    assert all(c.token_count <= 30 for c in chunks)
    assert " ".join(c.content for c in chunks).split() == words


def test_dense_text_is_sized_by_tokens_not_words():
    # Few words, many tokens: a word-count estimate would call this one small
    # chunk, but at ~20 tokens per URL it needs several.
    urls = " ".join(f"https://example.org/api/v{i}/resources?id={i * 7919}" for i in range(40))
    chunks = chunk_text(urls, chunk_size=60, overlap=0)
    assert len(chunks) > 1
    assert all(subword_tokens(c.content) <= 60 for c in chunks)


def test_a_single_word_longer_than_a_chunk_is_split_by_characters():
    blob = "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo" * 40  # no spaces, ~350 tokens
    chunks = chunk_text(f"Before. {blob} After.", chunk_size=50, overlap=0)
    assert all(c.token_count <= 50 for c in chunks)
    assert "".join(c.content for c in chunks).replace(" ", "") == f"Before.{blob}After."


@pytest.mark.parametrize("chunk_size,overlap", [(30, 0), (64, 16), (128, 40)])
def test_mixed_hard_text_stays_within_the_limit(chunk_size, overlap):
    text = "\n\n".join(
        [
            _paragraphs(4, seed=7),
            "def f(x): return {'k': [x**2 for x in range(10)]}  # code " * 20,
            "Ünïcödé façade naïveté — ‘quotes’ … 東京 データ " * 15,
            "0x" + "ff" * 300,
            "See https://en.wikipedia.org/wiki/Reciprocal_rank_fusion?x=1&y=2 " * 10,
        ]
    )
    chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
    assert all(subword_tokens(c.content) <= chunk_size for c in chunks)


def test_output_is_deterministic():
    text = _paragraphs(15, seed=42)
    first = chunk_text(text, chunk_size=60, overlap=20)
    second = chunk_text(text, chunk_size=60, overlap=20)
    assert [(c.content, c.token_count) for c in first] == [
        (c.content, c.token_count) for c in second
    ]


def test_each_chunk_gets_its_own_copy_of_metadata():
    chunks = chunk_text(_paragraphs(10), chunk_size=40, overlap=10, metadata={"url": "u"})
    assert all(c.metadata == {"url": "u"} for c in chunks)
    chunks[0].metadata["url"] = "changed"
    assert chunks[1].metadata == {"url": "u"}


@pytest.mark.parametrize("chunk_size,overlap", [(0, 0), (-5, 0), (40, -1), (40, 40), (40, 50)])
def test_invalid_sizes_are_rejected(chunk_size, overlap):
    with pytest.raises(ValueError):
        chunk_text("Some text.", chunk_size=chunk_size, overlap=overlap)
