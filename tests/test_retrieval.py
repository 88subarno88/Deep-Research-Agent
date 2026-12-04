"""Tests for Reciprocal Rank Fusion and the retrieval strategies that use it."""

from __future__ import annotations

import pytest

from src.memory.chunker import Chunk
from src.memory.retrieval import Retriever, _rrf_fuse
from src.memory.store import Retrieved


def _r(chunk_id: int, score: float = 0.0) -> Retrieved:
    return Retrieved(chunk_id, f"chunk {chunk_id}", f"https://example.org/{chunk_id}", None, score)


def _ids(items: list[Retrieved]) -> list[int]:
    return [c.chunk_id for c in items]


def test_single_list_keeps_order_and_gets_rrf_scores():
    fused = _rrf_fuse([_r(1, 0.9), _r(2, 0.8), _r(3, 0.1)], k=60)
    assert _ids(fused) == [1, 2, 3]
    assert [c.score for c in fused] == pytest.approx([1 / 61, 1 / 62, 1 / 63])


def test_two_lists_fused_by_hand_computed_scores():
    # dense: 1, 2, 3   sparse: 3, 1, 4   (k = 60, ranks start at 1)
    #   1: 1/61 + 1/62    3: 1/63 + 1/61    2: 1/62    4: 1/63
    fused = _rrf_fuse([_r(1), _r(2), _r(3)], [_r(3), _r(1), _r(4)], k=60)
    assert _ids(fused) == [1, 3, 2, 4]
    assert fused[0].score == pytest.approx(1 / 61 + 1 / 62)
    assert fused[1].score == pytest.approx(1 / 63 + 1 / 61)


def test_agreement_beats_a_single_top_rank():
    # Chunk 9 is only 3rd in both lists, but both arms found it.
    dense = [_r(1), _r(2), _r(9)]
    sparse = [_r(5), _r(6), _r(9)]
    assert _ids(_rrf_fuse(dense, sparse, k=60))[0] == 9


def test_small_k_lets_top_ranks_dominate():
    dense = [_r(1), _r(2), _r(9)]
    sparse = [_r(5), _r(6), _r(9)]
    assert _ids(_rrf_fuse(dense, sparse, k=0))[0] in {1, 5}


def test_raw_scores_are_ignored_only_ranks_matter():
    a = _rrf_fuse([_r(1, 0.99), _r(2, 0.01)], k=60)
    b = _rrf_fuse([_r(1, 0.51), _r(2, 0.50)], k=60)
    assert [c.score for c in a] == pytest.approx([c.score for c in b])


def test_empty_inputs():
    assert _rrf_fuse(k=60) == []
    assert _rrf_fuse([], [], k=60) == []


async def test_hybrid_strategy_uses_both_arms(fake_store, fake_embedder):
    texts = {
        "https://example.org/bm25": "BM25 is a sparse keyword ranking function.",
        "https://example.org/dense": "Dense retrieval embeds queries and passages as vectors.",
        "https://example.org/other": "Sourdough bread needs a long fermentation.",
    }
    for url, text in texts.items():
        await fake_store.upsert_document(
            url, None, text, [Chunk(text, 8)], fake_embedder.embed([text])
        )
    retriever = Retriever(fake_store, fake_embedder)

    result = await retriever.retrieve("BM25 keyword ranking vs dense vectors", strategy="hybrid")

    urls = [c.source_url for c in result.chunks]
    assert result.strategy == "hybrid"
    assert set(urls[:2]) == {"https://example.org/bm25", "https://example.org/dense"}
