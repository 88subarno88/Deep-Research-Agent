"""Tests for Reciprocal Rank Fusion and the retrieval strategies that use it."""

from __future__ import annotations

import pytest

from src.config import settings
from src.memory import retrieval
from src.memory.chunker import Chunk
from src.memory.retrieval import Retriever, _rrf_fuse
from src.memory.store import Retrieved
from src.orchestrator import Orchestrator
from tests.fakes import FakeLLM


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


# ---- rerank ----


class FakeCrossEncoder:
    """Scores a passage by how often it says "fusion"."""

    def predict(self, pairs, batch_size=32):
        return [text.count("fusion") for _, text in pairs]


@pytest.fixture
def reranker(monkeypatch):
    loads = []

    def load(model_name, device):
        loads.append((model_name, device))
        return FakeCrossEncoder()

    monkeypatch.setattr(retrieval, "_load_reranker", load)
    return loads


async def test_rerank_orders_the_shortlist_by_cross_encoder_score(
    fake_store, fake_embedder, reranker
):
    texts = ["rank fusion basics", "fusion fusion fusion in depth", "fusion twice: fusion"]
    for i, text in enumerate(texts):
        await fake_store.upsert_document(
            f"https://{i}.example", None, text, [Chunk(text, 3)], fake_embedder.embed([text])
        )

    result = await Retriever(fake_store, fake_embedder).retrieve("rank fusion", "rerank")

    assert [c.content for c in result.chunks] == [texts[1], texts[2], texts[0]]
    assert [c.score for c in result.chunks] == [3.0, 2.0, 1.0]
    assert reranker == [(settings.reranker_model, retrieval.reranker_device())]


async def test_a_reranker_that_cant_load_is_an_error_not_hybrid(
    fake_store, fake_embedder, monkeypatch
):
    # Regression: loading on a full GPU failed, and rerank quietly returned
    # hybrid's order, so the benchmark would have compared hybrid with itself.
    def load(model_name, device):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(retrieval, "_load_reranker", load)
    await fake_store.upsert_document(
        "https://a.example",
        None,
        "rank fusion",
        [Chunk("rank fusion", 2)],
        fake_embedder.embed(["rank fusion"]),
    )
    with pytest.raises(retrieval.RerankerUnavailable, match="out of memory.*RERANKER_DEVICE"):
        await Retriever(fake_store, fake_embedder).retrieve("rank fusion", "rerank")

    orch = Orchestrator(
        fake_store, retrieval_strategy="rerank", embedder=fake_embedder, llm=FakeLLM("x")
    )
    with pytest.raises(retrieval.RerankerUnavailable):
        await orch.setup()  # before the first question


async def test_the_reranker_loads_at_setup_without_blocking_the_loop(
    fake_store, fake_embedder, monkeypatch
):
    import asyncio
    import time

    from src.orchestrator import Orchestrator
    from tests.fakes import FakeLLM

    def slow_load(model_name, device):
        time.sleep(0.3)  # a model load holds the thread, not the loop
        return FakeCrossEncoder()

    monkeypatch.setattr(retrieval, "_load_reranker", slow_load)
    ticks = 0

    async def ticker():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.02)
            ticks += 1

    orch = Orchestrator(fake_store, retrieval_strategy="rerank", embedder=fake_embedder,
                        llm=FakeLLM("x"))  # fmt: skip
    task = asyncio.create_task(ticker())
    await orch.setup()
    task.cancel()
    assert ticks >= 5  # the loop kept running while the model loaded


def test_auto_puts_the_reranker_on_the_gpu_only_if_there_is_one(monkeypatch):
    import sys
    import types

    monkeypatch.setattr(settings, "reranker_device", "auto")
    for available, device in ((True, "cuda"), (False, "cpu")):
        cuda = types.SimpleNamespace(is_available=lambda a=available: a)
        monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))
        assert retrieval.reranker_device() == device
    monkeypatch.setattr(settings, "reranker_device", "cpu")
    assert retrieval.reranker_device() == "cpu"


async def test_setup_loads_the_llm_before_the_gpu_models(fake_store, fake_embedder, monkeypatch):
    # Loaded after the embedder and reranker, qwen got less of the GPU and
    # generated ~35% slower, more than the GPU reranker saved.
    from src.orchestrator import Orchestrator
    from tests.fakes import FakeLLM

    events: list[str] = []
    llm = FakeLLM("x")

    async def preload():
        events.append("llm")

    monkeypatch.setattr(llm, "preload", preload)
    monkeypatch.setattr(fake_embedder, "place", lambda: events.append("embedder"))
    monkeypatch.setattr(
        retrieval, "_load_reranker", lambda *a: events.append("reranker") or FakeCrossEncoder()
    )
    orch = Orchestrator(fake_store, retrieval_strategy="rerank", embedder=fake_embedder, llm=llm)
    await orch.setup()
    assert events == ["llm", "embedder", "reranker"]
