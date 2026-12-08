"""
Retrieval strategies compared in the benchmark.

Three levels, selected per run:
  - dense_only:  vector search alone (the baseline)
  - hybrid:      dense + keyword fused with Reciprocal Rank Fusion (RRF)
  - rerank:      hybrid over-fetch, then a cross-encoder reranks the shortlist

Why each matters:
  - Dense (bi-encoder) embeds query and chunk separately -> fast, catches
    paraphrase/meaning, but misses exact IDs, rare names, code tokens.
  - Sparse keyword (BM25-ish) nails those exact terms but misses synonyms.
  - RRF fuses two ranked lists without needing comparable scores.
  - A cross-encoder reads (query, chunk) *together* -> far more accurate
    relevance, but too slow to run over the whole corpus, so we only rerank the
    over-fetched shortlist. Bi-encoder for recall, cross-encoder for precision.
"""

from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass
from functools import lru_cache

from src.config import settings
from src.memory.store import MemoryStore, Retrieved
from src.models.embeddings import EmbeddingClient
from src.observability import span

RETRIEVAL_STRATEGIES = ("dense_only", "hybrid", "rerank")


@dataclass
class RetrievalResult:
    chunks: list[Retrieved]
    strategy: str


def _rrf_fuse(*ranked_lists: list[Retrieved], k: int = 60) -> list[Retrieved]:
    """Reciprocal Rank Fusion: score = sum 1/(k + rank). Higher = better."""
    scores: dict[int, float] = {}
    best: dict[int, Retrieved] = {}
    for ranked in ranked_lists:
        for rank, item in enumerate(ranked):
            scores[item.chunk_id] = scores.get(item.chunk_id, 0.0) + 1.0 / (k + rank + 1)
            best.setdefault(item.chunk_id, item)
    fused = sorted(best.values(), key=lambda c: scores[c.chunk_id], reverse=True)
    for c in fused:
        c.score = scores[c.chunk_id]
    return fused


class RerankerUnavailable(RuntimeError):
    """The cross-encoder couldn't be loaded, so `rerank` can't run."""


def reranker_device() -> str:
    """The configured device, with "auto" resolved: the GPU if there is one."""
    if settings.reranker_device != "auto":
        return settings.reranker_device
    try:
        import torch
    except ImportError:  # no ML stack (CI); a real load would fail anyway
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=1)
def _load_reranker(model_name: str, device: str):
    """The cross-encoder; in half precision on a GPU (same rankings, half the memory)."""
    from sentence_transformers import CrossEncoder

    if device.startswith("cuda"):
        import torch

        return CrossEncoder(model_name, device=device, model_kwargs={"torch_dtype": torch.float16})
    return CrossEncoder(model_name, device=device)


# One rerank at a time on a GPU: each takes ~0.1 s there, and concurrent ones
# would add their activations to memory the LLM shares.
_gpu_lock = threading.Lock()


def _predict(model, pairs: list[tuple[str, str]], device: str):
    if device.startswith("cuda"):
        with _gpu_lock:
            return model.predict(pairs)
    return model.predict(pairs)


def load_reranker():
    """The configured cross-encoder, loaded once per process.

    There is no fallback: `rerank` silently returning hybrid's order (as it
    did when loading on a full GPU failed) would make the benchmark compare
    hybrid with itself.
    """
    device = reranker_device()
    try:
        return _load_reranker(settings.reranker_model, device)
    except Exception as exc:
        raise RerankerUnavailable(
            f"can't load reranker {settings.reranker_model} on {device}: "
            f"{exc!r}. If the GPU is full, set RERANKER_DEVICE=cpu."
        ) from exc


class Retriever:
    def __init__(self, store: MemoryStore, embedder: EmbeddingClient):
        self.store = store
        self.embedder = embedder

    async def retrieve(self, query: str, strategy: str = "hybrid") -> RetrievalResult:
        if strategy not in RETRIEVAL_STRATEGIES:
            raise ValueError(
                f"unknown retrieval strategy {strategy!r}; expected one of {RETRIEVAL_STRATEGIES}"
            )
        with span("embed", kind="query"):
            qvec = await self.embedder.embed_query_async(query)
        if strategy == "dense_only":
            with span("retrieve", strategy=strategy):
                chunks = await self.store.dense_search(qvec, settings.retrieval_k)
            return RetrievalResult(chunks, "dense_only")

        # hybrid + rerank both start by over-fetching from both arms in parallel.
        with span("retrieve", strategy=strategy):
            dense, sparse = await asyncio.gather(
                self.store.dense_search(qvec, settings.overfetch_k),
                self.store.keyword_search(query, settings.overfetch_k),
            )
        fused = _rrf_fuse(dense, sparse, k=settings.rrf_k)

        if strategy == "hybrid":
            return RetrievalResult(fused[: settings.retrieval_k], "hybrid")

        # strategy == "rerank" (validated above)
        reranked = await self._rerank(query, fused[: settings.overfetch_k])
        return RetrievalResult(reranked[: settings.retrieval_k], "rerank")

    async def _rerank(self, query: str, candidates: list[Retrieved]) -> list[Retrieved]:
        if not candidates:
            return candidates
        model = await asyncio.to_thread(load_reranker)  # cached after the first load
        pairs = [(query, c.content) for c in candidates]
        with span("rerank", candidates=len(pairs)):
            scores = await asyncio.to_thread(_predict, model, pairs, reranker_device())
        for c, s in zip(candidates, scores, strict=True):
            c.score = float(s)
        return sorted(candidates, key=lambda c: c.score, reverse=True)
