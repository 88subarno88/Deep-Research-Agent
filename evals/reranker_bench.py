"""
Rerankers compared on speed and on the S11 relevance labels.

    python -m evals.reranker_bench            # needs corpus v1 and a GPU for cuda rows

For every sub-question of the saved plans, `rerank`'s candidates (hybrid's
fused top overfetch_k) are fetched from corpus v1 once, then scored by each
reranker configuration. Speed is the mean time per call. Quality is recall@5,
MRR and nDCG@5 against the Haiku labels (evals/retrieval_eval.py), on
condensed rankings: chunks nobody labelled are skipped rather than counted as
irrelevant (Sakai 2007), and the share of the top 5 that was labelled is
reported beside them. The pooled `rerank` rankings (bge-reranker-base, CPU,
full precision) are the reference row.
"""

from __future__ import annotations

import argparse
import asyncio
import time
from statistics import mean

from evals import corpus as corpora
from evals import retrieval_eval as rv
from evals.judge import Judge
from evals.labelling import read_jsonl
from src.config import settings
from src.logging_setup import configure_logging
from src.memory.retrieval import Retriever, _rrf_fuse
from src.memory.store import MemoryStore
from src.models.embeddings import EmbeddingClient

CONFIGS = (
    ("BAAI/bge-reranker-base", "cuda"),
    ("cross-encoder/ms-marco-MiniLM-L-6-v2", "cuda"),
    ("cross-encoder/ms-marco-MiniLM-L-6-v2", "cpu"),
)


def condensed(ranking: list[int], grades: dict[int, int]) -> list[int]:
    return [i for i in ranking if i in grades]


def quality(rankings: dict[str, list[int]], qrels: dict, rows: list[dict]) -> dict:
    """Mean metrics over questions (sub-questions averaged within each), and
    the share of each top 5 that is labelled."""
    per_q: dict[str, list[dict]] = {}
    judged = []
    for row in rows:
        grades = qrels.get(row["key"])
        ranking = rankings.get(row["key"])
        if grades is None or ranking is None:
            continue
        judged.append(mean(i in grades for i in ranking[: rv.K]) if ranking else 0.0)
        s = rv.scores(condensed(ranking, grades), grades)
        if s:
            per_q.setdefault(row["qid"], []).append(s)
    out = {m: mean(mean(s[m] for s in subs) for subs in per_q.values()) for m in rv.METRIC_NAMES}
    return out | {"judged@5": mean(judged), "questions": len(per_q)}


async def candidates(rows: list[dict]) -> dict[str, list]:
    """rerank's candidates per sub-question: hybrid's fused top overfetch_k."""
    store = MemoryStore(corpora.database_url(rv.CORPUS))
    retriever = Retriever(store, EmbeddingClient())
    out = {}
    try:
        for row in rows:
            q = row["subquestion"]
            qvec = await retriever.embedder.embed_query_async(q)
            dense, sparse = await asyncio.gather(
                store.dense_search(qvec, settings.overfetch_k),
                store.keyword_search(q, settings.overfetch_k),
            )
            out[row["key"]] = _rrf_fuse(dense, sparse, k=settings.rrf_k)[: settings.overfetch_k]
    finally:
        await store.close()
    return out


def rerank_all(model_name: str, device: str, rows: list[dict], cands: dict) -> tuple[dict, float]:
    import torch
    from sentence_transformers import CrossEncoder

    kwargs = {"model_kwargs": {"torch_dtype": torch.float16}} if device == "cuda" else {}
    model = CrossEncoder(model_name, device=device, **kwargs)
    rankings, seconds = {}, []
    for row in rows:
        chunks = cands[row["key"]]
        t = time.perf_counter()
        scores = model.predict([(row["subquestion"], c.content) for c in chunks])
        seconds.append(time.perf_counter() - t)
        order = sorted(zip(chunks, scores, strict=True), key=lambda p: -p[1])
        rankings[row["key"]] = [c.chunk_id for c, _ in order[: rv.POOL_DEPTH]]
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return rankings, mean(seconds[1:]) if len(seconds) > 1 else seconds[0]


def overlap(a: dict[str, list[int]], b: dict[str, list[int]]) -> float:
    """Mean share of the top 5 two rankings have in common."""
    return mean(len(set(a[k][: rv.K]) & set(b[k][: rv.K])) / rv.K for k in a if k in b)


async def main_async(limit: int | None) -> None:
    rows = read_jsonl(rv.RANKINGS_PATH)[:limit]
    qrels = rv.load_qrels(rv.labels_path(Judge.from_spec(rv.LABEL_JUDGE)))
    cands = await candidates(rows)
    reference = {r["key"]: [i for i, _ in r["rankings"]["rerank"]] for r in rows}
    results = [("BAAI/bge-reranker-base", "cpu (pooled reference)", reference, None)]
    for model_name, device in CONFIGS:
        rankings, sec = rerank_all(model_name, device, rows, cands)
        results.append((model_name, device, rankings, sec))

    print(
        f"| Reranker | Device | s per call ({settings.overfetch_k} pairs) | "
        "Recall@5 | MRR | nDCG@5 | Labelled top 5 | Top 5 shared with reference |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for model_name, device, rankings, sec in results:
        q = quality(rankings, qrels, rows)
        print(
            f"| {model_name} | {device} | {'-' if sec is None else f'{sec:.2f}'} | "
            f"{q['recall']:.3f} | {q['mrr']:.3f} | {q['ndcg']:.3f} | {q['judged@5']:.0%} | "
            f"{overlap(rankings, reference):.0%} |"
        )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--limit", type=int, help="only the first N sub-questions")
    args = ap.parse_args(argv)
    configure_logging()
    asyncio.run(main_async(args.limit))


if __name__ == "__main__":
    main()
