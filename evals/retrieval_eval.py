"""
Retrieval-only eval: did the right chunks come back, before any writing?

    python -m evals.retrieval_eval pool                    # each strategy's top 10
    python -m evals.retrieval_eval label                   # grade the pooled chunks
    python -m evals.retrieval_eval label --check --judge claude-code/claude-sonnet-5-5
    python -m evals.retrieval_eval report                  # recall@5, MRR, nDCG@5

`pool` runs dense_only, hybrid and rerank on every sub-question of the saved
plans (corpus/plans_v1.jsonl), against frozen corpus v1, exactly as a
benchmark run retrieves, and keeps each strategy's top 10 (TREC-style
pooling). `label` has a model grade every pooled chunk against its
sub-question: 2 answers it, 1 partly useful, 0 not useful. The chunks are
shuffled first, so their order says nothing about any strategy's ranking.
`--check` labels a random 20% of the sub-questions again with a second model,
for the agreement rate. `report` scores the saved rankings against the labels
in seconds, with no database or model.

Everything is saved under evals/labels/retrieval/ as chunk ids, scores and
grades; chunk text stays in the corpus database.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from evals import corpus as corpora
from evals.generate import git_state
from evals.judge import Judge, run_bounded
from evals.labelling import LABELS_DIR, read_jsonl
from src.config import settings
from src.logging_setup import configure_logging
from src.memory.retrieval import Retriever, load_reranker
from src.memory.store import MemoryStore
from src.models.embeddings import EmbeddingClient
from src.models.llm import StructuredOutputError
from src.models.providers import ClaudeCodeLimitReached
from src.observability import CostTracker

CORPUS = "v1"
RETRIEVAL_DIR = LABELS_DIR / "retrieval"
RANKINGS_PATH = RETRIEVAL_DIR / f"rankings_{CORPUS}.jsonl"
MANIFEST_PATH = RETRIEVAL_DIR / f"rankings_{CORPUS}.manifest.json"
STRATEGIES = ("dense_only", "hybrid", "rerank")
POOL_DEPTH = 10
LABEL_JUDGE = "claude-code/claude-haiku-5-5"
CHECK_SHARE = 0.2
SEED = 11  # step S11


# ---- the pool ----


def subquestions(plan_rows: list[dict]) -> list[dict]:
    """Every sub-question of the saved plans, keyed question id / sub-question id."""
    out = []
    for row in plan_rows:
        for sq in row["subquestions"]:
            out.append(
                {
                    "key": f"{row['id']}/{sq['id']}",
                    "qid": row["id"],
                    "question": row["question"],
                    "subquestion": sq["question"],
                }
            )
    return out


async def pool(retriever: Retriever, items: list[dict], out: Path = RANKINGS_PATH) -> None:
    """Each strategy's top POOL_DEPTH for every sub-question, as ids and scores."""
    done = {r["key"] for r in read_jsonl(out)}
    out.parent.mkdir(parents=True, exist_ok=True)
    for i, item in enumerate(items):
        if item["key"] in done:
            continue
        rankings = {}
        for strategy in STRATEGIES:
            result = await retriever.retrieve(item["subquestion"], strategy)
            rankings[strategy] = [[c.chunk_id, round(c.score, 6)] for c in result.chunks]
        with out.open("a") as f:
            f.write(json.dumps(item | {"rankings": rankings}, ensure_ascii=False) + "\n")
        if i % 25 == 0:
            print(f"pooled {i + 1} of {len(items)}", flush=True)


def pooled_ids(row: dict) -> list[int]:
    """The union of the strategies' rankings, in first-seen order."""
    seen: dict[int, None] = {}
    for strategy in STRATEGIES:
        for chunk_id, _ in row["rankings"][strategy]:
            seen.setdefault(chunk_id, None)
    return list(seen)


# ---- the labels ----

GRADER_SYSTEM = """You judge search results for a research assistant. You get a research
QUESTION, one SUB-QUESTION of it (what was searched for), and numbered PASSAGES.

Grade how useful each passage is for answering the SUB-QUESTION:
2 = answers it, or states a key fact needed to answer it
1 = on topic and partly useful: background, a related detail, or part of the answer
0 = not useful: off-topic, or it only shares words with the sub-question

Judge each passage by its content alone, not by its position or source. Grade
every passage exactly once.

Return JSON: {"grades": [{"n": <passage number>, "grade": 0, 1 or 2}, ...]}"""


class PassageGrade(BaseModel):
    n: int
    grade: Literal[0, 1, 2]


class RelevanceGrades(BaseModel):
    grades: list[PassageGrade]


class IncompleteGrades(ValueError):
    """The grader skipped a passage, graded one twice, or invented one."""


def grader_prompt(item: dict, chunks: list[dict]) -> str:
    passages = "\n\n".join(
        f"[{n}] {c['title'] or 'Untitled'}\n{c['content']}" for n, c in enumerate(chunks, 1)
    )
    return (
        f"QUESTION: {item['question']}\n\nSUB-QUESTION: {item['subquestion']}\n\n"
        f"PASSAGES:\n\n{passages}"
    )


def shuffled(key: str, ids: list[int]) -> list[int]:
    """The pool in an order that depends only on the sub-question."""
    order = sorted(ids)
    random.Random(f"{SEED}:{key}").shuffle(order)
    return order


async def fetch_chunks(store: MemoryStore, ids: list[int]) -> dict[int, dict]:
    pg = await store.connect()
    async with pg.acquire() as conn:
        rows = await conn.fetch(
            "SELECT id, content, source_title FROM chunks WHERE id = ANY($1::int[])", ids
        )
    return {r["id"]: {"content": r["content"], "title": r["source_title"]} for r in rows}


async def grade_pool(judge: Judge, item: dict, chunks: dict[int, dict]) -> dict[int, int]:
    """One call: every pooled chunk of one sub-question, graded 0-2."""
    order = shuffled(item["key"], list(chunks))
    reply = await judge.llm.generate_structured(
        grader_prompt(item, [chunks[i] for i in order]),
        RelevanceGrades,
        system=GRADER_SYSTEM,
        temperature=judge.temperature,
        cost=judge.cost,
    )
    numbers = [g.n for g in reply.grades]
    if sorted(numbers) != list(range(1, len(order) + 1)):
        raise IncompleteGrades(f"{item['key']}: graded {sorted(numbers)} of 1..{len(order)}")
    return {order[g.n - 1]: g.grade for g in reply.grades}


def labels_path(judge: Judge, check: bool = False) -> Path:
    return RETRIEVAL_DIR / f"qrels_{CORPUS}__{judge.slug}{'__check' if check else ''}.jsonl"


def check_sample(rows: list[dict], share: float = CHECK_SHARE) -> list[dict]:
    """A random share of the sub-questions, the same every time."""
    rows = sorted(rows, key=lambda r: r["key"])
    return sorted(
        random.Random(SEED).sample(rows, round(len(rows) * share)), key=lambda r: r["key"]
    )


async def label(judge: Judge, rows: list[dict], store: MemoryStore, out: Path) -> tuple[int, int]:
    """Grade every row's pool not graded yet; returns (graded now, failures)."""
    done = {r["key"] for r in read_jsonl(out)}
    todo = [r for r in rows if r["key"] not in done]
    commit = git_state()["commit"]
    failures = 0

    async def one(row: dict) -> None:
        nonlocal failures
        chunks = await fetch_chunks(store, pooled_ids(row))
        own = Judge(judge.provider, judge.model, judge.llm, CostTracker(max_tokens=None))
        try:
            grades = await grade_pool(own, row, chunks)
        except (StructuredOutputError, IncompleteGrades) as exc:
            failures += 1  # left out; the next run tries it again
            print(f"unusable grades for {row['key']}: {exc}", file=sys.stderr, flush=True)
            return
        record = {
            "key": row["key"],
            "qid": row["qid"],
            "grades": {str(i): g for i, g in sorted(grades.items())},
            "judge": judge.spec,
            "cost": own.cost.summary(),
            "commit": commit,
        }
        with out.open("a") as f:
            f.write(json.dumps(record) + "\n")

    try:
        await run_bounded(todo, one, settings.eval_concurrency)
    finally:
        await judge.llm.aclose()
    return len(todo) - failures, failures


# ---- commands ----


async def _pool_command() -> None:
    manifest = corpora.load_manifest(CORPUS)
    stats = await corpora.verify_database(CORPUS, manifest)
    rows = corpora.read_plan_rows(corpora.files(CORPUS).plans)
    items = subquestions(rows)
    settings.retrieval_k = POOL_DEPTH  # the pool depth; overfetch_k (20) stays
    load_reranker()
    store = MemoryStore(corpora.database_url(CORPUS))
    try:
        await pool(Retriever(store, EmbeddingClient()), items)
    finally:
        await store.close()
    MANIFEST_PATH.write_text(
        json.dumps(
            {
                "corpus": CORPUS,
                "chunk_fingerprint": stats.get("chunk_fingerprint"),
                "plans": str(corpora.files(CORPUS).plans.name),
                "subquestions": len(items),
                "depth": POOL_DEPTH,
                "strategies": list(STRATEGIES),
                "settings": {
                    "overfetch_k": settings.overfetch_k,
                    "rrf_k": settings.rrf_k,
                    "embedding_model": settings.embedding_model,
                    "reranker_model": settings.reranker_model,
                },
                "commit": git_state()["commit"],
            },
            indent=2,
        )
        + "\n"
    )


async def _label_command(spec: str, check: bool) -> None:
    rows = read_jsonl(RANKINGS_PATH)
    if not rows:
        sys.exit(f"error: no rankings at {RANKINGS_PATH}; run `pool` first")
    if check:
        rows = check_sample(rows)
    judge = Judge.from_spec(spec)
    out = labels_path(judge, check)
    out.parent.mkdir(parents=True, exist_ok=True)
    store = MemoryStore(corpora.database_url(CORPUS))
    try:
        graded, failures = await label(judge, rows, store, out)
    except ClaudeCodeLimitReached as exc:
        sys.exit(
            f"stopped: {exc}\n{len(read_jsonl(out))} of {len(rows)} sub-questions are saved; "
            "run the same command again after the limit resets."
        )
    finally:
        await store.close()
    print(f"{len(read_jsonl(out))} of {len(rows)} sub-questions labelled -> {out}")
    if failures:
        print(f"{failures} unusable this time; run again to retry them")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("pool", help="rank every sub-question with each strategy (needs corpus v1)")
    lab = sub.add_parser("label", help="grade the pooled chunks with a model")
    lab.add_argument("--judge", default=LABEL_JUDGE, help="provider/model")
    lab.add_argument("--check", action="store_true", help=f"only a random {CHECK_SHARE:.0%}")
    args = ap.parse_args(argv)
    configure_logging()
    if args.command == "pool":
        asyncio.run(_pool_command())
    elif args.command == "label":
        asyncio.run(_label_command(args.judge, args.check))


if __name__ == "__main__":
    main()
