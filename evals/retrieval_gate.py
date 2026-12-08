"""
The retrieval regression gate: a mini corpus that CI can search without models.

    python -m evals.retrieval_gate build     # from corpus v1 and its labels

`build` takes QUESTIONS questions' labelled sub-questions, every chunk their
strategies pooled, and other questions' pooled chunks as distractors (on the
same topics, so they compete). The fixture holds no readable text:

- Words: each chunk keeps its word positions, but every word Postgres would
  index is replaced by a keyed hash, and every other word by "the" (a stop
  word, which keeps the positions). Full-text search and ts_rank_cd work on
  the hashed text as on the original; the sub-questions are hashed with the
  same key.
- Vectors: chunk and query embeddings are multiplied by one random rotation.
  Rotation keeps every cosine similarity, so dense search ranks exactly as
  before, but the vectors no longer fit the embedding model.

The key and the rotation are thrown away after the build. Dense and hybrid
search (both arms, RRF) then run in CI on pgvector alone. What the gate can't
see: the embedding model, the tokenizer config and the reranker, which needs
the cross-encoder.

tests/integration/test_retrieval_gate.py loads the fixture into a fresh
database and fails if recall@5, MRR or nDCG@5 of dense_only or hybrid falls
below the recorded value. After an intended change, record new values with
DRA_RECORD_RETRIEVAL_GATE=1 and commit them with the change.
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import hashlib
import hmac
import json
import os
import random
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

from evals import corpus as corpora
from evals import retrieval_eval as rv
from evals.judge import Judge
from evals.labelling import read_jsonl
from src.config import settings
from src.logging_setup import configure_logging
from src.memory.retrieval import Retriever
from src.memory.store import MemoryStore
from src.models.embeddings import EmbeddingClient

FIXTURE_DIR = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "retrieval_mini"
CHUNKS_PATH = FIXTURE_DIR / "chunks.jsonl.gz"
QUERIES_PATH = FIXTURE_DIR / "queries.json"
EXPECTED_PATH = FIXTURE_DIR / "expected.json"
STRATEGIES = ("dense_only", "hybrid")
QUESTIONS = 10
SIZE = 1000  # chunks in the mini corpus
SEED = 11
DIGITS = 5  # embedding precision kept
TOLERANCE = 0.005
FILLER = "the"  # a stop word: takes a position, never indexed

_POSITION = re.compile(r"'((?:[^']|'')+)':([\d,A-D]+)")


# ---- hiding the text ----


def token(key: bytes, lexeme: str) -> str:
    """A keyed hash of a lexeme that Postgres indexes as itself: letters and
    digits, so the english config passes it through the `simple` dictionary."""
    return "h" + hmac.new(key, lexeme.encode(), hashlib.sha256).hexdigest()[:11] + "0"


def positions(tsvector: str) -> dict[int, list[str]]:
    """Postgres's text form of a tsvector ('word':1,5 'other':2) as position -> lexemes."""
    out: dict[int, list[str]] = defaultdict(list)
    for lexeme, where in _POSITION.findall(tsvector):
        for p in where.split(","):
            out[int(p.rstrip("ABCD"))].append(lexeme.replace("''", "'"))
    return out


def hashed_text(key: bytes, tsvector: str) -> str:
    """Hashed lexemes at their positions, stop-word filler between them."""
    at = positions(tsvector)
    words: list[str] = []
    for p in range(1, max(at, default=0) + 1):
        if p in at:
            words.extend(token(key, lex) for lex in sorted(at[p]))
        else:
            words.append(FILLER)
    return " ".join(words)


def random_rotation(dim: int, seed: int):
    """A uniformly random orthogonal matrix (QR of a Gaussian matrix, signs fixed)."""
    import numpy as np

    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.standard_normal((dim, dim)))
    return q * np.sign(np.diag(r))


def rotate(rotation, vector: list[float]) -> list[float]:
    return [round(float(x), DIGITS) for x in rotation @ vector]


# ---- building the fixture ----


def pick(rankings: list[dict], qrels: dict, seed: int = SEED) -> tuple[list[dict], list[dict]]:
    """QUESTIONS questions' sub-questions that have a chunk graded 2, and the
    other questions' rows (their pools are the distractors)."""
    usable = [
        r for r in rankings
        if any(g >= rv.MIN_GRADE for g in qrels.get(r["key"], {}).values())
    ]  # fmt: skip
    qids = sorted({r["qid"] for r in usable})
    chosen = set(random.Random(seed).sample(qids, min(QUESTIONS, len(qids))))
    return (
        [r for r in usable if r["qid"] in chosen],
        [r for r in rankings if r["qid"] not in chosen],
    )


async def _chunk_rows(store: MemoryStore, ids: list[int]) -> list[dict]:
    pg = await store.connect()
    async with pg.acquire() as conn:
        rows = await conn.fetch(
            """SELECT id, content_tsv::text AS tsv, embedding::text AS embedding
               FROM chunks WHERE id = ANY($1::int[]) ORDER BY id""",
            ids,
        )
    return [dict(r) for r in rows]


async def _query_lexemes(store: MemoryStore, text: str) -> str:
    pg = await store.connect()
    async with pg.acquire() as conn:
        return await conn.fetchval("SELECT to_tsvector('english', $1)::text", text)


async def build(spec: str = rv.LABEL_JUDGE) -> None:
    rankings = read_jsonl(rv.RANKINGS_PATH)
    qrels = rv.load_qrels(rv.labels_path(Judge.from_spec(spec)))
    rows, others = pick(rankings, qrels)
    pooled = {i for r in rows for i in rv.pooled_ids(r)}
    distractors = sorted({i for r in others for i in rv.pooled_ids(r)} - pooled)
    extra = random.Random(SEED).sample(distractors, max(0, SIZE - len(pooled)))

    key = os.urandom(32)
    rotation = random_rotation(384, int.from_bytes(os.urandom(8)))
    store = MemoryStore(corpora.database_url(rv.CORPUS))
    try:
        raw = await _chunk_rows(store, sorted(pooled | set(extra)))
        query_tsv = {r["key"]: await _query_lexemes(store, r["subquestion"]) for r in rows}
    finally:
        await store.close()
    chunks = [
        {
            "id": c["id"],
            "text": hashed_text(key, c["tsv"]),
            "embedding": rotate(
                rotation, [float(x) for x in c["embedding"].strip("[]").split(",")]
            ),
        }
        for c in raw
    ]
    embedder = EmbeddingClient()
    queries = [
        {
            "key": r["key"],
            "qid": r["qid"],
            "query": hashed_text(key, query_tsv[r["key"]]),
            "grades": {str(i): g for i, g in sorted(qrels[r["key"]].items())},
            "embedding": rotate(rotation, embedder.embed_query(r["subquestion"])),
        }
        for r in rows
    ]
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    with gzip.open(CHUNKS_PATH, "wt", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c) + "\n")
    QUERIES_PATH.write_text(
        json.dumps(
            {
                "corpus": rv.CORPUS,
                "embedding_model": settings.embedding_model,
                "labels": spec,
                "queries": queries,
            },
            indent=1,
        )
        + "\n"
    )
    print(
        f"{len(queries)} sub-questions of {len({q['qid'] for q in queries})} questions, "
        f"{len(chunks)} chunks ({len(pooled)} pooled for them) -> {FIXTURE_DIR}"
    )


# ---- running the gate ----


def load_fixture() -> tuple[list[dict], dict]:
    with gzip.open(CHUNKS_PATH, "rt", encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]
    return chunks, json.loads(QUERIES_PATH.read_text())


async def load_into(store: MemoryStore, chunks: list[dict]) -> None:
    """Insert the chunks with their ids into a migrated, empty database."""
    pg = await store.connect()
    async with pg.acquire() as conn:
        await conn.executemany(
            "INSERT INTO chunks (id, content, embedding) VALUES ($1, $2, $3)",
            [(c["id"], c["text"], c["embedding"]) for c in chunks],
        )


class RecordedQueries:
    """Stands in for the embedding model: the query vectors saved with the fixture."""

    def __init__(self, queries: list[dict]):
        self.vectors = {q["query"]: q["embedding"] for q in queries}

    async def embed_query_async(self, text: str) -> list[float]:
        return self.vectors[text]


async def _ranked(retriever: Retriever, query: str, strategy: str) -> list[int]:
    """The top POOL_DEPTH ids, ranked as the pool was."""
    keep = settings.retrieval_k
    settings.retrieval_k = rv.POOL_DEPTH
    try:
        result = await retriever.retrieve(query, strategy)
    finally:
        settings.retrieval_k = keep
    return [c.chunk_id for c in result.chunks]


async def measure(store: MemoryStore, queries: list[dict]) -> dict[str, dict[str, float]]:
    """Mean recall@5, MRR and nDCG@5 over questions, per strategy."""
    retriever = Retriever(store, RecordedQueries(queries))
    out = {}
    for strategy in STRATEGIES:
        per_q: dict[str, list[dict]] = defaultdict(list)
        for q in queries:
            ranking = await _ranked(retriever, q["query"], strategy)
            s = rv.scores(ranking, {int(i): g for i, g in q["grades"].items()})
            if s:
                per_q[q["qid"]].append(s)
        out[strategy] = {
            m: round(mean(mean(s[m] for s in subs) for subs in per_q.values()), 4)
            for m in rv.METRIC_NAMES
        }
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="write the mini corpus from corpus v1 (needs its database)")
    b.add_argument("--judge", default=rv.LABEL_JUDGE, help="whose labels to use")
    args = ap.parse_args(argv)
    configure_logging()
    if args.command == "build":
        asyncio.run(build(args.judge))


if __name__ == "__main__":
    main()
