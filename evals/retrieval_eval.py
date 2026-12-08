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
import math
import random
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean
from typing import Literal

from pydantic import BaseModel

from evals import corpus as corpora
from evals.calibrate import cohen_kappa
from evals.compare import _average_ranks, _percentile, bootstrap_ci, holm, paired_bootstrap_p
from evals.dataset import QUESTION_TYPES, load_dataset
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


# ---- the report ----

K = 5  # what the agent keeps per sub-question (settings.retrieval_k)
# Relevant, for recall and MRR: graded 2, "answers it". The pools are rich
# (most chunks get at least a 1), so 1 would count nearly the whole pool.
MIN_GRADE = 2


def load_qrels(path: Path) -> dict[str, dict[int, int]]:
    return {r["key"]: {int(i): g for i, g in r["grades"].items()} for r in read_jsonl(path)}


def scores(ranking: list[int], grades: dict[int, int], min_grade: int = MIN_GRADE) -> dict | None:
    """recall@K, MRR and nDCG@K of one ranking; None if the pool has nothing relevant.

    Recall is capped, as in BEIR: the relevant chunks in the top K over the
    most the top K could hold, min(relevant in the pool, K). MRR is 1 over
    the rank of the first relevant chunk in the top POOL_DEPTH, 0 if none.
    nDCG uses the grades as gains (2^g - 1) and the pool's best order as ideal.
    """
    relevant = {i for i, g in grades.items() if g >= min_grade}
    if not relevant:
        return None
    first = next((n for n, i in enumerate(ranking, 1) if i in relevant), None)

    def dcg(gs: list[int]) -> float:
        return sum((2**g - 1) / math.log2(n + 1) for n, g in enumerate(gs[:K], 1))

    ideal = dcg(sorted(grades.values(), reverse=True))
    return {
        "recall": len(relevant & set(ranking[:K])) / min(len(relevant), K),
        "mrr": 1 / first if first else 0.0,
        "ndcg": dcg([grades.get(i, 0) for i in ranking]) / ideal,
    }


METRIC_NAMES = {"recall": f"Recall@{K}", "mrr": "MRR", "ndcg": f"nDCG@{K}"}


def per_question(
    rankings: list[dict], qrels: dict[str, dict[int, int]], min_grade: int = MIN_GRADE
) -> dict[str, dict[str, dict[str, float]]]:
    """strategy -> question id -> metric -> mean over its sub-questions.

    Only sub-questions with labels and at least one relevant pooled chunk
    count; a question with none of those is left out.
    """
    sums: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in rankings:
        grades = qrels.get(row["key"])
        if grades is None:
            continue
        for strategy in STRATEGIES:
            s = scores([i for i, _ in row["rankings"][strategy]], grades, min_grade)
            if s is None:
                continue
            for metric, v in s.items():
                sums[strategy][row["qid"]][metric].append(v)
    return {
        strategy: {qid: {m: mean(vs) for m, vs in ms.items()} for qid, ms in qs.items()}
        for strategy, qs in sums.items()
    }


def grade_counts(qrels: dict[str, dict[int, int]]) -> Counter:
    return Counter(g for grades in qrels.values() for g in grades.values())


def _ci(values: list[float]) -> str:
    ci = bootstrap_ci(values)
    return f"{mean(values):.3f}" + (f" [{ci[0]:.2f}, {ci[1]:.2f}]" if ci else "")


def summary_table(pq: dict) -> str:
    lines = [
        "| Strategy | Questions | " + " | ".join(METRIC_NAMES.values()) + " |",
        "|---|---|" + "---|" * len(METRIC_NAMES),
    ]
    for strategy in STRATEGIES:
        qs = pq.get(strategy, {})
        cells = [_ci([q[m] for q in qs.values()]) if qs else "-" for m in METRIC_NAMES]
        lines.append(f"| {strategy} | {len(qs)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def paired_table(pq: dict) -> str:
    """Each pair of strategies on the questions both cover; Holm over the whole table."""
    tests = []
    for a, b in combinations(STRATEGIES, 2):
        shared = sorted(set(pq.get(a, {})) & set(pq.get(b, {})))
        for m in METRIC_NAMES:
            diffs = [pq[b][q][m] - pq[a][q][m] for q in shared]
            if diffs:
                tests.append((f"{b} - {a}", m, diffs))
    adjusted = holm([paired_bootstrap_p(d) for _, _, d in tests])
    lines = ["| Comparison | Metric | Difference [95% CI] | p (Holm) |", "|---|---|---|---|"]
    for (name, m, diffs), p in zip(tests, adjusted, strict=True):
        ci = bootstrap_ci(diffs)
        cell = f"{mean(diffs):+.3f}" + (f" [{ci[0]:+.2f}, {ci[1]:+.2f}]" if ci else "")
        lines.append(f"| {name} | {METRIC_NAMES[m]} | {cell} | {p:.3f} |")
    return "\n".join(lines)


def type_table(pq: dict, types: dict[str, str], metric: str = "ndcg") -> str:
    present = [t for t in QUESTION_TYPES if any(types.get(q) == t for s in pq.values() for q in s)]
    lines = [
        f"| {METRIC_NAMES[metric]} | " + " | ".join(present) + " |",
        "|---|" + "---|" * len(present),
    ]
    for strategy in STRATEGIES:
        cells = []
        for t in present:
            vs = [v[metric] for q, v in pq.get(strategy, {}).items() if types.get(q) == t]
            cells.append(f"{mean(vs):.3f} (n={len(vs)})" if vs else "-")
        lines.append(f"| {strategy} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def label_agreement(a: dict[str, dict[int, int]], b: dict[str, dict[int, int]]) -> dict:
    """Two labellers on the chunks both graded: kappa on 0/1/2 and on relevant or not."""
    pairs = [(a[k][i], b[k][i]) for k in sorted(set(a) & set(b)) for i in a[k] if i in b[k]]
    binary = [(x >= MIN_GRADE, y >= MIN_GRADE) for x, y in pairs]
    return {
        "subquestions": len(set(a) & set(b)),
        "chunks": len(pairs),
        "exact": mean(x == y for x, y in pairs) if pairs else None,
        "kappa": cohen_kappa(pairs),
        "binary_kappa": cohen_kappa(binary),
        "confusion": Counter(pairs),
    }


def agreement_section(main_qrels: dict, check_qrels: dict, rankings: list[dict], names) -> str:
    ag = label_agreement(main_qrels, check_qrels)
    if not ag["chunks"]:
        return ""
    first, second = names
    lines = [
        f"### Label agreement: {first} vs {second}",
        "",
        f"Both models graded {ag['chunks']} chunks of {ag['subquestions']} sub-questions. "
        "This is agreement between two models of one family, not with people.",
        "",
        f"- Same grade: {ag['exact']:.0%}; Cohen's kappa on 0/1/2: {_num(ag['kappa'])}",
        f"- Relevant or not (grade >= {MIN_GRADE}): kappa {_num(ag['binary_kappa'])}",
        "",
        f"| {first} \\ {second} | 0 | 1 | 2 |",
        "|---|---|---|---|",
    ]
    for x in (0, 1, 2):
        lines.append(
            f"| {x} | " + " | ".join(str(ag["confusion"][(x, y)]) for y in (0, 1, 2)) + " |"
        )
    subset = [r for r in rankings if r["key"] in check_qrels]
    lines += [
        "",
        f"The same sub-questions scored with each model's labels ({METRIC_NAMES['ndcg']}):",
        "",
    ]
    lines += ["| Labels | " + " | ".join(STRATEGIES) + " |", "|---|" + "---|" * len(STRATEGIES)]
    for name, q in ((first, main_qrels), (second, check_qrels)):
        pq = per_question(subset, q)
        cells = [
            f"{mean(v['ndcg'] for v in pq[s].values()):.3f}" if pq.get(s) else "-"
            for s in STRATEGIES
        ]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _num(v: float | None) -> str:
    return "-" if v is None else f"{v:.2f}"


def report(
    rankings: list[dict],
    qrels: dict[str, dict[int, int]],
    types: dict[str, str],
    judge: str,
    check: tuple[str, dict[str, dict[int, int]]] | None = None,
) -> str:
    pq = per_question(rankings, qrels)
    counts = grade_counts(qrels)
    labelled = [r for r in rankings if r["key"] in qrels]
    empty = sum(1 for r in labelled if not any(g >= MIN_GRADE for g in qrels[r["key"]].values()))
    total = sum(counts.values())
    parts = [
        f"## Retrieval (corpus {CORPUS}, labels by {judge})",
        "",
        f"{len(labelled)} of {len(rankings)} sub-questions labelled; "
        f"{total} pooled chunks graded "
        + ", ".join(f"{g}: {counts[g]} ({counts[g] / total:.0%})" for g in (2, 1, 0))
        + f". {empty} sub-questions have no relevant chunk in the pool and are left out. "
        f"Relevant means grade >= {MIN_GRADE}. Means over questions, 95% bootstrap CIs.",
        "",
        summary_table(pq),
        "",
        "Paired differences per question (bootstrap, Holm-adjusted over the table):",
        "",
        paired_table(pq),
        "",
        "By question type:",
        "",
        type_table(pq, types),
    ]
    if check:
        section = agreement_section(qrels, check[1], rankings, (judge, check[0]))
        if section:
            parts += ["", section]
    return "\n".join(parts) + "\n"


def _report_command(spec: str, check_spec: str | None) -> None:
    rankings = read_jsonl(RANKINGS_PATH)
    judge = Judge.from_spec(spec)
    qrels = load_qrels(labels_path(judge))
    if not qrels:
        sys.exit(f"error: no labels at {labels_path(judge)}; run `label` first")
    check = None
    if check_spec:
        second = Judge.from_spec(check_spec)
        check = (second.spec, load_qrels(labels_path(second, check=True)))
    types = {r["id"]: r.get("type") for r in load_dataset()}
    print(report(rankings, qrels, types, judge.spec, check))


# ---- the memory-hit threshold ----
#
# In live mode a worker skips the web when at least retrieval_k (5) chunks in
# memory score at least memory_hit_threshold by dense similarity. The
# threshold says "a chunk this close answers the sub-question", so it is
# chosen from the dense scores of the pooled chunks graded 2 and of the rest:
# the score that best separates the two (Youden's J, the largest gap between
# the share of graded-2 chunks above it and the share of the rest above it).

DENSE_PATH = RETRIEVAL_DIR / f"dense_scores_{CORPUS}.jsonl"
THRESHOLDS = [round(0.50 + 0.01 * i, 2) for i in range(46)]  # 0.50 to 0.95


async def dense_scores(store: MemoryStore, qvec: list[float], ids: list[int]) -> dict[int, float]:
    pg = await store.connect()
    async with pg.acquire() as conn:
        rows = await conn.fetch(
            "SELECT id, 1 - (embedding <=> $1) AS score FROM chunks WHERE id = ANY($2::int[])",
            qvec,
            ids,
        )
    return {r["id"]: float(r["score"]) for r in rows}


async def score_pools(
    embedder: EmbeddingClient, store: MemoryStore, rows: list[dict], out: Path = DENSE_PATH
) -> None:
    """The dense score of every pooled chunk, also those only BM25 or the reranker found."""
    done = {r["key"] for r in read_jsonl(out)}
    for row in rows:
        if row["key"] in done:
            continue
        qvec = await embedder.embed_query_async(row["subquestion"])
        found = await dense_scores(store, qvec, pooled_ids(row))
        record = {"key": row["key"], "scores": {str(i): round(s, 6) for i, s in found.items()}}
        with out.open("a") as f:
            f.write(json.dumps(record) + "\n")


def auc(positives: list[float], negatives: list[float]) -> float | None:
    """The chance a random positive outscores a random negative (ties count half)."""
    if not positives or not negatives:
        return None
    ranks = _average_ranks(positives + negatives)
    rank_sum = sum(ranks[: len(positives)])
    n_pos, n_neg = len(positives), len(negatives)
    return (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def threshold_rows(
    rankings: list[dict],
    qrels: dict[str, dict[int, int]],
    dense: dict[str, dict[int, float]],
    thresholds: list[float] = THRESHOLDS,
) -> list[dict]:
    """For each threshold: how often chunks above it are graded 2, how often the
    memory rule would fire, and how good the dense top K is when it does."""
    chunks = [
        (dense[k][i], g) for k in sorted(set(qrels) & set(dense)) for i, g in qrels[k].items()
        if i in dense[k]
    ]  # fmt: skip
    labelled = [r for r in rankings if r["key"] in qrels]
    out = []
    for t in thresholds:
        strong = [g for s, g in chunks if s >= t]
        n_pos = sum(g >= MIN_GRADE for _, g in chunks)
        above_pos = sum(g >= MIN_GRADE for g in strong)
        tpr = above_pos / n_pos if n_pos else 0.0
        fpr = (len(strong) - above_pos) / (len(chunks) - n_pos) if len(chunks) > n_pos else 0.0
        fired = [
            r for r in labelled
            if len(r["rankings"]["dense_only"]) >= K and r["rankings"]["dense_only"][K - 1][1] >= t
        ]  # fmt: skip
        top_k_good = [
            mean(qrels[r["key"]].get(i, 0) >= MIN_GRADE for i, _ in r["rankings"]["dense_only"][:K])
            for r in fired
        ]
        out.append(
            {
                "threshold": t,
                "strong": len(strong),
                "precision": mean(g >= MIN_GRADE for g in strong) if strong else None,
                "tpr": tpr,
                "fpr": fpr,
                "fires": len(fired) / len(labelled) if labelled else 0.0,
                "top_k_precision": mean(top_k_good) if top_k_good else None,
            }
        )
    return out


def choose_threshold(rows: list[dict]) -> float | None:
    """The threshold with the largest Youden's J (TPR - FPR); the lowest on a tie."""
    if not rows:
        return None
    best = max(r["tpr"] - r["fpr"] for r in rows)
    return next(r["threshold"] for r in rows if r["tpr"] - r["fpr"] == best)


def threshold_report(rankings: list[dict], qrels: dict, dense: dict, current: float) -> str:
    chunks = [(dense[k][i], g) for k in set(qrels) & set(dense) for i, g in qrels[k].items()
              if i in dense[k]]  # fmt: skip
    pos = [s for s, g in chunks if g >= MIN_GRADE]
    neg = [s for s, g in chunks if g < MIN_GRADE]
    rows = threshold_rows(rankings, qrels, dense)
    chosen = choose_threshold(rows)

    def q(values: list[float], p: float) -> str:
        return f"{_percentile(sorted(values), p):.3f}" if values else "-"

    lines = [
        f"## Memory-hit threshold ({settings.embedding_model})",
        "",
        f"Dense scores of {len(chunks)} pooled chunks: graded 2 ({len(pos)}) "
        f"median {q(pos, 0.5)} [IQR {q(pos, 0.25)}-{q(pos, 0.75)}], "
        f"the rest ({len(neg)}) median {q(neg, 0.5)} [IQR {q(neg, 0.25)}-{q(neg, 0.75)}]. "
        f"AUC {_num(auc(pos, neg))}.",
        "",
        "| Threshold | Chunks above | Of them graded 2 | Graded 2 above (TPR) | Rest above (FPR) "
        "| Rule fires | Dense top 5 graded 2 when it fires |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        if round(r["threshold"] * 100) % 5 and r["threshold"] not in (current, chosen):
            continue
        mark = " (current)" if r["threshold"] == current else ""
        mark += " (chosen)" if r["threshold"] == chosen else ""
        lines.append(
            f"| {r['threshold']:.2f}{mark} | {r['strong']} | {_num(r['precision'])} | "
            f"{r['tpr']:.0%} | {r['fpr']:.0%} | {r['fires']:.0%} | {_num(r['top_k_precision'])} |"
        )
    lines += [
        "",
        f"Chosen (largest TPR - FPR): **{chosen}**. Rule fires = share of sub-questions "
        f"whose {K}th best dense score clears the threshold, so the worker would skip the web.",
    ]
    return "\n".join(lines) + "\n"


async def _threshold_command(spec: str) -> None:
    rankings = read_jsonl(RANKINGS_PATH)
    judge = Judge.from_spec(spec)
    qrels = load_qrels(labels_path(judge))
    if not qrels:
        sys.exit(f"error: no labels at {labels_path(judge)}; run `label` first")
    store = MemoryStore(corpora.database_url(CORPUS))
    try:
        await score_pools(EmbeddingClient(), store, rankings)
    finally:
        await store.close()
    dense = {r["key"]: {int(i): s for i, s in r["scores"].items()} for r in read_jsonl(DENSE_PATH)}
    print(threshold_report(rankings, qrels, dense, settings.memory_hit_threshold))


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
    rep = sub.add_parser("report", help="recall@5, MRR and nDCG@5 per strategy")
    rep.add_argument("--judge", default=LABEL_JUDGE, help="whose labels to score with")
    rep.add_argument("--check", metavar="PROVIDER/MODEL", help="the second labeller, to compare")
    thr = sub.add_parser("threshold", help="choose memory_hit_threshold from the labels")
    thr.add_argument("--judge", default=LABEL_JUDGE, help="whose labels to use")
    args = ap.parse_args(argv)
    configure_logging()
    if args.command == "pool":
        asyncio.run(_pool_command())
    elif args.command == "label":
        asyncio.run(_label_command(args.judge, args.check))
    elif args.command == "report":
        _report_command(args.judge, args.check)
    elif args.command == "threshold":
        asyncio.run(_threshold_command(args.judge))


if __name__ == "__main__":
    main()
