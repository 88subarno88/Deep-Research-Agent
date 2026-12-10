"""
Does passing earlier findings to dependent sub-questions help? (DEPENDENCY_PASSING)
    python -m evals.dependency_eval label RUN...    # grade chunks only the rewrites found
    python -m evals.dependency_eval report RUN... --results RESULT...

Two checks beside the answer table from evals.compare:

Retrieval. Passing findings only changes what a dependent sub-question
retrieves, so that is measured directly, without the writer's run-to-run
noise: for every sub-question whose query was rewritten in the given +deps
runs, recall@5 and nDCG@5 of the rewritten query's top 5 against the top 5
of the sub-question as asked (S11's hybrid ranking on the same corpus), both
scored with S11's relevance labels. The rewrites find chunks S11 never
pooled; `label` grades those first, with S11's judge and prompt, so every
scored chunk has a label.

Placebo. A question whose plan has no dependent sub-question runs exactly the
same with the flag on or off (same chunks), so its change in correctness is
run-to-run noise. The report sets the change on questions with dependent
sub-questions beside it.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from statistics import mean

from evals import corpus as corpora
from evals.compare import bootstrap_ci, paired_bootstrap_p
from evals.generate import RUNS_DIR, git_state, read_outputs
from evals.judge import Judge, run_bounded
from evals.labelling import read_jsonl
from evals.retrieval_eval import (
    CORPUS,
    LABEL_JUDGE,
    RANKINGS_PATH,
    RETRIEVAL_DIR,
    K,
    fetch_chunks,
    grade_pool,
    labels_path,
    load_qrels,
    scores,
)
from src.config import settings
from src.logging_setup import configure_logging
from src.memory.store import MemoryStore
from src.models.llm import StructuredOutputError
from src.models.providers import ClaudeCodeLimitReached
from src.observability import CostTracker

PLANS_PATH = Path(__file__).resolve().parent.parent / "corpus" / f"plans_{CORPUS}.jsonl"


def extra_labels_path(judge: Judge) -> Path:
    return RETRIEVAL_DIR / f"qrels_{CORPUS}__{judge.slug}__deps.jsonl"


def rewritten(runs: dict[str, list[dict]], rankings: dict[tuple[str, str], dict]) -> list[dict]:
    """Each rewritten sub-question in the runs: its S11 key, and the top 5 of
    the sub-question as asked (base) and of the rewritten query (new)."""
    items = []
    for run_id, rows in runs.items():
        for row in rows:
            for worker in row.get("workers") or []:
                ranked = rankings.get((row["id"], worker["sub_question"]))
                if not worker.get("prior_query") or ranked is None:
                    continue
                items.append(
                    {
                        "run": run_id,
                        "key": ranked["key"],
                        "qid": row["id"],
                        "base": [i for i, _ in ranked["rankings"]["hybrid"][:K]],
                        "new": worker["chunk_ids"][:K],
                    }
                )
    return items


def unlabelled(items: list[dict], grades: dict[str, dict[int, int]]) -> dict[str, list[int]]:
    """Per S11 key, the chunks a rewrite retrieved that have no label yet."""
    missing: dict[str, set[int]] = {}
    for item in items:
        have = grades.get(item["key"], {})
        new = {i for i in item["new"] if i not in have}
        if new:
            missing.setdefault(item["key"], set()).update(new)
    return {k: sorted(v) for k, v in sorted(missing.items())}


def merged(*qrels: dict[str, dict[int, int]]) -> dict[str, dict[int, int]]:
    out: dict[str, dict[int, int]] = {}
    for q in qrels:
        for key, grades in q.items():
            out.setdefault(key, {}).update(grades)
    return out


def retrieval_rows(items: list[dict], grades: dict[str, dict[int, int]]) -> dict[str, dict]:
    """Per run: rewritten sub-questions, how many changed their top 5, and
    per question the mean change in recall@5 and nDCG@5."""
    out: dict[str, dict] = {}
    for item in items:
        run = out.setdefault(item["run"], {"n": 0, "changed": 0, "unscored": 0, "per_q": {}})
        run["n"] += 1
        run["changed"] += item["base"] != item["new"]
        g = grades.get(item["key"])
        before = scores(item["base"], g) if g else None
        after = scores(item["new"], g) if g else None
        if before is None or after is None:
            run["unscored"] += 1  # nothing relevant in the pool: recall is undefined
            continue
        per_q = run["per_q"].setdefault(item["qid"], {"recall": [], "ndcg": [], "base": []})
        per_q["recall"].append(after["recall"] - before["recall"])
        per_q["ndcg"].append(after["ndcg"] - before["ndcg"])
        per_q["base"].append(before["recall"])
    return out


def _delta(values: list[float]) -> str:
    ci = bootstrap_ci(values)
    p = paired_bootstrap_p(values)
    interval = f" [{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else ""
    return f"{mean(values):+.3f}{interval}, p {p:.3f}"


def retrieval_table(rows: dict[str, dict]) -> str:
    lines = [
        "| Run | Rewritten sub-questions | Top 5 changed | Recall@5 as asked | "
        "Δ recall@5 [95% CI] | Δ nDCG@5 [95% CI] |",
        "|---|---|---|---|---|---|",
    ]
    for run_id, r in rows.items():
        qs = r["per_q"].values()
        base = mean(mean(q["base"]) for q in qs)
        recall = [mean(q["recall"]) for q in qs]
        ndcg = [mean(q["ndcg"]) for q in qs]
        lines.append(
            f"| `{run_id}` | {r['n']} | {r['changed'] / r['n']:.0%} | {base:.3f} | "
            f"{_delta(recall)} | {_delta(ndcg)} |"
        )
    return "\n".join(lines)


def has_dependents(plans_path: Path = PLANS_PATH) -> dict[str, bool]:
    plans = read_jsonl(plans_path)
    return {p["id"]: any(sq.get("depends_on") for sq in p["subquestions"]) for p in plans}


def correctness_by_arm(result_paths: list[Path]) -> dict[bool, dict[str, float]]:
    """Flag on/off -> question id -> correctness, the mean over that arm's runs."""
    per: dict[bool, dict[str, list[float]]] = {False: {}, True: {}}
    for path in result_paths:
        data = json.loads(path.read_text())
        on = bool((data["run"].get("settings") or {}).get("dependency_passing"))
        for q in data["questions"]:
            v = (q.get("metrics") or {}).get("correctness")
            if v is not None and not q.get("error"):
                per[on].setdefault(q["id"], []).append(v)
    return {arm: {q: mean(vs) for q, vs in qs.items()} for arm, qs in per.items()}


def placebo_table(by_arm: dict[bool, dict[str, float]], dependents: dict[str, bool]) -> str:
    lines = [
        "| Questions | n | Δ correctness, on − off [95% CI] |",
        "|---|---|---|",
    ]
    shared = sorted(set(by_arm[False]) & set(by_arm[True]))
    for name, wanted in (
        ("with a dependent sub-question (the flag can change them)", True),
        ("without one (the flag changes nothing: run-to-run noise)", False),
    ):
        diffs = [by_arm[True][q] - by_arm[False][q] for q in shared if dependents.get(q) == wanted]
        if diffs:
            lines.append(f"| {name} | {len(diffs)} | {_delta(diffs)} |")
    return "\n".join(lines)


async def label(judge: Judge, missing: dict[str, list[int]], out: Path) -> tuple[int, int]:
    """Grade each key's unlabelled chunks in one call, as S11 graded its pools."""
    rankings = {r["key"]: r for r in read_jsonl(RANKINGS_PATH)}
    done = {r["key"] for r in read_jsonl(out)}
    todo = [k for k in missing if k not in done]
    store = MemoryStore(corpora.database_url(CORPUS))
    commit = git_state()["commit"]
    failures = 0

    async def one(key: str) -> None:
        nonlocal failures
        chunks = await fetch_chunks(store, missing[key])
        own = Judge(judge.provider, judge.model, judge.llm, CostTracker(max_tokens=None))
        try:
            grades = await grade_pool(own, rankings[key], chunks)
        except (StructuredOutputError, ValueError) as exc:
            failures += 1
            print(f"unusable grades for {key}: {exc}", file=sys.stderr, flush=True)
            return
        record = {
            "key": key,
            "qid": rankings[key]["qid"],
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
        await store.close()
    return len(todo) - failures, failures


def _load(run_ids: list[str]) -> tuple[list[dict], dict[str, dict[int, int]]]:
    runs = {run_id: read_outputs(RUNS_DIR / run_id) for run_id in run_ids}
    for run_id, rows in runs.items():
        if not rows:
            sys.exit(f"error: no outputs in {RUNS_DIR / run_id}")
    rankings = {(r["qid"], r["subquestion"]): r for r in read_jsonl(RANKINGS_PATH)}
    return rewritten(runs, rankings), load_qrels(labels_path(Judge.from_spec(LABEL_JUDGE)))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    lab = sub.add_parser("label", help="grade the chunks only the rewrites retrieved")
    lab.add_argument("runs", nargs="+", metavar="RUN_ID", help="+deps runs")
    rep = sub.add_parser("report", help="retrieval change and the placebo split")
    rep.add_argument("runs", nargs="+", metavar="RUN_ID", help="+deps runs")
    rep.add_argument("--results", nargs="+", type=Path, required=True, help="judged results")
    args = ap.parse_args(argv)
    configure_logging()

    items, s11 = _load(args.runs)
    judge = Judge.from_spec(LABEL_JUDGE)
    out = extra_labels_path(judge)
    if args.command == "label":
        missing = unlabelled(items, merged(s11, load_qrels(out)))
        print(f"{sum(map(len, missing.values()))} unlabelled chunks in {len(missing)} pools")
        try:
            graded, failures = asyncio.run(label(judge, missing, out))
        except ClaudeCodeLimitReached as exc:
            sys.exit(f"stopped: {exc}; run the same command again after the limit resets")
        print(f"{graded} pools graded -> {out}" + (f"; {failures} to retry" if failures else ""))
        return

    grades = merged(s11, load_qrels(out))
    left = unlabelled(items, grades)
    if left:
        sys.exit(f"error: {sum(map(len, left.values()))} retrieved chunks have no label; "
                 "run `label` first")  # fmt: skip
    print(retrieval_table(retrieval_rows(items, grades)))
    print()
    print(placebo_table(correctness_by_arm(args.results), has_dependents()))


if __name__ == "__main__":
    main()
