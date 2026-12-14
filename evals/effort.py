"""
Does deciding how much research a question needs save time without losing
quality? (RESEARCH_EFFORT, S22)

    python -m evals.generate --corpus v1                          # the full pipeline
    RESEARCH_EFFORT=single python -m evals.generate --corpus v1   # one search each
    python -m evals.judge --run ...                               # both
    python -m evals.effort route                                  # the classifier alone
    python -m evals.effort report --full F.json --single S.json --decisions D.json

Every question is answered both ways, so any way of choosing can be scored
without running the agent again: each question takes its scores from the run
the choice points to. `route` asks the classifier about every question and
saves its choices. `report` compares, over the same questions:

  full     the full pipeline every time (the baseline)
  single   one search every time
  auto     the classifier's choice; its own time is added to the latency
  chance   choosing at random as often as the classifier picks "single": each
           question's expected score. If auto doesn't beat it, the classifier
           isn't telling questions apart, only doing less research
  best     the more correct of the two, "single" on a tie. Picked with the
           scores in hand, so it is an upper bound, and noise inflates it

Frozen runs use saved plans, so the full pipeline's latency leaves out the
planner's call, which "single" also saves in real use.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from statistics import mean, median

from evals import corpus as corpora
from evals.compare import Result, compare, comparison_table, load_result, summary_table
from evals.dataset import DATASET_PATH, dataset_sha256, load_dataset
from evals.judge import RESULTS_DIR
from src.agents.effort import PROMPT, choose_effort
from src.config import settings
from src.logging_setup import configure_logging
from src.models.llm import LLMClient
from src.models.roles import role_spec
from src.observability import CostTracker

EFFORT_DIR = RESULTS_DIR / "effort"


async def route(llm: LLMClient, rows: list[dict]) -> dict:
    """The classifier's choice for every question, with its time and tokens."""
    await llm.preload()
    questions = {}
    for row in rows:  # one at a time, so the seconds are the call's own
        cost = CostTracker()
        start = time.perf_counter()
        choice = await choose_effort(row["question"], llm, cost)
        questions[row["id"]] = {
            "effort": choice.effort,
            "reason": choice.reason,
            "seconds": round(time.perf_counter() - start, 3),
            "tokens": cost.summary()["total_tokens"],
        }
    return {
        "model": llm.spec,
        "prompt_sha256": sha256(PROMPT.encode()).hexdigest(),
        "today": settings.today_iso(),
        "dataset_sha256": dataset_sha256(DATASET_PATH),
        "questions": questions,
    }


def choose(
    label: str, full: Result, single: Result, pick: Callable[[str, float, float], float]
) -> Result:
    """A Result mixing two others. pick(question, full's value, single's value)
    gives each question's value, on the questions both runs scored."""
    values = {
        key: {
            q: pick(q, v, single.values[key][q])
            for q, v in full.values[key].items()
            if q in single.values[key]
        }
        for key in full.values
    }
    return replace(
        full,
        label=label,
        run_ids=[*full.run_ids, *single.run_ids],
        values=values,
        run_means={key: [mean(v.values())] for key, v in values.items() if v},
    )


def policies(full: Result, single: Result, decisions: Mapping[str, dict]) -> list[Result]:
    """full, single, auto, chance and best, labelled so."""
    missing = set(full.values["correctness"]) - set(decisions)
    if missing:
        raise SystemExit(f"no decision for {', '.join(sorted(missing))}")
    is_single = {q: d["effort"] == "single" for q, d in decisions.items()}
    rate = mean(is_single[q] for q in full.values["correctness"])
    better_full = {
        q
        for q, v in full.values["correctness"].items()
        if v > single.values["correctness"].get(q, v)
    }
    auto = choose("auto", full, single, lambda q, f, s: s if is_single[q] else f)
    for q in auto.values["latency_sec"]:
        auto.values["latency_sec"][q] += decisions[q]["seconds"]
    return [
        replace(full, label="full"),
        replace(single, label="single"),
        auto,
        choose("chance", full, single, lambda q, f, s: rate * s + (1 - rate) * f),
        choose("best", full, single, lambda q, f, s: f if q in better_full else s),
    ]


def decision_table(decisions: Mapping[str, dict], types: Mapping[str, str]) -> str:
    """How often each question type was sent to one search."""
    total = Counter(types[q] for q in decisions)
    singles = Counter(types[q] for q, d in decisions.items() if d["effort"] == "single")
    lines = ["| Question type | Sent to one search |", "|---|---|"]
    lines += [f"| {t} | {singles[t]} of {n} |" for t, n in total.most_common()]
    lines.append(f"| all | {sum(singles.values())} of {len(decisions)} |")
    return "\n".join(lines)


def report(full_path: Path, single_path: Path, decisions_path: Path) -> str:
    full, single = load_result(full_path), load_result(single_path)
    for attr in ("judge", "corpus", "dataset_sha256"):
        if getattr(full, attr) != getattr(single, attr):
            raise SystemExit(f"the two runs differ in {attr}; they can't be mixed")
    saved = json.loads(decisions_path.read_text())
    if saved["dataset_sha256"] != full.dataset_sha256:
        raise SystemExit("the decisions were made on another version of the dataset")
    decisions = saved["questions"]
    arms = policies(full, single, decisions)
    by_label = {a.label: a for a in arms}
    types = {row["id"]: row["type"] for row in load_dataset()}
    seconds = median(d["seconds"] for d in decisions.values())
    return "\n\n".join(
        [
            summary_table(arms),
            f"Classifier: {saved['model']}, median {seconds:.2f} s a question.",
            decision_table(decisions, types),
            "Against the full pipeline:",
            comparison_table(
                compare([by_label[k] for k in ("full", "single", "auto")], baseline="full")
            ),
            "The classifier against choosing at random as often:",
            comparison_table(compare([by_label["chance"], by_label["auto"]])),
        ]
    )


async def _route_main(model: str, corpus: str, out: Path | None) -> Path:
    if not settings.today:  # the date the benchmark's agents are told
        settings.today = corpora.load_manifest(corpus)["created_at"][:10]
    llm = LLMClient.from_spec(model)
    try:
        saved = await route(llm, load_dataset())
    finally:
        await llm.aclose()
    out = out or EFFORT_DIR / f"decisions-{model.replace('/', '-').replace(':', '-')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(saved, indent=2) + "\n")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("route", help="ask the classifier about every question")
    r.add_argument("--model", help="provider/model (default: the planner's)")
    r.add_argument("--corpus", default="v1", help="whose build date the classifier is told")
    r.add_argument("--out", type=Path)
    p = sub.add_parser("report", help="compare the ways of choosing")
    p.add_argument("--full", type=Path, required=True, help="judged result, full pipeline")
    p.add_argument("--single", type=Path, required=True, help="judged result, one search")
    p.add_argument("--decisions", type=Path, required=True, help="what `route` saved")
    args = ap.parse_args(argv)
    configure_logging()
    if args.command == "route":
        print(asyncio.run(_route_main(args.model or role_spec("planner"), args.corpus, args.out)))
    else:
        print(report(args.full, args.single, args.decisions))


if __name__ == "__main__":
    main()
