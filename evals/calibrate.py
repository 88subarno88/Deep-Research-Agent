"""
How far to trust a judge: its verdicts against reference labels.

    python -m evals.calibrate judge --judge claude-code/claude-sonnet-5-5
    python -m evals.calibrate report                       # hand labels
    python -m evals.calibrate report --reference claude-code/claude-opus-5-5

`judge` has a judge model re-judge the sample (evals/labelling.py) and saves
its verdicts, without passage text, to evals/labels/judges/<judge>.jsonl; it
resumes where it stopped. `report` compares every other judge with the
reference labels: the hand labels (evals/labels/human_v1.jsonl) by default,
or one judge's verdicts with --reference. A model as the reference measures
agreement between models, not correctness, and is reported as such. The
benchmark v1 judge is always included, from the committed results, so its
agreement describes the published numbers.

Reported, with 95% bootstrap intervals over answers (sentences of one answer
aren't independent):

  sentence kappa   Cohen's kappa on not-a-claim / supported / unsupported
  support kappa    supported vs unsupported, on claims both call claims and
                   that cite a passage: the judgment that needs reading.
                   (An uncited claim is unsupported by rule, for both.)
  correctness rho  Spearman's rho between the 1-5 ratings
  faithfulness     the sample's mean faithfulness by the judge and by hand
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean

from evals.compare import _average_ranks, _percentile
from evals.generate import RUNS_DIR, git_state, read_outputs
from evals.judge import Judge, judge_question, run_bounded
from evals.labelling import (
    BENCHMARK_JUDGE,
    LABELS_DIR,
    LABELS_PATH,
    RESULTS_DIR,
    SAMPLE_PATH,
    SENTENCE_LABELS,
    key,
    read_jsonl,
)
from src.config import settings
from src.logging_setup import configure_logging
from src.models.providers import ClaudeCodeLimitReached
from src.observability import CostTracker

JUDGES_DIR = LABELS_DIR / "judges"
BENCHMARK_LABEL = "claude-code/claude-haiku-5-5 (benchmark v1 verdicts)"
RESAMPLES = 1000
SEED = 0


# ---- verdicts ----


def sentence_label(verdict: dict) -> str | None:
    """A judge's sentence verdict in the hand labels' terms; None if unjudged."""
    if verdict.get("status") != "judged":
        return None
    if not verdict["claim"]:
        return "not_claim"
    return "supported" if verdict["supported"] else "unsupported"


def verdict_record(entry: dict, judged: dict, cost: dict | None) -> dict:
    """What calibration needs from one judged answer: labels, no passages."""
    m = judged["metrics"]
    return {
        "run_id": entry["run_id"],
        "id": entry["id"],
        "correctness": m.get("correctness_rating"),
        "sentences": [
            {"sentence": s["sentence"], "cites": s["cites"], "label": sentence_label(s)}
            for s in m.get("sentences") or []
        ],
        "cost": cost,
    }


def judge_path(judge: Judge, judges_dir: Path | None = None) -> Path:
    return (judges_dir or JUDGES_DIR) / f"{judge.slug}.jsonl"


async def judge_sample(
    judge: Judge,
    sample: list[dict],
    *,
    runs_dir: Path | None = None,
    judges_dir: Path | None = None,
) -> Path:
    """Judge every sampled answer not judged yet, appending as each finishes."""
    runs_dir = runs_dir or RUNS_DIR
    out = judge_path(judge, judges_dir)
    done = {key(r) for r in read_jsonl(out)}
    todo = [e for e in sample if key(e) not in done]
    out.parent.mkdir(parents=True, exist_ok=True)
    rows: dict[str, dict[str, dict]] = {}
    commit = git_state()["commit"]

    async def one(entry: dict) -> None:
        if entry["run_id"] not in rows:
            rows[entry["run_id"]] = {r["id"]: r for r in read_outputs(runs_dir / entry["run_id"])}
        row = rows[entry["run_id"]][entry["id"]]
        # Each answer gets its own tracker, so its cost is recorded with it.
        own = Judge(judge.provider, judge.model, judge.llm, CostTracker(max_tokens=None))
        judged = await judge_question(own, row)
        judge.failures += own.failures
        record = verdict_record(entry, judged, own.cost.summary())
        record |= {"judge": judge.spec, "commit": commit}
        with out.open("a") as f:  # one write per answer; no await in between
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    try:
        await run_bounded(todo, one, settings.eval_concurrency)
    finally:
        await judge.llm.aclose()
    return out


def benchmark_verdicts(sample: list[dict], results_dir: Path = RESULTS_DIR) -> list[dict]:
    """The benchmark v1 judge's verdicts on the sample, from the committed results.

    Each run's judging cost is shared equally among its answers.
    """
    wanted = {key(e): e for e in sample}
    out = []
    for path in sorted(results_dir.glob(f"*__{BENCHMARK_JUDGE}.json")):
        data = json.loads(path.read_text())
        per_answer = data["judge"]["cost"]["cost_usd"] / len(data["questions"])
        for q in data["questions"]:
            entry = wanted.get(f"{data['run_id']}/{q['id']}")
            if entry:
                out.append(verdict_record(entry, q, {"cost_usd": per_answer}))
    return out


# ---- agreement ----


def cohen_kappa(pairs: list[tuple[str, str]]) -> float | None:
    """Agreement beyond chance; None when chance agreement is total."""
    if not pairs:
        return None
    n = len(pairs)
    observed = sum(a == b for a, b in pairs) / n
    left, right = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    chance = sum(left[c] * right[c] for c in left) / n**2
    return None if chance == 1 else (observed - chance) / (1 - chance)


def spearman(pairs: list[tuple[float, float]]) -> float | None:
    if len(pairs) < 2:
        return None
    x = _average_ranks([a for a, _ in pairs])
    y = _average_ranks([b for _, b in pairs])
    mx, my = mean(x), mean(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y, strict=True))
    sx = sum((a - mx) ** 2 for a in x) ** 0.5
    sy = sum((b - my) ** 2 for b in y) ** 0.5
    return None if sx == 0 or sy == 0 else sxy / (sx * sy)


@dataclass
class Answer:
    """One answer labelled by hand and by the judge, sentences aligned."""

    key: str
    reference_rating: int | None
    judge_rating: int | None
    # (reference, judge, cites a passage); a label is None where it is missing
    sentences: list[tuple[str | None, str | None, bool]]


def align(reference: list[dict], judged: list[dict]) -> list[Answer]:
    """Pair each reference-labelled answer with the judge's verdict on it."""
    by_key = {key(j): j for j in judged}
    answers = []
    for h in reference:
        j = by_key.get(key(h))
        if j is None:
            continue
        if [s["sentence"] for s in h["sentences"]] != [s["sentence"] for s in j["sentences"]]:
            raise ValueError(f"{key(h)}: the judge saw other sentences than the reference")
        sentences = [
            (hs["label"], js["label"], bool(hs["cites"]))
            for hs, js in zip(h["sentences"], j["sentences"], strict=True)
        ]
        answers.append(Answer(key(h), h["correctness"], j["correctness"], sentences))
    return answers


def faithfulness(labels: list[str | None]) -> float | None:
    claims = [lab for lab in labels if lab in ("supported", "unsupported")]
    return sum(lab == "supported" for lab in claims) / len(claims) if claims else None


@dataclass
class Agreement:
    judge: str
    answers: int
    sentences: int
    unjudged: int
    sentence_kappa: float | None
    support_kappa: float | None
    support_n: int
    correctness_rho: float | None
    exact: float | None
    within_one: float | None
    rating_bias: float | None  # judge minus reference, mean
    faithfulness_judge: float | None
    faithfulness_reference: float | None
    cost_usd: float | None
    confusion: dict[tuple[str, str], int] = field(default_factory=dict)
    ci: dict[str, tuple[float, float]] = field(default_factory=dict)


def _pairs(answers: list[Answer]):
    """(sentences both labelled, cited claims both call claims, both ratings)."""
    judged = [
        (h, j, c) for a in answers for h, j, c in a.sentences if h is not None and j is not None
    ]
    support = [(h, j) for h, j, c in judged if c and h != "not_claim" and j != "not_claim"]
    rated = [
        (a.reference_rating, a.judge_rating)
        for a in answers
        if a.reference_rating is not None and a.judge_rating is not None
    ]
    return judged, support, rated


def _statistics(answers: list[Answer]) -> dict[str, float | None]:
    judged, support, rated = _pairs(answers)
    return {
        "sentence_kappa": cohen_kappa([(h, j) for h, j, _ in judged]),
        "support_kappa": cohen_kappa(support),
        "correctness_rho": spearman(rated),
    }


def bootstrap(answers: list[Answer], resamples: int = RESAMPLES, seed: int = SEED) -> dict:
    """95% intervals for the agreement statistics, resampling answers."""
    rng = random.Random(seed)
    draws: dict[str, list[float]] = {}
    for _ in range(resamples):
        resample = [rng.choice(answers) for _ in answers]
        for name, value in _statistics(resample).items():
            if value is not None:
                draws.setdefault(name, []).append(value)
    return {
        name: (_percentile(sorted(v), 0.025), _percentile(sorted(v), 0.975))
        for name, v in draws.items()
    }


def agreement(judge: str, answers: list[Answer], cost_usd: float | None) -> Agreement:
    stats = _statistics(answers)
    judged, support, rated = _pairs(answers)
    per_answer = [
        (faithfulness([j for _, j, _ in a.sentences]), faithfulness([h for h, _, _ in a.sentences]))
        for a in answers
    ]
    both = [(j, h) for j, h in per_answer if j is not None and h is not None]
    return Agreement(
        judge=judge,
        answers=len(answers),
        sentences=sum(len(a.sentences) for a in answers),
        unjudged=sum(j is None for a in answers for _, j, _ in a.sentences),
        sentence_kappa=stats["sentence_kappa"],
        support_kappa=stats["support_kappa"],
        support_n=len(support),
        correctness_rho=stats["correctness_rho"],
        exact=mean(h == j for h, j in rated) if rated else None,
        within_one=mean(abs(h - j) <= 1 for h, j in rated) if rated else None,
        rating_bias=mean(j - h for h, j in rated) if rated else None,
        faithfulness_judge=mean(j for j, _ in both) if both else None,
        faithfulness_reference=mean(h for _, h in both) if both else None,
        cost_usd=cost_usd,
        confusion=Counter((h, j) for h, j, _ in judged),
        ci=bootstrap(answers),
    )


# ---- the report ----


def _num(v: float | None, digits: int = 2) -> str:
    return "–" if v is None else f"{v:.{digits}f}"


def _with_ci(a: Agreement, name: str) -> str:
    value = getattr(a, name)
    if value is None:
        return "–"
    lo, hi = a.ci.get(name, (None, None))
    return f"{value:.2f} [{_num(lo)}, {_num(hi)}]" if lo is not None else f"{value:.2f}"


def report(agreements: list[Agreement]) -> str:
    head = (
        "| Judge | Answers | Sentence κ | Support κ (n) | Correctness ρ | Exact / ±1 "
        "| Rating bias | Faithfulness judge / reference | Cost (50 answers) |\n"
        "|---|---|---|---|---|---|---|---|---|\n"
    )
    rows = "".join(
        f"| {a.judge} | {a.answers} | {_with_ci(a, 'sentence_kappa')} "
        f"| {_with_ci(a, 'support_kappa')} ({a.support_n}) | {_with_ci(a, 'correctness_rho')} "
        f"| {_num(a.exact)} / {_num(a.within_one)} | {_num(a.rating_bias, 2)} "
        f"| {_num(a.faithfulness_judge)} / {_num(a.faithfulness_reference)} "
        f"| {'–' if a.cost_usd is None else f'${a.cost_usd:.2f}'} |\n"
        for a in agreements
    )
    out = head + rows
    for a in agreements:
        out += f"\n**{a.judge}**: sentences, reference label (rows) by judge verdict (columns)"
        out += f"; {a.unjudged} unjudged\n\n| | " + " | ".join(SENTENCE_LABELS) + " |\n"
        out += "|---|" + "---|" * len(SENTENCE_LABELS) + "\n"
        for h in SENTENCE_LABELS:
            cells = " | ".join(str(a.confusion.get((h, j), 0)) for j in SENTENCE_LABELS)
            out += f"| **{h}** | {cells} |\n"
    return out


def judged_sets(sample: list[dict], judges_dir: Path | None = None) -> dict[str, list[dict]]:
    """Every judge's verdicts on the sample: benchmark v1's, then each re-judging."""
    sets = {BENCHMARK_LABEL: benchmark_verdicts(sample)}
    for path in sorted((judges_dir or JUDGES_DIR).glob("*.jsonl")):
        records = read_jsonl(path)
        if records:
            sets[records[0]["judge"]] = records
    return sets


def calibrate(reference: list[dict], sets: dict[str, list[dict]]) -> list[Agreement]:
    out = []
    for name, records in sets.items():
        answers = align(reference, records)
        costs = [r["cost"]["cost_usd"] for r in records if r.get("cost")]
        out.append(agreement(name, answers, sum(costs) if costs else None))
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    j = sub.add_parser("judge", help="re-judge the labelled sample with one judge")
    j.add_argument("--judge", required=True, help="provider/model")
    r = sub.add_parser("report", help="agreement of every judge with the reference labels")
    r.add_argument(
        "--reference",
        metavar="PROVIDER/MODEL",
        help="use this judge's verdicts as the reference instead of the hand labels",
    )
    args = ap.parse_args(argv)
    configure_logging()
    sample = read_jsonl(SAMPLE_PATH)
    if not sample:
        sys.exit(f"error: no sample at {SAMPLE_PATH}; run python -m evals.labelling sample")

    if args.command == "judge":
        try:
            judge = Judge.from_spec(args.judge)
        except ValueError as exc:
            sys.exit(f"error: {exc}")
        try:
            out = asyncio.run(judge_sample(judge, sample))
        except ClaudeCodeLimitReached as exc:
            done = len(read_jsonl(judge_path(judge)))
            sys.exit(
                f"stopped: {exc}\n{done} of {len(sample)} answers are saved; run the same "
                "command again after the limit resets to judge the rest."
            )
        print(f"{len(read_jsonl(out))} of {len(sample)} answers judged -> {out}")
        print(f"failures this time: {judge.failures}")
    else:
        sets = judged_sets(sample)
        if args.reference:
            reference = sets.pop(args.reference, None)
            if not reference:
                sys.exit(
                    f"error: no verdicts from {args.reference}; run "
                    f"python -m evals.calibrate judge --judge {args.reference}"
                )
            print(
                f"Reference: {args.reference} on {len(reference)} of {len(sample)} answers. "
                "A model, not people: this is agreement between models.\n"
            )
        else:
            reference = read_jsonl(LABELS_PATH)
            if not reference:
                sys.exit(
                    f"error: no hand labels at {LABELS_PATH}; label with `make label`, "
                    "or pass --reference PROVIDER/MODEL"
                )
            print(f"Reference: hand labels on {len(reference)} of {len(sample)} answers\n")
        print(report(calibrate(reference, sets)))


if __name__ == "__main__":
    main()
