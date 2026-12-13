"""
What the claim verifier changes: each writer's answers, judged with and without it.

    python -m evals.verify_eval [--results-dir evals/results/verify]
                                [--baseline-dir evals/results/routing] [--runs-dir evals/runs]

Each result in --results-dir is a judged replay (evals/verify_replay.py) of a
run whose own judged result is in --baseline-dir. A replay and its run hold
the same answers, so each question pairs with itself: the difference is the
verifier's, plus the judge's own noise (correctness, which the verifier
doesn't touch, shows how much that is). Repeated runs of a writer are pooled
per question, as in evals.compare.pool.

Prints:
  1. per writer and metric, the mean without and with verification and the
     paired difference with a 95% bootstrap CI and a Holm-corrected p-value;
  2. per writer, what the verifier did to the sentences it checked, and its
     seconds per answer (p50, p95), from every replay in --runs-dir, judged
     or not.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, quantiles

from evals.compare import (
    Result,
    bootstrap_ci,
    holm,
    load_result,
    paired_bootstrap_p,
    pool,
    wilcoxon_p,
)
from evals.generate import RUNS_DIR, read_outputs
from evals.judge import RESULTS_DIR
from evals.routing import ROUTING_DIR, writer_of
from evals.verify_replay import SUFFIX

VERIFY_DIR = RESULTS_DIR / "verify"
# The verifier changes citations; correctness is there as the judge's noise.
EFFECT_METRICS = ("faithfulness", "unsupported_any", "citation_precision", "correctness")


@dataclass
class Effect:
    writer: str
    metric: str
    n: int
    before: float
    after: float
    diff: float
    ci: tuple[float, float] | None
    p_bootstrap: float
    p_wilcoxon: float
    p_holm: float = 1.0


def pairs(verify_dir: Path, baseline_dir: Path) -> dict[str, tuple[list[Path], list[Path]]]:
    """Per writer: the baseline results and their replays' results."""
    out: dict[str, tuple[list[Path], list[Path]]] = {}
    for path in sorted(verify_dir.glob("*__*.json")):
        data = json.loads(path.read_text())
        run_id, judge = path.stem.split("__", 1)
        original = (data["run"].get("replay_of") or {}).get("run_id")
        if not original or run_id != original + SUFFIX:
            raise ValueError(f"{path.name} is not a verifier replay")
        base = baseline_dir / f"{original}__{judge}.json"
        if not base.exists():
            raise ValueError(f"{path.name}: no judged result of {original} by {judge}")
        before, after = out.setdefault(writer_of(data).split("/", 1)[1], ([], []))
        before.append(base)
        after.append(path)
    return out


def _pooled(paths: list[Path], label: str) -> Result:
    # The runs' replays share the verifying code, not the runs' code: pool
    # them as repeats of one setup by that code, whatever made the answers.
    (result,) = pool([dataclasses.replace(load_result(p), label=label) for p in paths])
    return result


def effects(verify_dir: Path, baseline_dir: Path) -> list[Effect]:
    out = []
    for writer, (before_paths, after_paths) in pairs(verify_dir, baseline_dir).items():
        before, after = _pooled(before_paths, writer), _pooled(after_paths, writer)
        if before.judge != after.judge:
            raise ValueError(f"{writer}: the runs and their replays had different judges")
        for metric in EFFECT_METRICS:
            a, b = before.values[metric], after.values[metric]
            common = sorted(set(a) & set(b))
            diffs = [b[q] - a[q] for q in common]
            if not diffs:
                continue
            out.append(
                Effect(
                    writer,
                    metric,
                    len(common),
                    mean(a[q] for q in common),
                    mean(b[q] for q in common),
                    mean(diffs),
                    bootstrap_ci(diffs),
                    paired_bootstrap_p(diffs),
                    wilcoxon_p(diffs),
                )
            )
    for e, p in zip(out, holm([e.p_bootstrap for e in out]), strict=True):
        e.p_holm = p
    return out


@dataclass
class Activity:
    writer: str
    runs: int
    answers: int
    counts: dict[str, int]
    seconds: list[float]  # per answer

    @property
    def checked(self) -> int:
        return sum(self.counts.values())

    def share(self, status: str) -> float:
        return self.counts[status] / self.checked if self.checked else float("nan")

    def seconds_at(self, q: float) -> float:
        if len(self.seconds) < 2:
            return self.seconds[0] if self.seconds else float("nan")
        return quantiles(self.seconds, n=100, method="inclusive")[round(q * 100) - 1]


def activity(runs_dir: Path) -> list[Activity]:
    """What the verifier did, per writer, over every replay in runs_dir."""
    by_writer: dict[str, Activity] = {}
    for run in sorted(runs_dir.glob(f"*{SUFFIX}")):
        manifest = json.loads((run / "manifest.json").read_text())
        writer = writer_of({"run": manifest}).split("/", 1)[1]
        a = by_writer.setdefault(
            writer, Activity(writer, 0, 0, {"verified": 0, "cited": 0, "unverified": 0}, [])
        )
        a.runs += 1
        for row in read_outputs(run):
            if not row.get("verification"):
                continue
            a.answers += 1
            for status, n in row["verification"]["counts"].items():
                a.counts[status] += n
            a.seconds.append(row["timings"]["verify"]["wall_s"])
    return sorted(by_writer.values(), key=lambda a: a.writer)


# ---- tables ----


def _signed_ci(ci: tuple[float, float] | None) -> str:
    return f"[{ci[0]:+.2f}, {ci[1]:+.2f}]" if ci else "n/a"


def effects_table(rows: list[Effect]) -> str:
    out = [
        "| Writer | Metric | n | Without | With | Δ [95% CI] | p (Holm) |",
        "|---|---|---|---|---|---|---|",
    ]
    for e in rows:
        out.append(
            f"| {e.writer} | {e.metric} | {e.n} | {e.before:.2f} | {e.after:.2f} "
            f"| {e.diff:+.2f} {_signed_ci(e.ci)} | {e.p_holm:.3f} |"
        )
    return "\n".join(out)


def activity_table(rows: list[Activity]) -> str:
    out = [
        "| Writer | Runs | Answers | Sentences checked | Confirmed | Citation added "
        "| Not confirmed | Seconds per answer p50 / p95 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for a in rows:
        out.append(
            f"| {a.writer} | {a.runs} | {a.answers} | {a.checked} | {a.share('verified'):.0%} "
            f"| {a.share('cited'):.0%} | {a.share('unverified'):.0%} "
            f"| {a.seconds_at(0.5):.2f} / {a.seconds_at(0.95):.2f} |"
        )
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    ap.add_argument("--results-dir", type=Path, default=VERIFY_DIR)
    ap.add_argument("--baseline-dir", type=Path, default=ROUTING_DIR)
    ap.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    args = ap.parse_args(argv)
    rows = effects(args.results_dir, args.baseline_dir)
    if not rows:
        sys.exit(f"no judged replays in {args.results_dir}")
    print("Without and with verification, paired by question (Holm over every row):\n")
    print(effects_table(rows))
    print("\nWhat the verifier did to the sentences it checked:\n")
    print(activity_table(activity(args.runs_dir)))


if __name__ == "__main__":
    main()
