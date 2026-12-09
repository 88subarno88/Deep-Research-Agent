"""
Where a run's time goes: per-stage times from the run outputs, side by side.

    python -m evals.timing RUN_ID [RUN_ID ...]

Each question's output has `timings` (src/observability.py): per stage, the
wall time during which at least one span of it was running, the summed span
time, and the span count. Workers run in parallel, so stages overlap and their
wall times add up to more than the question's latency.

The table shows, per run, the median and mean over questions of each stage's
wall time (a question without the stage counts 0), and the p50 and p90
latency per question.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import mean, median

from evals.compare import _percentile
from evals.generate import RUNS_DIR, read_outputs
from src.observability import STAGES

# Worker notes that mean a source returned nothing (src/agents/worker.py).
SOURCE_FAILURES = {
    "Tavily": ("Tavily failed", "no Tavily key"),
    "Wikipedia": ("Wikipedia search failed", "Wikipedia search timed out"),
    "arXiv": ("arXiv search failed", "arXiv search timed out"),
}


def source_failures(rows: list[dict]) -> dict[str, int]:
    """Searches per source that returned nothing (failed, timed out or no key).

    Runs aren't comparable when these differ: without Tavily a worker has no
    web pages, retries, and times nothing like a normal run (S12: Tavily's
    monthly credits ran out midway through a before/after pair).
    """
    counts = dict.fromkeys(SOURCE_FAILURES, 0)
    for row in rows:
        for worker in row.get("workers") or []:
            for note in worker.get("notes") or []:
                for source, prefixes in SOURCE_FAILURES.items():
                    counts[source] += note.startswith(prefixes)
    return counts


def summary(rows: list[dict]) -> dict:
    """Median and mean wall seconds per stage, and latency percentiles."""
    ok = [r for r in rows if not r.get("error") and r.get("timings") is not None]
    latencies = sorted(r["latency_sec"] for r in ok)
    stages = {}
    for stage in STAGES:
        walls = [r["timings"].get(stage, {}).get("wall_s", 0.0) for r in ok]
        if any(walls):
            stages[stage] = {"median": median(walls), "mean": mean(walls)}
    costs = [r.get("cost") or {} for r in ok]
    return {
        "questions": len(ok),
        "errors": len(rows) - len(ok),
        "failed_workers": sum(r.get("failed_workers", 0) for r in ok),
        "source_failures": source_failures(ok),
        "p50": _percentile(latencies, 0.5) if latencies else None,
        "p90": _percentile(latencies, 0.9) if latencies else None,
        "stages": stages,
        "cost_usd": mean(c.get("cost_usd", 0.0) for c in costs) if costs else None,
        "tokens": mean(c.get("total_tokens", 0) for c in costs) if costs else None,
    }


def timed_runs(runs_dir: Path = RUNS_DIR) -> list[str]:
    """Run ids whose outputs have per-stage timings, newest first."""
    if not runs_dir.exists():
        return []
    ids = [
        d.name
        for d in runs_dir.iterdir()
        if (d / "outputs.jsonl").exists() and any(r.get("timings") for r in read_outputs(d))
    ]
    return sorted(ids, reverse=True)  # ids start with a UTC timestamp


def table(runs: dict[str, dict]) -> str:
    names = list(runs)
    lines = [
        "| Stage (s per question) | " + " | ".join(f"{n} median / mean" for n in names) + " |",
        "|---|" + "---|" * len(names),
    ]
    stages = [s for s in STAGES if any(s in r["stages"] for r in runs.values())]
    for stage in stages:
        cells = []
        for r in runs.values():
            v = r["stages"].get(stage)
            cells.append(f"{v['median']:.1f} / {v['mean']:.1f}" if v else "-")
        lines.append(f"| {stage} | " + " | ".join(cells) + " |")
    for key in ("p50", "p90"):
        cells = [f"{r[key]:.1f}" if r[key] is not None else "-" for r in runs.values()]
        lines.append(f"| **latency {key}** | " + " | ".join(cells) + " |")
    lines.append("| questions (errors) | " + " | ".join(
        f"{r['questions']} ({r['errors']})" for r in runs.values()) + " |")  # fmt: skip
    lines.append("| failed sub-questions | " + " | ".join(
        str(r["failed_workers"]) for r in runs.values()) + " |")  # fmt: skip
    lines.append("| searches with no results: " + " / ".join(SOURCE_FAILURES) + " | "
                 + " | ".join(" / ".join(str(n) for n in r["source_failures"].values())
                              for r in runs.values()) + " |")  # fmt: skip
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+", metavar="RUN_ID")
    args = ap.parse_args(argv)
    runs = {}
    for run_id in args.runs:
        rows = read_outputs(RUNS_DIR / run_id)
        if not rows:
            raise SystemExit(f"error: no outputs in {RUNS_DIR / run_id}")
        if not any(r.get("timings") for r in rows):
            raise SystemExit(f"error: run {run_id} has no per-stage timings (made before S12)")
        runs[run_id] = summary(rows)
    print(table(runs))


if __name__ == "__main__":
    main()
