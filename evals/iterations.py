"""
What each iteration of the research loop adds (MAX_ITERATIONS, S21).

    MAX_ITERATIONS=3 python -m evals.generate ...           # one run, every draft kept
    python -m evals.iterations split --run RUN_ID           # RUN_ID@1, RUN_ID@2, RUN_ID@3
    python -m evals.judge --run RUN_ID@1                    # and @2, @3
    python -m evals.iterations report --run RUN_ID --judge claude-code-claude-haiku-5-5

A run with the loop keeps every report it wrote. `split` turns it into one
run per iteration: in RUN_ID@k each question's answer is the report it had
after k iterations, or its last one if the loop stopped sooner (no gaps
left). Latency and cost are the run's at that point. So the levels share the
same questions, plan and first round of research, and each pair of levels is
a paired comparison. A later report is still a new draft, so the difference
includes the writer's own variation. `report` prints the curve and the paired
tests against iteration 1; the curve needs the split runs, which aren't in git.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import mean, median

from evals.compare import (
    compare,
    comparison_table,
    load_result,
    summary_table,
)
from evals.generate import RUNS_DIR, read_outputs
from evals.judge import RESULTS_DIR

SEP = "@"


def level_row(row: dict, level: int) -> dict:
    """The row as it stood after `level` iterations. `iterations` stays the
    number of reports the question got in all."""
    drafts = row.get("drafts") or []
    out = row | {"drafts": [], "level": level}
    if row.get("error") or level > len(drafts):
        # The loop had stopped by then: its last report is the answer.
        return out | {"subquestions": len(row.get("plan") or [])}
    draft = drafts[level - 1]
    return out | {
        "answer": draft["answer"],
        "sources": draft["sources"],
        "verification": draft["verification"],
        "subquestions": draft["subquestions"],
        "latency_sec": draft["seconds"],
        "cost": draft["cost"],
    }


def split(run_id: str, runs_dir: Path = RUNS_DIR) -> list[Path]:
    """Write RUN_ID@1 ... RUN_ID@MAX_ITERATIONS; returns their directories."""
    source = runs_dir / run_id
    rows = read_outputs(source)
    if not rows:
        raise SystemExit(f"{source} has no outputs")
    manifest = json.loads((source / "manifest.json").read_text())
    levels = int((manifest.get("settings") or {}).get("max_iterations") or 1)
    if levels < 2:
        raise SystemExit(f"{run_id} ran without the loop (MAX_ITERATIONS=1)")
    outs = []
    for level in range(1, levels + 1):
        out = runs_dir / f"{run_id}{SEP}{level}"
        if out.exists():
            raise SystemExit(f"{out} exists; delete it to split again")
        level_manifest = manifest | {
            "run_id": out.name,
            "split_of": {"run_id": run_id, "level": level},
            "command": "python -m " + " ".join(["evals.iterations", *sys.argv[1:]]),
            # The level is the arm: compare labels it +iter<level>.
            "settings": (manifest.get("settings") or {}) | {"max_iterations": level},
        }
        out.mkdir()
        (out / "manifest.json").write_text(json.dumps(level_manifest, indent=2))
        lines = (json.dumps(level_row(row, level)) + "\n" for row in rows)
        (out / "outputs.jsonl").write_text("".join(lines))
        outs.append(out)
    return outs


def curve_table(run_id: str, levels: int, runs_dir: Path = RUNS_DIR) -> str:
    """Per level: how many questions were still iterating, and what it cost.
    Empty if the split runs aren't there (a clone has only the judged results)."""
    header = [
        "| Iteration | Still iterating | Sub-questions (mean) "
        "| Latency (median s) | Tokens (mean) |",
        "|---|---|---|---|---|",
    ]
    lines = []
    for level in range(1, levels + 1):
        rows = [r for r in read_outputs(runs_dir / f"{run_id}{SEP}{level}") if not r.get("error")]
        if not rows:
            continue
        going = sum((r.get("iterations") or 1) >= level for r in rows)
        lines.append(
            f"| {level} | {going} of {len(rows)} "
            f"| {mean(r['subquestions'] for r in rows):.1f} "
            f"| {median(r['latency_sec'] for r in rows):.0f} "
            f"| {mean((r.get('cost') or {}).get('total_tokens', 0) for r in rows):,.0f} |"
        )
    return "\n".join(header + lines) if lines else ""


def report(
    run_id: str, judge: str, runs_dir: Path = RUNS_DIR, results_dir: Path = RESULTS_DIR
) -> str:
    paths = sorted(
        results_dir.glob(f"{run_id}{SEP}*__{judge}.json"),
        key=lambda p: int(p.name.split("__")[0].rsplit(SEP, 1)[1]),
    )
    if len(paths) < 2:
        raise SystemExit(f"judge at least two levels of {run_id} with {judge} first")
    results = [load_result(p) for p in paths]
    tables = [
        summary_table(results),
        curve_table(run_id, len(results), runs_dir),
        comparison_table(compare(results, baseline=results[0].label)),
    ]
    return "\n\n".join(t for t in tables if t)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    sub = ap.add_subparsers(dest="command", required=True)
    s = sub.add_parser("split", help="one run per iteration, from a run with the loop")
    s.add_argument("--run", required=True, metavar="RUN_ID")
    r = sub.add_parser("report", help="the curve and paired tests against iteration 1")
    r.add_argument("--run", required=True, metavar="RUN_ID")
    r.add_argument("--judge", required=True, help="the judge's slug in the result file names")
    for p in (s, r):
        p.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    r.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = ap.parse_args(argv)
    if args.command == "split":
        for out in split(args.run, args.runs_dir):
            print(out.name)
    else:
        print(report(args.run, args.judge, args.runs_dir, args.results_dir))


if __name__ == "__main__":
    main()
