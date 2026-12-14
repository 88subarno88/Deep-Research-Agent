"""
Run the claim verifier on the answers of a saved run, offline.

    python -m evals.verify_replay --run RUN_ID [--runs-dir evals/runs]

writes evals/runs/RUN_ID+verify/: the same rows with each answer as the
verifier leaves it (src/agents/verifier.py), its `verification`, and a
"verify" stage in `timings`. Judge it like any run (python -m evals.judge).

Each row keeps the passages the writer saw, so the verifier gets exactly
what it would have got in the agent. The pair (run, replay) is then the same
answers with and without verification: the difference in faithfulness is the
verifier's alone, not a second sample of the writer's.

Only the NLI model runs, on the GPU if there is one.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from evals.generate import RUNS_DIR, git_state, read_outputs
from src.agents.synthesizer import Report
from src.agents.verifier import Nli, check, load_nli
from src.config import settings
from src.logging_setup import configure_logging
from src.memory.store import Retrieved

log = logging.getLogger(__name__)

SUFFIX = "+verify"


def report_of(row: dict) -> Report:
    """The writer's report, rebuilt from a run row."""
    sources = sorted(row.get("sources") or [], key=lambda s: s["n"])
    context = [
        Retrieved(p["chunk_id"], p["text"], s["url"], s.get("title"), p.get("score", 0.0))
        for s in sources
        for p in s["passages"]
    ]
    return Report(
        text=row.get("answer") or "", sources=[s["url"] for s in sources], context=context
    )


def replay_row(row: dict, nli: Nli) -> dict:
    """The row with its answer verified; a failed or passage-less row as it was."""
    report = report_of(row)
    if row.get("error") or not report.context:
        return row | {"verification": None}
    start = time.perf_counter()
    text, verification = check(report, nli)
    seconds = round(time.perf_counter() - start, 3)
    timings = dict(row.get("timings") or {})
    timings["verify"] = {"wall_s": seconds, "busy_s": seconds, "count": 1}
    return row | {
        "answer": text,
        "verification": verification.to_dict(),
        "timings": timings,
        "latency_sec": round(row.get("latency_sec", 0.0) + seconds, 2),
    }


def replay_manifest(manifest: dict, run_id: str) -> dict:
    """The original manifest, marked as this replay: verification on, and the
    code that verified (the answers' code stays in `replay_of`)."""
    run_settings = dict(manifest.get("settings") or {})
    run_settings.update(
        verify_claims=True,
        nli_model=settings.nli_model,
        verify_threshold=settings.verify_threshold,
        verify_window=settings.verify_window,
    )
    return manifest | {
        "run_id": run_id + SUFFIX,
        "replay_of": {"run_id": run_id, "git": manifest.get("git")},
        "command": "python -m " + " ".join(["evals.verify_replay", *sys.argv[1:]]),
        "git": git_state() | {"allow_dirty": True},
        "settings": run_settings,
    }


def replay(run_id: str, runs_dir: Path = RUNS_DIR, nli: Nli | None = None) -> Path:
    source = runs_dir / run_id
    rows = read_outputs(source)
    if not rows:
        raise SystemExit(f"{source} has no outputs")
    out = runs_dir / (run_id + SUFFIX)
    if out.exists():
        raise SystemExit(f"{out} exists; delete it to replay again")
    manifest = json.loads((source / "manifest.json").read_text())
    nli = nli or load_nli()
    replayed = []
    for i, row in enumerate(rows, 1):
        replayed.append(replay_row(row, nli))
        v = replayed[-1]["verification"]
        log.info("[%d/%d] %s %s", i, len(rows), row["id"], v["counts"] if v else "not verified")
    out.mkdir()
    (out / "manifest.json").write_text(json.dumps(replay_manifest(manifest, run_id), indent=2))
    (out / "outputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in replayed))
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    ap.add_argument("--run", required=True, metavar="RUN_ID", help="a directory in --runs-dir")
    ap.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    args = ap.parse_args(argv)
    configure_logging()
    print(replay(args.run, args.runs_dir))


if __name__ == "__main__":
    main()
