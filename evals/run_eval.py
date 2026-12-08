"""
Run one strategy end to end: generate, then judge.

    python -m evals.run_eval --strategy hybrid [--corpus v1] [--limit 5] [--judge ollama/qwen2.5:7b]

A convenience over the two stages (evals/generate.py, then evals/judge.py);
it prints the run id and the result file. To re-judge a saved run with
another model, call evals.judge directly: that never runs the agent.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from evals.generate import RUNS_DIR, DirtyTreeError, generate
from evals.judge import RESULTS_DIR, Judge, judge_run
from src.config import settings
from src.logging_setup import configure_logging
from src.models.providers import PROVIDERS
from src.models.roles import judge_spec
from src.orchestrator import DEFAULT_STRATEGY, STRATEGIES


async def run_eval(
    strategy: str,
    provider: str,
    judge: Judge,
    *,
    limit: int | None = None,
    allow_dirty: bool = False,
    corpus: str | None = None,
    runs_dir: Path = RUNS_DIR,
    results_dir: Path = RESULTS_DIR,
) -> tuple[str, Path]:
    run_dir = await generate(
        strategy,
        provider,
        limit=limit,
        allow_dirty=allow_dirty,
        corpus=corpus,
        runs_dir=runs_dir,
    )
    result = await judge_run(run_dir.name, judge, runs_dir=runs_dir, results_dir=results_dir)
    return run_dir.name, result


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--strategy", default=DEFAULT_STRATEGY, choices=STRATEGIES)
    ap.add_argument("--provider", default=settings.primary_provider, choices=list(PROVIDERS))
    ap.add_argument("--judge", default=judge_spec(), help="provider/model")
    ap.add_argument("--limit", type=int, help="only the first N questions")
    ap.add_argument("--allow-dirty", action="store_true", help="run with uncommitted changes")
    ap.add_argument("--corpus", metavar="VERSION", help="run on a frozen corpus, e.g. v1")
    ap.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = ap.parse_args(argv)
    configure_logging()
    try:
        judge = Judge.from_spec(args.judge)
        run_id, result = asyncio.run(
            run_eval(
                args.strategy,
                args.provider,
                judge,
                limit=args.limit,
                allow_dirty=args.allow_dirty,
                corpus=args.corpus,
                runs_dir=args.runs_dir,
                results_dir=args.results_dir,
            )
        )
    except (DirtyTreeError, ValueError) as exc:
        sys.exit(f"error: {exc}")
    print(run_id)
    print(result)


if __name__ == "__main__":
    main()
