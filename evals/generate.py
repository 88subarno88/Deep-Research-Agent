"""
Stage 1 of the eval: run the agent over the dataset and save everything.

    python -m evals.generate --strategy hybrid [--limit 5] [--provider ollama]

writes evals/runs/<run_id>/:

  manifest.json   what produced the run: git commit and dirty flag, every
                  setting (secrets redacted), models, dataset hash, corpus size
  outputs.jsonl   one row per question: the answer, each numbered source with
                  the exact passages the synthesizer saw behind that number, the
                  plan, worker notes, cost, latency, and any error

Stage 2 (evals/judge.py) scores a saved run with any judge model and never runs
the agent again, so changing or calibrating the judge costs minutes, not hours.

A run needs a clean git tree, so the manifest's commit hash really describes
the code; --allow-dirty overrides that and is recorded. --resume continues an
interrupted run, skipping questions it already has.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import platform
import re
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from evals.dataset import DATASET_PATH, dataset_sha256, load_dataset
from src.config import settings
from src.logging_setup import configure_logging
from src.orchestrator import DEFAULT_STRATEGY, STRATEGIES, Orchestrator, RunResult

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = Path(__file__).parent / "runs"


class DirtyTreeError(RuntimeError):
    pass


# ---- reproducibility manifest ----


def git_state(root: Path = REPO_ROOT) -> dict:
    """Commit hash and whether the working tree has uncommitted changes."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()

    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def redacted_settings() -> dict:
    """Every setting, with API keys replaced by whether they're set."""
    out = {}
    for name, value in settings.model_dump().items():
        if "key" in name or "secret" in name:
            out[name] = "<set>" if value else ""
        elif name == "database_url":
            out[name] = re.sub(r"//[^@/]*@", "//***@", value)
        else:
            out[name] = value
    return out


def _file_sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def agent_model(provider: str) -> str:
    return settings.ollama_model if provider == "ollama" else settings.gemini_model


def build_manifest(
    run_id: str,
    strategy: str,
    provider: str,
    dataset_path: Path,
    n_questions: int,
    limit: int | None,
    git: dict,
    allow_dirty: bool,
    chunk_count: int | None,
) -> dict:
    return {
        "run_id": run_id,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
        "strategy": strategy,
        "provider": provider,
        "agent_model": agent_model(provider),
        "embedding_model": None if strategy == "closed_book" else settings.embedding_model,
        "git": {**git, "allow_dirty": allow_dirty},
        "dataset": {
            "path": str(dataset_path.relative_to(REPO_ROOT))
            if dataset_path.is_relative_to(REPO_ROOT)
            else str(dataset_path),
            "sha256": dataset_sha256(dataset_path),
            "questions": n_questions,
            "limit": limit,
        },
        # The corpus gets a version when S7 freezes it; until then memory grows
        # during a run, so both counts are recorded.
        "corpus": {"version": None, "chunks_at_start": chunk_count, "chunks_at_end": None},
        "settings": redacted_settings(),
        "environment": {
            "python": platform.python_version(),
            "uv_lock_sha256": _file_sha256(REPO_ROOT / "uv.lock"),
        },
    }


# ---- one output row ----


def output_row(row: dict, result: RunResult | None, latency: float, error: str | None) -> dict:
    """Everything a judge needs about one question, as JSON-ready data."""
    out = {
        "id": row["id"],
        "question": row["question"],
        "type": row.get("type"),
        "ground_truth": row.get("ground_truth"),
        "must_cite_sources": row.get("must_cite_sources", []),
        "latency_sec": round(latency, 2),
        "error": error,
    }
    if result is None:
        return out | {"answer": "", "sources": [], "plan": [], "workers": [], "cost": {}}

    report = result.report
    numbers = {url: i + 1 for i, url in enumerate(report.sources)}
    sources = [{"n": n, "url": url, "title": None, "passages": []} for url, n in numbers.items()]
    for chunk in report.context:
        source = sources[numbers[chunk.source_url or "unknown"] - 1]
        source["title"] = source["title"] or chunk.source_title
        source["passages"].append(
            {"chunk_id": chunk.chunk_id, "text": chunk.content, "score": round(chunk.score, 6)}
        )
    return out | {
        "error": error or result.error,
        "answer": report.text,
        "sources": sources,
        "dropped_chunks": report.dropped_chunks,
        "plan": [sq.model_dump() for sq in result.plan.subquestions],
        "workers": [
            {
                "sub_question": wr.sub_question,
                "chunk_ids": [c.chunk_id for c in wr.chunks],
                "used_memory_only": wr.used_memory_only,
                "retries": wr.retries,
                "notes": wr.notes,
            }
            for wr in result.worker_results
        ],
        "cost": result.cost,
    }


# ---- the run ----


def read_outputs(run_dir: Path) -> list[dict]:
    path = run_dir / "outputs.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


async def generate(
    strategy: str,
    provider: str,
    *,
    limit: int | None = None,
    allow_dirty: bool = False,
    resume: str | None = None,
    dataset_path: Path = DATASET_PATH,
    runs_dir: Path = RUNS_DIR,
    make_orchestrator: Callable[[str, str], Orchestrator] | None = None,
    git: dict | None = None,
) -> Path:
    """Run the agent on the dataset; return the run directory."""
    git = git if git is not None else git_state()
    if git["dirty"] and not allow_dirty:
        raise DirtyTreeError(
            "the git tree has uncommitted changes, so the commit hash wouldn't describe "
            "the code that ran. Commit first, or pass --allow-dirty (recorded in the manifest)."
        )

    rows = load_dataset(dataset_path)[:limit]
    make_orchestrator = make_orchestrator or (
        lambda s, p: Orchestrator(provider=p, retrieval_strategy=s)
    )
    orch = make_orchestrator(strategy, provider)
    await orch.setup()
    chunk_count = None if orch.closed_book else await orch.store.count_chunks()

    if resume:
        run_dir = runs_dir / resume
        manifest = json.loads((run_dir / "manifest.json").read_text())
        if (manifest["strategy"], manifest["provider"]) != (strategy, provider):
            raise ValueError(f"run {resume} used {manifest['strategy']}/{manifest['provider']}")
        if manifest["git"]["commit"] != git["commit"]:
            raise ValueError(f"run {resume} was made at commit {manifest['git']['commit'][:7]}")
    else:
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        run_id = f"{stamp}-{strategy}-{provider}-{git['commit'][:7]}"
        run_dir = runs_dir / run_id
        run_dir.mkdir(parents=True)
        manifest = build_manifest(
            run_id,
            strategy,
            provider,
            dataset_path,
            len(rows),
            limit,
            git,
            allow_dirty,
            chunk_count,
        )
        _write_manifest(run_dir, manifest)

    done = {r["id"] for r in read_outputs(run_dir)}
    todo = [r for r in rows if r["id"] not in done]
    log.info("run %s: %d questions to go (%d done)", run_dir.name, len(todo), len(done))

    sem = asyncio.Semaphore(settings.eval_concurrency)
    write_lock = asyncio.Lock()
    outputs = run_dir / "outputs.jsonl"

    async def one(i: int, row: dict) -> None:
        async with sem:
            log.info("[%d/%d] %s", i + 1, len(todo), row["question"])
            start = time.perf_counter()
            result, error = None, None
            try:
                result = await orch.run(row["question"])
            except Exception as exc:  # noqa: BLE001 - recorded, and counted by the judge
                log.exception("agent failed on %s", row["id"])
                error = f"{type(exc).__name__}: {exc}"
            line = json.dumps(output_row(row, result, time.perf_counter() - start, error))
            async with write_lock:
                with outputs.open("a") as f:
                    f.write(line + "\n")

    try:
        await asyncio.gather(*(one(i, row) for i, row in enumerate(todo)))
    finally:
        manifest["corpus"]["chunks_at_end"] = (
            None if orch.closed_book else await orch.store.count_chunks()
        )
        manifest["finished_at"] = datetime.now(UTC).isoformat(timespec="seconds")
        manifest["outputs"] = len(read_outputs(run_dir))
        _write_manifest(run_dir, manifest)
        await orch.store.close()
    return run_dir


def _write_manifest(run_dir: Path, manifest: dict) -> None:
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--strategy", default=DEFAULT_STRATEGY, choices=STRATEGIES)
    ap.add_argument("--provider", default=settings.primary_provider, choices=["ollama", "gemini"])
    ap.add_argument("--limit", type=int, help="only the first N questions")
    ap.add_argument("--allow-dirty", action="store_true", help="run with uncommitted changes")
    ap.add_argument("--resume", metavar="RUN_ID", help="continue an interrupted run")
    args = ap.parse_args(argv)
    configure_logging()
    try:
        run_dir = asyncio.run(
            generate(
                args.strategy,
                args.provider,
                limit=args.limit,
                allow_dirty=args.allow_dirty,
                resume=args.resume,
            )
        )
    except DirtyTreeError as exc:
        sys.exit(f"error: {exc}")
    print(run_dir.name)


if __name__ == "__main__":
    main()
