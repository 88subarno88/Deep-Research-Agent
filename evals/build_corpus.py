"""
Build a frozen corpus: fetch every page the benchmark questions need, once.

    python -m evals.build_corpus --version v1 [--provider ollama] [--limit N]
                                 [--resume] [--replace] [--allow-dirty]

For each dataset question it runs the planner, saves the plan, and runs every
sub-question's worker in build mode (search, fetch, grade, corrective retry)
into an empty database, dra_corpus_<v>. Nothing is synthesized. Then it dumps
the database with pg_dump and writes the manifest: counts, chunk fingerprint,
dump sha256, and the commit, settings and dataset that produced it.

Benchmarks then run in frozen mode on that database (generate --corpus v1),
with the saved plans, so strategies differ only in how they retrieve.

Building takes hours. --resume continues an interrupted build at the same
commit; questions already in the plans file are skipped. If Tavily fails (no
key, quota used up), the build stops without saving the question it was on:
fix the key and --resume, rather than get a corpus that is silently thinner
for the questions built last.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from evals import corpus
from evals.corpus import CORPUS_DIR, CorpusError
from evals.dataset import DATASET_PATH, dataset_sha256, load_dataset
from evals.generate import (
    REPO_ROOT,
    DirtyTreeError,
    command_line,
    git_state,
    redacted_settings,
)
from src.agents.worker import SourceUnavailable
from src.config import settings
from src.logging_setup import configure_logging
from src.memory.store import MemoryStore
from src.models.providers import PROVIDERS
from src.models.roles import role_specs
from src.observability import CostTracker
from src.orchestrator import Orchestrator

log = logging.getLogger(__name__)

# Retrieval strategy the build's grader sees. It only decides whether to retry
# with a rewritten query; any strategy can then rank the stored pages.
BUILD_STRATEGY = "hybrid"


async def research_all(
    orch: Orchestrator,
    rows: list[dict],
    plans_path: Path,
    concurrency: int = 1,
) -> list[dict]:
    """Plan and fetch every question not yet in plans_path; append one line each."""
    done = {r["id"] for r in corpus.read_plan_rows(plans_path)}
    todo = [r for r in rows if r["id"] not in done]
    log.info("%d questions to research (%d done)", len(todo), len(done))
    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    written: list[dict] = []

    async def one(i: int, row: dict) -> None:
        async with sem:
            log.info("[%d/%d] %s", i + 1, len(todo), row["question"])
            cost = CostTracker()
            start = time.perf_counter()
            try:
                plan = await orch.plan(row["question"], cost)
            except Exception:  # noqa: BLE001 - not saved, so --resume tries it again
                log.exception("planning failed on %s", row["id"])
                return
            error = None
            workers = []
            try:
                workers = await orch.run_workers(plan, cost)
            except SourceUnavailable:
                raise  # stops the build; this question isn't saved
            except Exception as exc:  # noqa: BLE001 - recorded; the plan is still kept
                log.exception("research failed on %s", row["id"])
                error = f"{type(exc).__name__}: {exc}"
            line = {
                "id": row["id"],
                "question": row["question"],
                "subquestions": [sq.model_dump() for sq in plan.subquestions],
                "build": {
                    "error": error,
                    "seconds": round(time.perf_counter() - start, 1),
                    "cost": cost.summary(),
                    "workers": [
                        {
                            "sub_question": w.sub_question,
                            "queries": w.queries,
                            "retries": w.retries,
                            "chunks_found": len(w.chunks),
                            "notes": w.notes,
                        }
                        for w in workers
                    ],
                },
            }
            async with lock:
                with plans_path.open("a") as f:
                    f.write(json.dumps(line) + "\n")
                written.append(line)

    try:
        # TaskGroup, not gather: a stopped build cancels the questions in flight.
        async with asyncio.TaskGroup() as group:
            for i, row in enumerate(todo):
                group.create_task(one(i, row))
    except* SourceUnavailable as stopped:
        raise CorpusError(
            f"{stopped.exceptions[0]}. The build stopped; fix it and run again with --resume"
        ) from None
    return written


def build_summary(plan_rows: list[dict]) -> dict:
    costs = [r["build"]["cost"] for r in plan_rows]
    return {
        "questions": len(plan_rows),
        "errors": sum(bool(r["build"]["error"]) for r in plan_rows),
        "subquestions": sum(len(r["subquestions"]) for r in plan_rows),
        "llm_calls": sum(c.get("llm_calls", 0) for c in costs),
        "tool_calls": sum(c.get("tool_calls", 0) for c in costs),
        "seconds": round(sum(r["build"]["seconds"] for r in plan_rows), 1),
    }


def _write(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n")


async def build(
    version: str,
    provider: str,
    *,
    limit: int | None = None,
    resume: bool = False,
    replace: bool = False,
    allow_dirty: bool = False,
    dataset_path: Path = DATASET_PATH,
    corpus_dir: Path = CORPUS_DIR,
    base_url: str | None = None,
    make_orchestrator: Callable[[MemoryStore], Orchestrator] | None = None,
    git: dict | None = None,
) -> dict:
    """Build, dump and describe corpus `version`; return its manifest."""
    git = git if git is not None else git_state()
    if git["dirty"] and not allow_dirty:
        raise DirtyTreeError(
            "the git tree has uncommitted changes, so the manifest's commit wouldn't "
            "describe the code that built the corpus. Commit first, or pass --allow-dirty."
        )
    paths = corpus.files(version, corpus_dir)
    rows = load_dataset(dataset_path)[:limit]
    dataset = {
        "path": str(dataset_path.relative_to(REPO_ROOT))
        if dataset_path.is_relative_to(REPO_ROOT)
        else str(dataset_path),
        "sha256": dataset_sha256(dataset_path),
        "questions": len(rows),
        "limit": limit,
    }

    if resume:
        if not paths.manifest.exists():
            raise CorpusError(f"nothing to resume: {paths.manifest} doesn't exist")
        manifest = json.loads(paths.manifest.read_text())
        if manifest["git"]["commit"] != git["commit"]:
            raise CorpusError(f"corpus {version} was started at {manifest['git']['commit'][:7]}")
        if manifest["dataset"] != dataset:
            raise CorpusError(f"corpus {version} was started on a different dataset or limit")
    else:
        if paths.manifest.exists() or paths.plans.exists():
            raise CorpusError(
                f"corpus {version} already has files in {corpus_dir}; "
                "pick a new version, or --resume an unfinished build"
            )
        corpus_dir.mkdir(parents=True, exist_ok=True)
        await corpus.create_database(version, base_url, replace=replace)
        manifest = {
            "version": version,
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "finished_at": None,
            "command": command_line(),
            "git": {**git, "allow_dirty": allow_dirty},
            "dataset": dataset,
            "provider": provider,
            "models": role_specs(provider),  # the live agent: every role
            "embedding_model": settings.embedding_model,
            "build_strategy": BUILD_STRATEGY,
            "settings": redacted_settings(),
        }
        _write(paths.manifest, manifest)

    store = MemoryStore(corpus.database_url(version, base_url))
    make_orchestrator = make_orchestrator or (
        lambda s: Orchestrator(
            s, provider=provider, retrieval_strategy=BUILD_STRATEGY, mode="build"
        )
    )
    orch = make_orchestrator(store)
    try:
        await orch.setup()
        await research_all(orch, rows, paths.plans, settings.eval_concurrency)
        stats = await orch.store.corpus_stats()
    finally:
        await orch.store.close()
        await orch.aclose()

    plan_rows = corpus.read_plan_rows(paths.plans)
    missing = {r["id"] for r in rows} - {r["id"] for r in plan_rows}
    if missing:
        raise CorpusError(
            f"{len(missing)} questions couldn't be planned ({', '.join(sorted(missing)[:5])}"
            f"{', ...' if len(missing) > 5 else ''}); fix the cause and run again with --resume"
        )
    await corpus.dump(corpus.database_url(version, base_url), paths.dump)
    manifest |= {
        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "counts": {k: stats[k] for k in ("sources", "documents", "chunks")},
        "chunk_fingerprint": stats["chunk_fingerprint"],
        "dump": {
            "file": paths.dump.name,
            "sha256": corpus.file_sha256(paths.dump),
            "bytes": paths.dump.stat().st_size,
        },
        "plans": {"file": paths.plans.name, "sha256": corpus.file_sha256(paths.plans)},
        "build": build_summary(plan_rows),
    }
    _write(paths.manifest, manifest)
    return manifest


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--version", required=True, help="corpus version, e.g. v1")
    ap.add_argument("--provider", default=settings.primary_provider, choices=list(PROVIDERS))
    ap.add_argument("--limit", type=int, help="only the first N questions (for a trial build)")
    ap.add_argument("--resume", action="store_true", help="continue an unfinished build")
    ap.add_argument("--replace", action="store_true", help="drop an existing corpus database")
    ap.add_argument("--allow-dirty", action="store_true", help="build with uncommitted changes")
    args = ap.parse_args(argv)
    configure_logging()
    try:
        manifest = asyncio.run(
            build(
                args.version,
                args.provider,
                limit=args.limit,
                resume=args.resume,
                replace=args.replace,
                allow_dirty=args.allow_dirty,
            )
        )
    except (DirtyTreeError, CorpusError) as exc:
        sys.exit(f"error: {exc}")
    counts, b = manifest["counts"], manifest["build"]
    print(
        f"corpus {args.version}: {counts['chunks']} chunks from {counts['documents']} documents; "
        f"{b['questions']} questions, {b['errors']} errors, {b['seconds'] / 60:.0f} min"
    )


if __name__ == "__main__":
    main()
