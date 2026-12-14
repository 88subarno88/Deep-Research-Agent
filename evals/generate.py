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
interrupted run, skipping questions it already has. An agent that crashes on a
question gets a row with the error, which the judge counts; losing the LLM or
database server stops the run instead, to be continued with --resume.

--corpus v1 runs on a frozen corpus (see evals/corpus.py): the agent reads
only that corpus's database, never the web, and uses the plans saved when the
corpus was built. The database is checked against the corpus manifest first.
Without --corpus the agent runs live, fetching into the default memory, and
the manifest says so; such runs aren't benchmarks.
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
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path

import httpx

from evals import corpus as corpora
from evals.corpus import CORPUS_DIR, CorpusError
from evals.dataset import DATASET_PATH, QUESTION_TYPES, dataset_sha256, load_dataset
from src.agents.synthesizer import Report
from src.config import settings
from src.logging_setup import configure_logging
from src.memory.store import MemoryStore
from src.models.providers import PROVIDERS, parse_spec
from src.models.roles import role_specs
from src.orchestrator import STRATEGIES, Orchestrator, RunResult

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = Path(__file__).parent / "runs"


class DirtyTreeError(RuntimeError):
    pass


class ServerUnavailable(RuntimeError):
    """The agent lost a server it needs (the LLM, the database); the run stops."""


# Losing a server says nothing about the agent, so it mustn't become an answer
# the judge scores as a failure. The run stops instead, without a row for the
# question, and --resume asks it again once the server is back.
SERVER_DOWN = (httpx.ConnectError, httpx.RemoteProtocolError, ConnectionError)


# ---- reproducibility manifest ----


def git_state(root: Path = REPO_ROOT) -> dict:
    """Commit hash and whether the working tree has uncommitted changes."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()

    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


# Settings that change the agent, and how a run made with one on is marked.
ARM_FLAGS = (
    ("dependency_passing", "deps"),
    ("verify_claims", "verify"),
    ("injection_defences", "guard"),
)


def arm_tags(values: Mapping) -> list[str]:
    """Tags for the settings in `values` that change the agent: ["deps", "iter3"]."""
    tags = [tag for name, tag in ARM_FLAGS if values.get(name)]
    if (values.get("max_iterations") or 1) > 1:
        tags.append(f"iter{values['max_iterations']}")
    if (values.get("research_effort") or "full") != "full":
        tags.append(values["research_effort"])
    return tags


def arm_name(strategy: str) -> str:
    """The strategy, marked for each setting that changes the agent: hybrid+deps."""
    return "".join([strategy, *(f"+{tag}" for tag in arm_tags(settings.model_dump()))])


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


def command_line(argv: list[str] | None = None) -> str:
    """The command that started this process, without this machine's paths.

    Manifests are committed to a public repo, and sys.argv[0] is the script's
    absolute path, home folder included. A script inside the repo is written
    as `python -m package.module`.
    """
    argv = list(sys.argv if argv is None else argv)
    if not argv:
        return ""
    script = Path(argv[0]).resolve()
    if script.suffix == ".py" and script.is_relative_to(REPO_ROOT):
        head = "python -m " + ".".join(script.relative_to(REPO_ROOT).with_suffix("").parts)
    else:
        head = Path(argv[0]).name
    return " ".join([head, *argv[1:]])


def _file_sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def run_models(strategy: str, provider: str, frozen: bool) -> dict[str, str]:
    """The model of each role the run uses (src/models/roles.py).

    Closed-book answers and runs on a frozen corpus (saved plans, no grading)
    only call the synthesizer; with RESEARCH_EFFORT=auto a frozen run's
    planner model picks the effort.
    """
    specs = role_specs(provider)
    if strategy == "closed_book":
        return {"synth": specs["synth"]}
    if frozen:
        roles = ("planner", "synth") if settings.research_effort == "auto" else ("synth",)
        return {role: specs[role] for role in roles}
    return specs


def build_manifest(
    run_id: str,
    strategy: str,
    provider: str,
    dataset_path: Path,
    n_questions: int,
    limit: int | None,
    question_type: str | None,
    git: dict,
    allow_dirty: bool,
    corpus: dict,
    models: dict[str, str],
) -> dict:
    return {
        "run_id": run_id,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "command": command_line(),
        "strategy": strategy,
        "provider": provider,
        "models": models,
        "embedding_model": None if strategy == "closed_book" else settings.embedding_model,
        "git": {**git, "allow_dirty": allow_dirty},
        "dataset": {
            "path": str(dataset_path.relative_to(REPO_ROOT))
            if dataset_path.is_relative_to(REPO_ROOT)
            else str(dataset_path),
            "sha256": dataset_sha256(dataset_path),
            "questions": n_questions,
            "limit": limit,
            "type": question_type,
        },
        "corpus": corpus,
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
    return out | {
        "error": error or result.error,
        "answer": report.text,
        "sources": report_sources(report),
        "dropped_chunks": report.dropped_chunks,
        "verification": report.verification.to_dict() if report.verification else None,
        "guard": {
            "stripped_sentences": report.stripped_sentences,
            "removed_links": report.removed_links,
        },
        "plan": [sq.model_dump() for sq in result.plan.subquestions],
        # Sub-questions whose worker raised: the answer was written without
        # them, which `error` doesn't show (S12: 12 of 34 lost to GPU OOM).
        "failed_workers": sum(wr.failed for wr in result.worker_results),
        "workers": [
            {
                "sub_question": wr.sub_question,
                "chunk_ids": [c.chunk_id for c in wr.chunks],
                "used_memory_only": wr.used_memory_only,
                "retries": wr.retries,
                "notes": wr.notes,
                "failed": wr.failed,
                "prior_query": wr.prior_query,
            }
            for wr in result.worker_results
        ],
        "cost": result.cost,
        "trace_id": result.trace_id,
        "timings": result.timings,
        "effort": result.effort,
        # The research loop (MAX_ITERATIONS): how many reports were written,
        # and each one before the last, so one run shows every iteration.
        "iterations": result.iterations,
        "drafts": [
            {
                "iteration": d.iteration,
                "answer": d.report.text,
                "sources": report_sources(d.report),
                "verification": d.report.verification.to_dict() if d.report.verification else None,
                "subquestions": d.subquestions,
                "seconds": d.seconds,
                "cost": d.cost,
            }
            for d in result.drafts
        ],
    }


def report_sources(report: Report) -> list[dict]:
    """The numbered sources of a report, each with the passages the writer saw."""
    numbers = {url: i + 1 for i, url in enumerate(report.sources)}
    sources = [{"n": n, "url": url, "title": None, "passages": []} for url, n in numbers.items()]
    for chunk in report.context:
        source = sources[numbers[chunk.source_url or "unknown"] - 1]
        source["title"] = source["title"] or chunk.source_title
        source["passages"].append(
            {"chunk_id": chunk.chunk_id, "text": chunk.content, "score": round(chunk.score, 6)}
        )
    return sources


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
    question_type: str | None = None,
    allow_dirty: bool = False,
    resume: str | None = None,
    dataset_path: Path = DATASET_PATH,
    runs_dir: Path = RUNS_DIR,
    corpus: str | None = None,
    corpus_dir: Path = CORPUS_DIR,
    make_orchestrator: Callable[..., Orchestrator] | None = None,
    git: dict | None = None,
) -> Path:
    """Run the agent on the dataset; return the run directory.

    make_orchestrator(strategy, provider, store, plans) replaces the real
    orchestrator in tests; store and plans are None for a live run.
    """
    git = git if git is not None else git_state()
    if git["dirty"] and not allow_dirty:
        raise DirtyTreeError(
            "the git tree has uncommitted changes, so the commit hash wouldn't describe "
            "the code that ran. Commit first, or pass --allow-dirty (recorded in the manifest)."
        )

    rows = load_dataset(dataset_path)
    if question_type:
        rows = [row for row in rows if row.get("type") == question_type]
    rows = rows[:limit]
    store, plans, corpus_manifest = None, None, None
    if corpus:
        corpus_manifest = corpora.load_manifest(corpus, corpus_dir)
        if corpus_manifest["dataset"]["sha256"] != dataset_sha256(dataset_path):
            raise CorpusError(
                f"corpus {corpus} was built for another version of the dataset, so its "
                "saved plans don't match these questions"
            )
        plans = corpora.load_plans(corpus, corpus_dir)
        unplanned = [r["id"] for r in rows if r["question"] not in plans]
        if unplanned:
            raise CorpusError(f"corpus {corpus} has no saved plan for {', '.join(unplanned)}")
        if strategy != "closed_book":
            store = MemoryStore(corpora.database_url(corpus))
    make_orchestrator = make_orchestrator or _orchestrator
    orch = make_orchestrator(strategy, provider, store, plans)
    await orch.setup()
    corpus_info = await _corpus_info(orch, corpus, corpus_manifest)

    models = run_models(strategy, provider, frozen=corpus is not None)
    if resume:
        run_dir = runs_dir / resume
        manifest = json.loads((run_dir / "manifest.json").read_text())
        if (manifest["strategy"], manifest["provider"]) != (strategy, provider):
            raise ValueError(f"run {resume} used {manifest['strategy']}/{manifest['provider']}")
        if manifest["git"]["commit"] != git["commit"]:
            raise ValueError(f"run {resume} was made at commit {manifest['git']['commit'][:7]}")
        if manifest["corpus"].get("version") != corpus:
            raise ValueError(f"run {resume} used corpus {manifest['corpus'].get('version')}")
        if manifest.get("models") != models:
            raise ValueError(f"run {resume} used the models {manifest.get('models')}, not {models}")
        for name, _ in ARM_FLAGS:
            was_on = bool(manifest["settings"].get(name))
            if was_on != bool(getattr(settings, name)):
                raise ValueError(f"run {resume} had {name.upper()}={was_on}; set it the same")
        if arm_tags(manifest["settings"]) != arm_tags(settings.model_dump()):
            raise ValueError(f"run {resume} was {'+'.join(arm_tags(manifest['settings']))}")
        if manifest["dataset"].get("type") != question_type:
            raise ValueError(f"run {resume} used --type {manifest['dataset'].get('type')}")
    else:
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        writer = parse_spec(models["synth"])[0]  # the writer's provider names the run
        run_id = f"{stamp}-{arm_name(strategy)}-{writer}-{git['commit'][:7]}"
        run_dir = runs_dir / run_id
        run_dir.mkdir(parents=True)
        manifest = build_manifest(
            run_id,
            strategy,
            provider,
            dataset_path,
            len(rows),
            limit,
            question_type,
            git,
            allow_dirty,
            corpus_info,
            models,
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
            except SERVER_DOWN as exc:
                raise ServerUnavailable(
                    f"lost a server on {row['id']} ({type(exc).__name__}: {exc}). "
                    f"Run {run_dir.name} stopped; once the server is back, "
                    f"continue it with --resume {run_dir.name}"
                ) from exc
            except Exception as exc:  # noqa: BLE001 - recorded, and counted by the judge
                log.exception("agent failed on %s", row["id"])
                error = f"{type(exc).__name__}: {exc}"
            out = output_row(row, result, time.perf_counter() - start, error)
            if out.get("failed_workers"):
                log.warning(
                    "%s: %d of %d sub-questions failed; the answer was written without them",
                    row["id"], out["failed_workers"], len(out["workers"]),
                )  # fmt: skip
            line = json.dumps(out)
            async with write_lock:
                with outputs.open("a") as f:
                    f.write(line + "\n")

    try:
        try:
            async with asyncio.TaskGroup() as group:  # one lost server cancels the rest
                for i, row in enumerate(todo):
                    group.create_task(one(i, row))
        except* ServerUnavailable as group_error:
            raise group_error.exceptions[0] from None
    finally:
        manifest["corpus"]["chunks_at_end"] = (
            None if orch.closed_book else await orch.store.count_chunks()
        )
        manifest["finished_at"] = datetime.now(UTC).isoformat(timespec="seconds")
        manifest["outputs"] = len(read_outputs(run_dir))
        _write_manifest(run_dir, manifest)
        await orch.store.close()
        await orch.aclose()
    return run_dir


def _orchestrator(strategy, provider, store, plans) -> Orchestrator:
    if store is None and plans is None:
        return Orchestrator(provider=provider, retrieval_strategy=strategy)
    return Orchestrator(
        store, provider=provider, retrieval_strategy=strategy, mode="frozen", plans=plans
    )


async def _corpus_info(orch: Orchestrator, version: str | None, manifest: dict | None) -> dict:
    """What the run reads from: a checked frozen corpus, or live memory."""
    if version is None:
        # Live memory grows during the run, so both counts are recorded.
        chunks = None if orch.closed_book else await orch.store.count_chunks()
        return {"version": None, "chunks_at_start": chunks, "chunks_at_end": None}
    info = {
        "version": version,
        "chunk_fingerprint": manifest["chunk_fingerprint"],
        "plans_sha256": manifest["plans"]["sha256"],
    }
    if orch.closed_book:  # reads nothing, but belongs with the corpus's runs
        return info | {"chunks_at_start": None, "chunks_at_end": None}
    stats = await corpora.verify(orch.store, manifest)
    return info | {"chunks_at_start": stats["chunks"], "chunks_at_end": None}


def _write_manifest(run_dir: Path, manifest: dict) -> None:
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--strategy", default=settings.default_strategy, choices=STRATEGIES)
    ap.add_argument("--provider", default=settings.primary_provider, choices=list(PROVIDERS))
    ap.add_argument("--limit", type=int, help="only the first N questions")
    ap.add_argument("--type", choices=QUESTION_TYPES, help="only questions of this type")
    ap.add_argument("--allow-dirty", action="store_true", help="run with uncommitted changes")
    ap.add_argument("--resume", metavar="RUN_ID", help="continue an interrupted run")
    ap.add_argument("--corpus", metavar="VERSION", help="run on a frozen corpus, e.g. v1")
    args = ap.parse_args(argv)
    configure_logging()
    try:
        if args.corpus and not settings.today:
            # The agents are told the corpus's build date, so a rerun's prompts
            # match the first run's, and "latest" means as of the corpus.
            settings.today = corpora.load_manifest(args.corpus)["created_at"][:10]
        run_dir = asyncio.run(
            generate(
                args.strategy,
                args.provider,
                limit=args.limit,
                question_type=args.type,
                allow_dirty=args.allow_dirty,
                resume=args.resume,
                corpus=args.corpus,
            )
        )
    except (DirtyTreeError, CorpusError, ServerUnavailable) as exc:
        sys.exit(f"error: {exc}")
    print(run_dir.name)


if __name__ == "__main__":
    main()
