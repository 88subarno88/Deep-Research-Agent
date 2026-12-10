"""Frozen corpora: building, describing, checking, and running on one."""

from __future__ import annotations

import json

import pytest

from evals import build_corpus
from evals import corpus as corpora
from evals import generate as gen
from evals.corpus import CorpusError
from evals.dataset import dataset_sha256
from src.agents import worker as worker_module
from src.config import settings
from src.orchestrator import Orchestrator
from src.tools.search import SearchResult
from tests.fakes import GRADE_SUFFICIENT, FakeEmbedder, FakeLLM, FakeStore

CLEAN = {"commit": "abc1234def5678", "dirty": False}
QUESTIONS = ["What is RRF?", "What is BM25?", "How do RRF and BM25 combine?"]


@pytest.fixture
def dataset(tmp_path):
    path = tmp_path / "dataset.jsonl"
    rows = [{"id": f"q{i:03}", "question": q} for i, q in enumerate(QUESTIONS, 1)]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return path


class Web(list):
    """The queries searched. Tavily finds nothing (or raises `tavily_error`);
    Wikipedia returns one page per query, whose text repeats the query."""

    tavily_error: Exception | None = None


@pytest.fixture
def web(monkeypatch):
    queries = Web()

    async def tavily_search(query, max_results, include_raw):
        if queries.tavily_error:
            raise queries.tavily_error
        return []

    async def wikipedia_search(query):
        queries.append(query)
        slug = query.replace(" ", "_").strip("?")
        return SearchResult(f"https://wiki.example/{slug}", query, "", f"{query} Answer text.")

    async def nothing(*args, **kwargs):
        return []

    monkeypatch.setattr(settings, "tavily_api_key", "test-key")
    monkeypatch.setattr(worker_module, "tavily_search", tavily_search)
    monkeypatch.setattr(worker_module, "wikipedia_search", wikipedia_search)
    monkeypatch.setattr(worker_module, "arxiv_search", nothing)
    return queries


def _llm(fail_planning_on: str | None = None) -> FakeLLM:
    def reply(prompt: str):
        if prompt.startswith("Research question:"):
            question = prompt.removeprefix("Research question: ")
            if question == fail_planning_on:
                return ConnectionError("Ollama is down")
            return {"subquestions": [{"id": "s1", "question": f"Explain: {question}"}]}
        return GRADE_SUFFICIENT

    return FakeLLM(reply)


@pytest.fixture
def store():
    return FakeStore()


@pytest.fixture
def offline_db(monkeypatch):
    """No Postgres: database creation is a no-op and the dump is a small file."""

    async def create_database(version, base=None, *, replace=False):
        pass

    async def dump(dsn, path):
        path.write_bytes(b"PGDMP fake dump")

    monkeypatch.setattr(corpora, "create_database", create_database)
    monkeypatch.setattr(corpora, "dump", dump)


async def _build(tmp_path, dataset, store, llm=None, **kw):
    kw.setdefault("git", CLEAN)
    return await build_corpus.build(
        "v1",
        "ollama",
        dataset_path=dataset,
        corpus_dir=tmp_path / "corpus",
        make_orchestrator=lambda s: Orchestrator(
            store, embedder=FakeEmbedder(), llm=llm or _llm(), mode="build"
        ),
        **kw,
    )


# ---- names ----


def test_each_version_has_its_own_database():
    base = "postgresql://u:p@localhost:5433/research?sslmode=disable"
    assert (
        corpora.database_url("v1", base)
        == "postgresql://u:p@localhost:5433/dra_corpus_v1?sslmode=disable"
    )


@pytest.mark.parametrize("bad", ["1", "v1; DROP TABLE x", "V1", "v", "../v1"])
def test_versions_are_checked_before_they_reach_sql(bad):
    with pytest.raises(CorpusError, match="should look like"):
        corpora.database_name(bad)


# ---- building ----


async def test_build_saves_plans_and_describes_the_corpus(
    tmp_path, dataset, store, web, offline_db
):
    manifest = await _build(tmp_path, dataset, store)

    files = corpora.files("v1", tmp_path / "corpus")
    rows = corpora.read_plan_rows(files.plans)
    assert [r["id"] for r in rows] == ["q001", "q002", "q003"]
    assert rows[0]["subquestions"] == [
        {"id": "s1", "question": "Explain: What is RRF?", "depends_on": []}
    ]
    assert rows[0]["build"]["workers"][0]["queries"] == ["Explain: What is RRF?"]
    assert sorted(web) == sorted(f"Explain: {q}" for q in QUESTIONS)

    stats = await store.corpus_stats()
    assert manifest["counts"] == {k: stats[k] for k in ("sources", "documents", "chunks")}
    assert manifest["chunk_fingerprint"] == stats["chunk_fingerprint"]
    assert manifest["dump"]["sha256"] == corpora.file_sha256(files.dump)
    assert manifest["plans"]["sha256"] == corpora.file_sha256(files.plans)
    assert manifest["dataset"]["sha256"] == dataset_sha256(dataset)
    assert manifest["git"]["commit"] == CLEAN["commit"] and manifest["finished_at"]
    assert manifest["build"]["questions"] == 3 and manifest["build"]["errors"] == 0
    assert json.loads(files.manifest.read_text()) == manifest
    assert corpora.load_plans("v1", tmp_path / "corpus")["What is BM25?"].subquestions[0].id == "s1"


async def test_build_refuses_a_dirty_tree(tmp_path, dataset, store, offline_db):
    with pytest.raises(gen.DirtyTreeError):
        await _build(tmp_path, dataset, store, git={"commit": "abc", "dirty": True})


async def test_a_question_that_cant_be_planned_is_retried_on_resume(
    tmp_path, dataset, store, web, offline_db
):
    with pytest.raises(CorpusError, match="1 questions couldn't be planned .q002."):
        await _build(tmp_path, dataset, store, llm=_llm(fail_planning_on="What is BM25?"))
    files = corpora.files("v1", tmp_path / "corpus")
    assert not files.dump.exists()
    with pytest.raises(CorpusError, match="never finished"):
        corpora.load_manifest("v1", tmp_path / "corpus")

    web.clear()
    manifest = await _build(tmp_path, dataset, store, resume=True)

    assert web == ["Explain: What is BM25?"]  # only the missing question
    assert sorted(r["id"] for r in corpora.read_plan_rows(files.plans)) == [
        "q001",
        "q002",
        "q003",
    ]
    assert manifest["build"]["questions"] == 3


async def test_a_tavily_failure_stops_the_build_until_resumed(
    tmp_path, dataset, store, web, offline_db, monkeypatch
):
    web.tavily_error = RuntimeError("432 usage limit exceeded")
    with pytest.raises(CorpusError, match="432 usage limit.*--resume"):
        await _build(tmp_path, dataset, store)
    files = corpora.files("v1", tmp_path / "corpus")
    assert corpora.read_plan_rows(files.plans) == []  # nothing saved without Tavily
    assert not files.dump.exists()

    web.tavily_error = None
    manifest = await _build(tmp_path, dataset, store, resume=True)
    assert manifest["build"]["questions"] == 3 and manifest["build"]["errors"] == 0


async def test_a_build_without_a_tavily_key_stops(
    tmp_path, dataset, store, web, offline_db, monkeypatch
):
    monkeypatch.setattr(settings, "tavily_api_key", "")
    with pytest.raises(CorpusError, match="TAVILY_API_KEY is not set"):
        await _build(tmp_path, dataset, store)


async def test_an_existing_version_is_not_overwritten(tmp_path, dataset, store, web, offline_db):
    await _build(tmp_path, dataset, store)
    with pytest.raises(CorpusError, match="already has files"):
        await _build(tmp_path, dataset, store)


async def test_resume_refuses_another_commit(tmp_path, dataset, store, web, offline_db):
    await _build(tmp_path, dataset, store, limit=1)
    with pytest.raises(CorpusError, match="was started at abc1234"):
        await _build(
            tmp_path, dataset, store, limit=1, resume=True, git={"commit": "fff", "dirty": False}
        )


# ---- checking ----


async def test_verify_names_what_differs(tmp_path, dataset, store, web, offline_db):
    manifest = await _build(tmp_path, dataset, store)
    assert (await corpora.verify(store, manifest))["chunks"] == manifest["counts"]["chunks"]

    store.chunks[0]["content"] += " edited"
    with pytest.raises(CorpusError, match="chunk_fingerprint: database"):
        await corpora.verify(store, manifest)


# ---- running on a frozen corpus ----


class RecordingOrchestrator:
    """Records what generate built it with; answers every question the same way."""

    def __init__(self, strategy, provider, store, plans, corpus_store):
        self.strategy, self.provider = strategy, provider
        self.given_store, self.plans = store, plans
        self.closed_book = strategy == "closed_book"
        self.store = corpus_store

    async def setup(self):
        pass

    async def aclose(self):
        pass

    async def run(self, question, prior=()):
        from tests.test_generate import _report

        return _report(question)


async def _frozen_run(tmp_path, dataset, store, strategy="hybrid", **kw):
    made = []

    def make(strategy, provider, given_store, plans):
        made.append(RecordingOrchestrator(strategy, provider, given_store, plans, store))
        return made[-1]

    run_dir = await gen.generate(
        strategy,
        "ollama",
        dataset_path=dataset,
        runs_dir=tmp_path / "runs",
        corpus="v1",
        corpus_dir=tmp_path / "corpus",
        make_orchestrator=make,
        git=CLEAN,
        **kw,
    )
    return run_dir, made[0]


async def test_a_frozen_run_uses_the_corpus_database_and_saved_plans(
    tmp_path, dataset, store, web, offline_db, monkeypatch
):
    manifest = await _build(tmp_path, dataset, store)
    monkeypatch.setattr(settings, "database_url", "postgresql://u:p@db:5432/research")

    run_dir, orch = await _frozen_run(tmp_path, dataset, store)

    assert orch.given_store.dsn == "postgresql://u:p@db:5432/dra_corpus_v1"
    assert set(orch.plans) == set(QUESTIONS)
    run = json.loads((run_dir / "manifest.json").read_text())
    assert run["corpus"] == {
        "version": "v1",
        "chunk_fingerprint": manifest["chunk_fingerprint"],
        "plans_sha256": manifest["plans"]["sha256"],
        "chunks_at_start": manifest["counts"]["chunks"],
        "chunks_at_end": manifest["counts"]["chunks"],
    }


async def test_closed_book_on_a_corpus_reads_no_database(tmp_path, dataset, store, web, offline_db):
    await _build(tmp_path, dataset, store)
    store.chunks.clear()  # would fail verification if it were checked
    run_dir, orch = await _frozen_run(tmp_path, dataset, store, strategy="closed_book")
    assert orch.given_store is None
    run = json.loads((run_dir / "manifest.json").read_text())
    assert run["corpus"]["version"] == "v1" and run["corpus"]["chunks_at_start"] is None


async def test_a_changed_database_is_refused(tmp_path, dataset, store, web, offline_db):
    await _build(tmp_path, dataset, store)
    store.chunks.pop()
    with pytest.raises(CorpusError, match="doesn't match corpus v1"):
        await _frozen_run(tmp_path, dataset, store)


async def test_a_changed_dataset_is_refused(tmp_path, dataset, store, web, offline_db):
    await _build(tmp_path, dataset, store)
    dataset.write_text(dataset.read_text() + '{"id": "q004", "question": "New?"}\n')
    with pytest.raises(CorpusError, match="another version of the dataset"):
        await _frozen_run(tmp_path, dataset, store)


async def test_resume_refuses_another_corpus(tmp_path, dataset, store, web, offline_db):
    await _build(tmp_path, dataset, store)
    run_dir, _ = await _frozen_run(tmp_path, dataset, store, limit=1)
    with pytest.raises(ValueError, match="used corpus v1"):
        await gen.generate(
            "hybrid",
            "ollama",
            dataset_path=dataset,
            runs_dir=tmp_path / "runs",
            resume=run_dir.name,
            make_orchestrator=lambda *args: RecordingOrchestrator(*args, store),
            git=CLEAN,
        )


# ---- PostgreSQL client versions ----


@pytest.fixture
def pg_installs(tmp_path, monkeypatch):
    """Fake pg_dump scripts: `install(folder, major)` makes one that reports `major`."""

    def install(folder: str, major: int):
        bin_dir = tmp_path / folder
        bin_dir.mkdir(parents=True, exist_ok=True)
        tool = bin_dir / "pg_dump"
        tool.write_text(f'#!/bin/sh\necho "pg_dump (PostgreSQL) {major}.2 (Ubuntu)"\n')
        tool.chmod(0o755)
        return str(tool)

    monkeypatch.setattr(corpora, "PG_VERSIONED_BIN", str(tmp_path / "pg{major}"))
    monkeypatch.setattr(corpora.shutil, "which", lambda name: None)
    return install


def test_the_tool_on_path_is_used_when_it_matches(pg_installs, monkeypatch):
    on_path = pg_installs("bin", 16)
    monkeypatch.setattr(corpora.shutil, "which", lambda name: on_path)
    assert corpora.pg_tool("pg_dump", 16) == on_path


def test_a_versioned_install_wins_over_a_newer_one_on_path(pg_installs, monkeypatch):
    newer = pg_installs("bin", 17)
    monkeypatch.setattr(corpora.shutil, "which", lambda name: newer)
    matching = pg_installs("pg16", 16)
    assert corpora.pg_tool("pg_dump", 16) == matching


def test_a_mismatched_client_is_refused_with_a_hint(pg_installs, monkeypatch):
    newer = pg_installs("bin", 17)
    monkeypatch.setattr(corpora.shutil, "which", lambda name: newer)
    with pytest.raises(CorpusError, match=r"PostgreSQL 16 .*version 17.*postgresql-client-16"):
        corpora.pg_tool("pg_dump", 16)


def test_a_missing_client_is_refused(pg_installs):
    with pytest.raises(CorpusError, match="apt install postgresql-client-16"):
        corpora.pg_tool("pg_dump", 16)
