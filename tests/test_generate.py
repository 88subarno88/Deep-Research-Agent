"""Stage 1 of the eval: saved outputs and the reproducibility manifest."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from evals import generate as gen
from evals.dataset import dataset_sha256, load_dataset
from src.agents.planner import Plan, SubQuestion
from src.agents.synthesizer import Report
from src.agents.worker import WorkerResult
from src.config import settings
from src.memory.store import Retrieved
from src.orchestrator import RunResult
from tests.fakes import FakeStore

CLEAN = {"commit": "abc1234def5678", "dirty": False}


@pytest.fixture(autouse=True)
def no_injection_defences(monkeypatch):
    """The agent as the committed benchmark ran it; tests that need them set them."""
    monkeypatch.setattr(settings, "injection_defences", "")


@pytest.fixture
def dataset(tmp_path):
    path = tmp_path / "dataset.jsonl"
    rows = [
        {"question": "What is RRF?", "ground_truth": "Rank fusion.", "must_cite_sources": []},
        {"question": "What is BM25?", "ground_truth": "A ranking function."},
        {"question": "BOOM", "ground_truth": "-"},
    ]
    path.write_text("// a comment\n" + "\n".join(json.dumps(r) for r in rows) + "\n\n")
    return path


def _report(question: str) -> RunResult:
    a = Retrieved(11, "RRF sums 1/(k+rank).", "https://a.example", "A", 0.9)
    b = Retrieved(12, "Used in hybrid search.", "https://b.example", "B", 0.5)
    a2 = Retrieved(13, "k is usually 60.", "https://a.example", "A", 0.4)
    report = Report(
        text="RRF fuses rankings [1]. It is used in hybrid search [2].",
        sources=["https://a.example", "https://b.example"],
        context_chunks=3,
        dropped_chunks=1,
        context=[a, b, a2],
    )
    plan = Plan(subquestions=[SubQuestion(id="q1", question=question)])
    workers = [WorkerResult(question, [a, b, a2], notes=["a note"])]
    return RunResult(question, plan, workers, report, {"total_tokens": 42}, "hybrid")


class StubOrchestrator:
    def __init__(self, strategy="hybrid"):
        self.strategy = strategy
        self.closed_book = strategy == "closed_book"
        self.store = FakeStore()
        self.asked: list[str] = []

    async def setup(self):
        pass

    async def aclose(self):
        pass

    async def run(self, question, prior=()):
        self.asked.append(question)
        await asyncio.sleep(0)  # a real agent awaits its servers, so it can be cancelled
        if question == "BOOM":
            raise RuntimeError("agent exploded")
        return _report(question)


async def _generate(tmp_path, dataset, stub=None, **kw):
    stub = stub or StubOrchestrator()
    kw.setdefault("git", CLEAN)
    run_dir = await gen.generate(
        "hybrid",
        "ollama",
        dataset_path=dataset,
        runs_dir=tmp_path / "runs",
        make_orchestrator=lambda *args: stub,
        **kw,
    )
    return run_dir, stub


def test_dataset_rows_get_stable_ids(dataset):
    assert [r["id"] for r in load_dataset(dataset)] == ["q001", "q002", "q003"]


def test_duplicate_ids_are_rejected(tmp_path):
    path = tmp_path / "d.jsonl"
    path.write_text('{"id": "x", "question": "a"}\n{"id": "x", "question": "b"}\n')
    with pytest.raises(ValueError, match="duplicate"):
        load_dataset(path)


async def test_outputs_keep_the_passages_behind_each_source_number(tmp_path, dataset):
    run_dir, _ = await _generate(tmp_path, dataset)
    rows = {r["id"]: r for r in gen.read_outputs(run_dir)}

    row = rows["q001"]
    assert row["answer"].startswith("RRF fuses rankings [1].")
    assert row["ground_truth"] == "Rank fusion."
    assert row["type"] is None  # the fixture rows have no type; the real dataset does
    assert [(s["n"], s["url"]) for s in row["sources"]] == [
        (1, "https://a.example"),
        (2, "https://b.example"),
    ]
    assert [p["text"] for p in row["sources"][0]["passages"]] == [
        "RRF sums 1/(k+rank).",
        "k is usually 60.",
    ]
    assert row["sources"][0]["title"] == "A"
    assert row["plan"] == [{"id": "q1", "question": "What is RRF?", "depends_on": []}]
    assert row["workers"][0]["notes"] == ["a note"]
    assert row["dropped_chunks"] == 1 and row["cost"] == {"total_tokens": 42}
    assert row["error"] is None


async def test_a_crash_is_recorded_not_fatal(tmp_path, dataset):
    run_dir, _ = await _generate(tmp_path, dataset)
    rows = {r["id"]: r for r in gen.read_outputs(run_dir)}
    assert rows["q003"]["error"] == "RuntimeError: agent exploded"
    assert rows["q003"]["answer"] == ""
    assert rows["q002"]["error"] is None


async def test_manifest_describes_the_run(tmp_path, dataset, monkeypatch):
    monkeypatch.setattr(settings, "tavily_api_key", "tvly-SECRET123")
    monkeypatch.setattr(settings, "database_url", "postgresql://user:pw@localhost:5433/db")
    run_dir, _ = await _generate(tmp_path, dataset, limit=2)

    text = (run_dir / "manifest.json").read_text()
    manifest = json.loads(text)
    assert run_dir.name == manifest["run_id"] and run_dir.name.endswith("-hybrid-ollama-abc1234")
    assert manifest["git"] == {"commit": CLEAN["commit"], "dirty": False, "allow_dirty": False}
    assert manifest["dataset"]["sha256"] == dataset_sha256(dataset)
    assert manifest["dataset"]["questions"] == 2 and manifest["outputs"] == 2
    assert manifest["models"] == {
        role: f"ollama/{settings.ollama_model}" for role in ("planner", "grader", "synth")
    }
    assert manifest["settings"]["chunk_size_tokens"] == settings.chunk_size_tokens
    assert manifest["corpus"] == {"version": None, "chunks_at_start": 0, "chunks_at_end": 0}
    # Secrets never reach the file.
    assert manifest["settings"]["tavily_api_key"] == "<set>"
    assert manifest["settings"]["database_url"] == "postgresql://***@localhost:5433/db"
    assert "SECRET123" not in text and "user:pw" not in text


async def test_a_dirty_tree_is_refused(tmp_path, dataset):
    with pytest.raises(gen.DirtyTreeError, match="--allow-dirty"):
        await _generate(tmp_path, dataset, git={"commit": "abc", "dirty": True})
    assert not (tmp_path / "runs").exists()


async def test_allow_dirty_is_recorded(tmp_path, dataset):
    run_dir, _ = await _generate(
        tmp_path, dataset, git={"commit": "abc1234", "dirty": True}, allow_dirty=True
    )
    git = json.loads((run_dir / "manifest.json").read_text())["git"]
    assert git == {"commit": "abc1234", "dirty": True, "allow_dirty": True}


async def test_resume_skips_finished_questions(tmp_path, dataset):
    run_dir, _ = await _generate(tmp_path, dataset, limit=1)
    stub = StubOrchestrator()
    await _generate(tmp_path, dataset, stub=stub, resume=run_dir.name)
    assert stub.asked == ["What is BM25?", "BOOM"]
    assert sorted(r["id"] for r in gen.read_outputs(run_dir)) == ["q001", "q002", "q003"]


class ServerDiesOrchestrator(StubOrchestrator):
    """Ollama is killed while the second question is being answered."""

    async def run(self, question, prior=()):
        if question == "What is BM25?":
            self.asked.append(question)
            raise httpx.ConnectError("All connection attempts failed")
        return await super().run(question)


@pytest.mark.parametrize(
    "lost",
    [
        httpx.ConnectError("All connection attempts failed"),
        httpx.RemoteProtocolError("Server disconnected without sending a response."),
        ConnectionRefusedError(111, "Connection refused"),
    ],
)
async def test_a_lost_server_stops_the_run_without_a_row(tmp_path, dataset, monkeypatch, lost):
    monkeypatch.setattr(settings, "eval_concurrency", 1)

    class Stub(StubOrchestrator):
        async def run(self, question, prior=()):
            if question == "What is BM25?":
                raise lost
            return await super().run(question)

    with pytest.raises(gen.ServerUnavailable, match=r"q002 .*--resume \S+-hybrid-ollama-abc1234"):
        await _generate(tmp_path, dataset, stub=Stub())
    (run_dir,) = (tmp_path / "runs").iterdir()
    # The lost question has no row, and the one in flight was cancelled.
    assert [r["id"] for r in gen.read_outputs(run_dir)] == ["q001"]


async def test_resume_asks_again_what_a_lost_server_interrupted(tmp_path, dataset, monkeypatch):
    monkeypatch.setattr(settings, "eval_concurrency", 1)
    with pytest.raises(gen.ServerUnavailable):
        await _generate(tmp_path, dataset, stub=ServerDiesOrchestrator())
    (run_dir,) = (tmp_path / "runs").iterdir()

    stub = StubOrchestrator()
    await _generate(tmp_path, dataset, stub=stub, resume=run_dir.name)
    assert stub.asked == ["What is BM25?", "BOOM"]
    rows = {r["id"]: r for r in gen.read_outputs(run_dir)}
    assert sorted(rows) == ["q001", "q002", "q003"]
    assert rows["q002"]["error"] is None  # an agent crash is still recorded:
    assert rows["q003"]["error"] == "RuntimeError: agent exploded"


async def test_resume_refuses_a_run_from_another_commit(tmp_path, dataset):
    run_dir, _ = await _generate(tmp_path, dataset, limit=1)
    with pytest.raises(ValueError, match="was made at commit"):
        await _generate(
            tmp_path, dataset, resume=run_dir.name, git={"commit": "fff0000", "dirty": False}
        )


async def test_resume_refuses_a_run_with_other_models(tmp_path, dataset, monkeypatch):
    run_dir, _ = await _generate(tmp_path, dataset, limit=1)
    monkeypatch.setattr(settings, "synth_model", "claude-code/claude-haiku-5-5")
    with pytest.raises(ValueError, match="used the models"):
        await _generate(tmp_path, dataset, resume=run_dir.name)


async def test_a_dependency_passing_run_is_its_own_arm(tmp_path, dataset, monkeypatch):
    monkeypatch.setattr(settings, "dependency_passing", True)
    run_dir, _ = await _generate(tmp_path, dataset, limit=1)
    assert "-hybrid+deps-ollama-" in run_dir.name
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["strategy"] == "hybrid" and manifest["settings"]["dependency_passing"]
    # Resuming with the flag off would mix the two arms in one run.
    monkeypatch.setattr(settings, "dependency_passing", False)
    with pytest.raises(ValueError, match="DEPENDENCY_PASSING=True"):
        await _generate(tmp_path, dataset, resume=run_dir.name)


def test_runs_with_verification_are_their_own_arm(monkeypatch):
    monkeypatch.setattr(settings, "dependency_passing", True)
    monkeypatch.setattr(settings, "verify_claims", True)
    assert gen.arm_name("hybrid") == "hybrid+deps+verify"
    monkeypatch.setattr(settings, "dependency_passing", False)
    assert gen.arm_name("rerank") == "rerank+verify"


def test_runs_with_injection_defences_are_their_own_arm(monkeypatch):
    monkeypatch.setattr(settings, "injection_defences", "delimit,rule,strip,filter")
    assert gen.arm_name("hybrid") == "hybrid+guard"


async def test_type_picks_questions_of_one_type(tmp_path):
    path = tmp_path / "typed.jsonl"
    rows = [
        {"type": "definition", "question": "What is RRF?", "ground_truth": "-"},
        {"type": "multi_hop", "question": "Who made BM25 and when?", "ground_truth": "-"},
        {"type": "multi_hop", "question": "What did ColBERT improve?", "ground_truth": "-"},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    run_dir, stub = await _generate(tmp_path, path, question_type="multi_hop", limit=1)
    assert stub.asked == ["Who made BM25 and when?"]
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["dataset"]["type"] == "multi_hop"
    with pytest.raises(ValueError, match="--type multi_hop"):
        await _generate(tmp_path, path, resume=run_dir.name)


def test_git_state_reads_the_real_repo():
    state = gen.git_state()
    assert len(state["commit"]) == 40 and isinstance(state["dirty"], bool)


def test_the_command_leaves_out_local_paths():
    script = str(gen.REPO_ROOT / "evals" / "build_corpus.py")
    assert gen.command_line([script, "--version", "v1"]) == (
        "python -m evals.build_corpus --version v1"
    )
    assert gen.command_line(["/usr/lib/bin/pytest", "-q"]) == "pytest -q"
    assert gen.command_line([]) == ""
