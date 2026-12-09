"""A model per role: settings, shared clients, and the orchestrator's wiring."""

from __future__ import annotations

import pytest

from src import orchestrator as orchestrator_module
from src.agents.worker import WorkerResult
from src.config import settings
from src.memory.store import Retrieved
from src.models.roles import ROLES, RoleModels, judge_spec, role_spec, role_specs
from src.orchestrator import Orchestrator
from tests.fakes import FakeLLM


@pytest.fixture(autouse=True)
def no_role_settings(monkeypatch):
    for role in (*ROLES, "judge"):
        monkeypatch.setattr(settings, f"{role}_model", "")
    monkeypatch.setattr(settings, "primary_provider", "ollama")
    monkeypatch.setattr(settings, "ollama_model", "qwen2.5:7b")


def test_an_empty_role_uses_the_run_provider_and_its_default_model():
    assert role_spec("planner") == "ollama/qwen2.5:7b"  # PRIMARY_PROVIDER
    assert role_spec("planner", "anthropic") == f"anthropic/{settings.anthropic_model}"


def test_a_role_setting_beats_the_run_provider(monkeypatch):
    monkeypatch.setattr(settings, "synth_model", "claude-code/claude-haiku-5-5")
    assert role_specs("ollama") == {
        "planner": "ollama/qwen2.5:7b",
        "grader": "ollama/qwen2.5:7b",
        "synth": "claude-code/claude-haiku-5-5",
    }


@pytest.mark.parametrize("bad", ["qwen2.5:7b", "mistral/large", "ollama/"])
def test_a_bad_role_setting_names_the_setting(monkeypatch, bad):
    monkeypatch.setattr(settings, "grader_model", bad)
    with pytest.raises(ValueError, match="GRADER_MODEL"):
        role_spec("grader")


def test_roles_with_the_same_model_share_one_client(monkeypatch):
    monkeypatch.setattr(settings, "synth_model", "anthropic/claude-haiku-5-5")
    models = RoleModels.from_settings("ollama")
    assert models.planner is models.grader  # one client, one connection pool
    assert models.synth is not models.planner
    assert models.specs() == {
        "planner": "ollama/qwen2.5:7b",
        "grader": "ollama/qwen2.5:7b",
        "synth": "anthropic/claude-haiku-5-5",
    }


async def test_a_shared_client_is_closed_once():
    closed = []

    class Closing(FakeLLM):
        async def aclose(self):
            closed.append(self)

    shared, writer = Closing("x"), Closing("y")
    await RoleModels(shared, shared, writer).aclose()
    assert closed == [shared, writer]


def test_judge_defaults_to_the_local_model(monkeypatch):
    assert judge_spec() == "ollama/qwen2.5:7b"
    monkeypatch.setattr(settings, "judge_model", "claude-code/claude-haiku-5-5")
    assert judge_spec() == "claude-code/claude-haiku-5-5"


class RecordingWorker:
    """Replaces Worker and remembers the model it was given to grade with."""

    graders: list = []

    def __init__(self, store, retriever, embedder, llm, *args, **kwargs):
        self.graders.append(llm)

    async def run(self, question: str, prior=()) -> WorkerResult:
        chunk = Retrieved(1, f"About {question}.", "https://a.example", "A", 1.0)
        return WorkerResult(question, [chunk])


async def test_each_role_calls_its_own_model(monkeypatch, fake_store, fake_embedder):
    RecordingWorker.graders = []
    monkeypatch.setattr(orchestrator_module, "Worker", RecordingWorker)
    planner = FakeLLM({"subquestions": [{"id": "q1", "question": "What is RRF?"}]})
    grader = FakeLLM("unused")
    synth = FakeLLM("RRF fuses rankings [1].")
    orch = Orchestrator(
        fake_store,
        retrieval_strategy="hybrid",
        embedder=fake_embedder,
        models=RoleModels(planner, grader, synth),
    )

    result = await orch.run("What is RRF?")

    assert result.error is None
    assert len(planner.calls) == 1 and "What is RRF?" in planner.calls[0]["prompt"]
    assert RecordingWorker.graders == [grader]
    assert len(synth.calls) == 1 and result.report.text.startswith("RRF fuses")


async def test_closed_book_answers_with_the_synth_model():
    planner, grader, synth = FakeLLM("p"), FakeLLM("g"), FakeLLM("An answer.")
    orch = Orchestrator(
        object(), retrieval_strategy="closed_book", models=RoleModels(planner, grader, synth)
    )
    result = await orch.run("What is RRF?")
    assert result.report.text == "An answer."
    assert planner.calls == [] and grader.calls == [] and len(synth.calls) == 1


def test_llm_puts_one_model_in_every_role(fake_store, fake_embedder):
    llm = FakeLLM("x")
    orch = Orchestrator(fake_store, embedder=fake_embedder, llm=llm)
    assert orch.models.planner is orch.models.grader is orch.models.synth is llm
