"""How much research a question gets: the classifier, the orchestrator, the eval."""

from __future__ import annotations

import pytest

from evals import effort as effort_eval
from evals.compare import METRICS, Result
from evals.generate import arm_tags, output_row, run_models
from src.agents.effort import choose_effort
from src.config import settings
from src.observability import BudgetExceeded, CostTracker
from tests.fakes import FakeLLM
from tests.test_orchestrator import _orchestrator, _plan, scripted  # noqa: F401 - a fixture

pytestmark = pytest.mark.usefixtures("scripted")

SINGLE = {"reason": "one fact", "effort": "single"}
FULL = {"reason": "two parts", "effort": "full"}


# ---- the classifier ----


async def test_the_classifier_returns_its_choice_and_records_the_cost():
    llm, cost = FakeLLM(SINGLE), CostTracker()
    choice = await choose_effort("What is BM25?", llm, cost)
    assert (choice.effort, choice.reason) == ("single", "one fact")
    assert llm.calls[0]["temperature"] == 0.0 and "{today}" not in llm.calls[0]["system"]
    assert cost.summary()["llm_calls"] == 1


@pytest.mark.parametrize("reply", ["not json", {"effort": "some"}, RuntimeError("down")])
async def test_a_broken_classifier_means_the_full_research(reply):
    assert (await choose_effort("q", FakeLLM(reply), CostTracker())).effort == "full"


async def test_classifier_budget_errors_propagate():
    with pytest.raises(BudgetExceeded):
        await choose_effort("q", FakeLLM(SINGLE), CostTracker(max_tokens=1))


# ---- the orchestrator ----


async def _run(monkeypatch, store, embedder, effort, *replies, mode="live"):
    monkeypatch.setattr(settings, "research_effort", effort)
    orch = _orchestrator(_plan(("a", []), ("b", [])), store, embedder)
    orch.mode = mode
    orch.models.planner.replies = [*replies, "Report [1]."]
    events = []
    result = await orch.run("question", on_event=events.append)
    return result, events, orch.models.planner.calls


async def test_single_searches_once_and_skips_the_planner(fake_store, fake_embedder, monkeypatch):
    result, events, calls = await _run(monkeypatch, fake_store, fake_embedder, "single")
    assert [sq.question for sq in result.plan.subquestions] == ["question"]
    assert len(calls) == 1  # the report
    assert events[0].type == "plan_ready" and events[0].data["effort"] == "single"
    assert output_row({"id": "q1", "question": "q"}, result, 1.0, None)["effort"] == "single"


@pytest.mark.parametrize(
    ("choice", "questions"), [(SINGLE, ["question"]), (FULL, ["a", "b"])], ids=["single", "full"]
)
async def test_auto_follows_the_classifier(
    choice, questions, fake_store, fake_embedder, monkeypatch
):
    replies = [choice] if choice is SINGLE else [choice, _plan(("a", []), ("b", []))]
    result, _, _ = await _run(monkeypatch, fake_store, fake_embedder, "auto", *replies)
    assert [sq.question for sq in result.plan.subquestions] == questions
    assert result.effort == choice["effort"]


async def test_a_corpus_build_always_does_the_full_research(fake_store, fake_embedder, monkeypatch):
    plan = _plan(("a", []), ("b", []))
    result, _, _ = await _run(monkeypatch, fake_store, fake_embedder, "single", plan, mode="build")
    assert result.effort == "full" and len(result.plan.subquestions) == 2


def test_effort_is_its_own_arm_and_names_its_model(monkeypatch):
    assert arm_tags({"research_effort": "full"}) == [] == arm_tags({})
    assert arm_tags({"research_effort": "single"}) == ["single"]
    assert set(run_models("hybrid", "ollama", frozen=True)) == {"synth"}
    monkeypatch.setattr(settings, "research_effort", "auto")
    assert set(run_models("hybrid", "ollama", frozen=True)) == {"planner", "synth"}


# ---- the eval ----


def _result(label, correctness, latency):
    values = {key: {} for key, _, _ in METRICS}
    values["correctness"] = correctness
    values["latency_sec"] = latency
    return Result(label, "hybrid", [label], "j", "c", False, "d", "v1", 0.0, 4, values, {})


def test_policies_mix_the_two_runs_by_the_choice():
    full = _result("f", {"a": 1.0, "b": 1.0, "c": 0.0, "d": 0.5}, dict.fromkeys("abcd", 80.0))
    single = _result("s", {"a": 1.0, "b": 0.0, "c": 1.0, "d": 0.5}, dict.fromkeys("abcd", 30.0))
    decisions = {
        q: {"effort": e, "seconds": 1.0}
        for q, e in zip("abcd", ["single", "full", "full", "full"], strict=True)
    }
    arms = {r.label: r for r in effort_eval.policies(full, single, decisions)}
    assert arms["auto"].values["correctness"] == {"a": 1.0, "b": 1.0, "c": 0.0, "d": 0.5}
    assert arms["auto"].values["latency_sec"] == {"a": 31.0, "b": 81.0, "c": 81.0, "d": 81.0}
    assert arms["chance"].values["correctness"] == {"a": 1.0, "b": 0.75, "c": 0.25, "d": 0.5}
    assert arms["best"].values["correctness"] == {"a": 1.0, "b": 1.0, "c": 1.0, "d": 0.5}
    assert arms["best"].values["latency_sec"]["d"] == 30.0  # a tie goes to one search
    assert full.values["latency_sec"]["a"] == 80.0  # the inputs aren't changed


def test_policies_need_a_decision_for_every_question():
    r = _result("f", {"a": 1.0}, {"a": 1.0})
    with pytest.raises(SystemExit, match="no decision for a"):
        effort_eval.policies(r, r, {})


async def test_route_saves_every_choice():
    rows = [{"id": "a", "question": "x?"}, {"id": "b", "question": "y?"}]
    saved = await effort_eval.route(FakeLLM(SINGLE, FULL), rows)
    assert [d["effort"] for d in saved["questions"].values()] == ["single", "full"]
    table = effort_eval.decision_table(saved["questions"], {"a": "definition", "b": "multi_hop"})
    assert "| definition | 1 of 1 |" in table and "| all | 1 of 2 |" in table
