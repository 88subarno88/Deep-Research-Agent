"""Orchestrator: dependency waves, failure isolation and the token budget."""

from __future__ import annotations

import asyncio

import pytest

from src import orchestrator as orchestrator_module
from src.agents.worker import WorkerResult
from src.memory.store import Retrieved
from src.observability import BudgetExceeded
from src.orchestrator import Orchestrator
from tests.fakes import FakeLLM


class ScriptedWorker:
    """Replaces Worker. `behaviour` maps a question to "ok", "fail", "budget"
    or "slow"; every start and finish is logged in `events`."""

    behaviour: dict[str, str] = {}
    events: list[str] = []

    def __init__(self, *args, **kwargs):
        pass

    async def run(self, question: str) -> WorkerResult:
        mode = self.behaviour.get(question, "ok")
        self.events.append(f"start {question}")
        await asyncio.sleep(0.05 if mode == "slow" else 0.01)
        if mode == "fail":
            raise RuntimeError(f"{question} broke")
        if mode == "budget":
            raise BudgetExceeded("token budget 10 exceeded (11)")
        if mode == "slow":
            await asyncio.sleep(1)
        self.events.append(f"end {question}")
        chunk = Retrieved(
            sum(map(ord, question)),
            f"Context for {question}.",
            f"https://{question}.example",
            question,
            1.0,
        )
        return WorkerResult(question, [chunk])


@pytest.fixture
def scripted(monkeypatch):
    ScriptedWorker.behaviour = {}
    ScriptedWorker.events = []
    monkeypatch.setattr(orchestrator_module, "Worker", ScriptedWorker)
    return ScriptedWorker


def _plan(*subquestions):
    return {
        "subquestions": [
            {"id": sid, "question": sid, "depends_on": deps} for sid, deps in subquestions
        ]
    }


def _orchestrator(plan, fake_store, fake_embedder, report="Report citing [1]."):
    llm = FakeLLM(plan, report)
    return Orchestrator(fake_store, retrieval_strategy="hybrid", embedder=fake_embedder, llm=llm)


async def test_dependency_waves_run_in_order(scripted, fake_store, fake_embedder):
    plan = _plan(("a", []), ("b", ["a"]), ("c", []), ("d", ["b", "c"]))
    result = await _orchestrator(plan, fake_store, fake_embedder).run("question")

    events = scripted.events
    # a and c are independent: both start before either finishes.
    assert events[:2] == ["start a", "start c"]
    # b waits for a; d waits for b and c.
    assert events.index("start b") > events.index("end a")
    assert events.index("start d") > max(events.index("end b"), events.index("end c"))
    assert [wr.sub_question for wr in result.worker_results] == ["a", "b", "c", "d"]
    assert result.error is None


async def test_a_failing_worker_does_not_sink_the_report(scripted, fake_store, fake_embedder):
    scripted.behaviour = {"b": "fail"}
    plan = _plan(("a", []), ("b", []), ("c", ["b"]))
    result = await _orchestrator(plan, fake_store, fake_embedder).run("question")

    assert result.error is None
    assert result.report.text == "Report citing [1]."
    failed = result.worker_results[1]
    assert failed.chunks == [] and "worker failed: RuntimeError('b broke')" in failed.notes
    # c depended on the failed b and still ran.
    assert [len(wr.chunks) for wr in result.worker_results] == [1, 0, 1]


async def test_budget_exceeded_stops_the_run_and_cancels_siblings(
    scripted, fake_store, fake_embedder
):
    scripted.behaviour = {"a": "budget", "b": "slow"}
    plan = _plan(("a", []), ("b", []), ("c", ["a"]))
    result = await _orchestrator(plan, fake_store, fake_embedder).run("question")

    assert result.error == "token budget 10 exceeded (11)"
    assert result.report.text.startswith("Stopped:")
    assert "end b" not in scripted.events  # cancelled, not left running
    assert "start c" not in scripted.events  # the next wave never starts
    assert [sq.id for sq in result.plan.subquestions] == ["a", "b", "c"]  # plan kept


async def test_a_dependency_cycle_still_runs_everything(scripted, fake_store, fake_embedder):
    plan = _plan(("a", ["b"]), ("b", ["a"]))
    result = await _orchestrator(plan, fake_store, fake_embedder).run("question")
    assert sorted(e for e in scripted.events if e.startswith("end")) == ["end a", "end b"]
    assert result.error is None
