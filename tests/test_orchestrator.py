"""Orchestrator: dependency waves, failure isolation and the token budget."""

from __future__ import annotations

import asyncio

import pytest

from evals.generate import output_row
from src import orchestrator as orchestrator_module
from src.agents.planner import Plan
from src.agents.worker import WorkerResult
from src.config import settings
from src.memory.retrieval import Retriever
from src.memory.store import Retrieved
from src.observability import BudgetExceeded
from src.orchestrator import Orchestrator
from tests.fakes import FakeLLM


class ScriptedWorker:
    """Replaces Worker. `behaviour` maps a question to "ok", "fail", "budget"
    or "slow"; every start and finish is logged in `events`."""

    behaviour: dict[str, str] = {}
    events: list[str] = []
    priors: dict[str, list[str]] = {}  # question -> its prerequisites' questions

    def __init__(self, *args, **kwargs):
        pass

    async def run(self, question: str, prior=()) -> WorkerResult:
        self.priors[question] = [p.sub_question for p in prior]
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
    ScriptedWorker.priors = {}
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


async def test_dependents_get_their_prerequisites_results(scripted, fake_store, fake_embedder):
    plan = _plan(("a", []), ("b", ["a"]), ("c", []), ("d", ["b", "c"]))
    await _orchestrator(plan, fake_store, fake_embedder).run("question")
    assert scripted.priors == {"a": [], "c": [], "b": ["a"], "d": ["b", "c"]}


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
    # The loss is recorded: `error` stays None, so the row has to say it.
    assert [wr.failed for wr in result.worker_results] == [False, True, False]
    row = output_row({"id": "q1", "question": "question"}, result, 1.0, None)
    assert row["failed_workers"] == 1 and row["workers"][1]["failed"]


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


# ---- strategies ----


def test_the_defaults_check_claims_with_hybrid():
    # The claim check raised faithfulness (README); conftest turns it off for
    # the tests. rerank doesn't fit beside it on a 6 GB GPU.
    from src.config import Settings

    assert Settings.model_fields["default_strategy"].default == "hybrid"
    assert Settings.model_fields["verify_claims"].default is True


def test_the_default_strategy_is_a_setting(fake_store, fake_embedder, monkeypatch):
    monkeypatch.setattr(settings, "default_strategy", "dense_only")
    orch = Orchestrator(fake_store, embedder=fake_embedder, llm=FakeLLM("x"))
    assert orch.strategy == "dense_only"


@pytest.mark.parametrize("name", ["baseline", "bm25", "", "Hybrid"])
def test_unknown_strategies_are_rejected(name, fake_store, fake_embedder):
    # Regression: run_eval accepted "baseline", which Retriever ran as rerank.
    with pytest.raises(ValueError, match="unknown strategy"):
        Orchestrator(fake_store, retrieval_strategy=name, embedder=fake_embedder, llm=FakeLLM("x"))


async def test_retriever_rejects_unknown_strategies(fake_store, fake_embedder):
    with pytest.raises(ValueError, match="unknown retrieval strategy"):
        await Retriever(fake_store, fake_embedder).retrieve("q", strategy="baseline")


class UntouchableStore:
    """Fails the test if the closed-book path touches memory."""

    def __getattr__(self, name):
        raise AssertionError(f"closed_book must not use the store (called {name})")


async def test_closed_book_answers_with_one_call_and_no_retrieval(scripted):
    llm = FakeLLM("RRF sums reciprocal ranks.")
    orch = Orchestrator(UntouchableStore(), retrieval_strategy="closed_book", llm=llm)
    assert orch.embedder is None  # the embedding model is never loaded
    await orch.setup()  # no migrations, no model check

    result = await orch.run("What is RRF?")

    assert result.strategy == "closed_book"
    assert result.report.text == "RRF sums reciprocal ranks." and result.report.sources == []
    assert result.plan.subquestions == [] and result.worker_results == []
    assert scripted.events == []  # no workers
    assert len(llm.calls) == 1
    assert llm.calls[0]["prompt"] == "What is RRF?"
    assert "own knowledge" in llm.calls[0]["system"]
    assert result.cost["llm_calls"] == 1 and result.cost["cost_usd"] == 0.0


# ---- frozen plans ----


async def test_saved_plans_skip_the_planner(scripted, fake_store, fake_embedder):
    saved = Plan.model_validate(_plan(("a", []), ("b", ["a"])))
    llm = FakeLLM("Report citing [1].")  # only the synthesizer may call it
    orch = Orchestrator(
        fake_store,
        embedder=fake_embedder,
        llm=llm,
        mode="frozen",
        plans={"question": saved},
    )

    result = await orch.run("question")

    assert [sq.id for sq in result.plan.subquestions] == ["a", "b"]
    assert len(llm.calls) == 1 and "Research question" not in llm.calls[0]["prompt"]
    assert result.plan is not saved  # the saved plan isn't shared and mutated
    with pytest.raises(KeyError, match="no saved plan"):
        await orch.run("another question")


def test_unknown_modes_are_rejected(fake_store, fake_embedder):
    with pytest.raises(ValueError, match="unknown mode"):
        Orchestrator(fake_store, embedder=fake_embedder, llm=FakeLLM("x"), mode="offline")


# ---- progress events ----


async def test_progress_events_arrive_in_pipeline_order(scripted, fake_store, fake_embedder):
    scripted.behaviour = {"b": "fail"}
    plan = _plan(("a", []), ("b", ["a"]), ("c", []))
    events = []
    result = await _orchestrator(plan, fake_store, fake_embedder).run("question", events.append)

    types = [e.type for e in events]
    assert types == ["plan_ready"] + ["worker_done"] * 3 + ["synthesis_started", "report_ready"]
    assert [sq["id"] for sq in events[0].data["subquestions"]] == ["a", "b", "c"]
    assert events[0].data["subquestions"][1]["depends_on"] == ["a"]
    done = [e.data for e in events if e.type == "worker_done"]
    assert [d["done"] for d in done] == [1, 2, 3] and {d["total"] for d in done} == {3}
    assert done[-1]["id"] == "b" and done[-1]["failed"]  # b waited for a, then broke
    assert events[-2].data == {"n_chunks": 2}
    assert events[-1].data == {"n_sources": len(result.report.sources)}
    assert [e.t for e in events] == sorted(e.t for e in events)


async def test_async_handlers_are_awaited(scripted, fake_store, fake_embedder):
    seen = []

    async def handler(event):
        await asyncio.sleep(0)
        seen.append(event.type)

    await _orchestrator(_plan(("a", [])), fake_store, fake_embedder).run("question", handler)
    assert seen == ["plan_ready", "worker_done", "synthesis_started", "report_ready"]


async def test_a_broken_handler_does_not_break_the_run(scripted, fake_store, fake_embedder):
    def handler(event):
        raise RuntimeError("listener gone")

    orch = _orchestrator(_plan(("a", [])), fake_store, fake_embedder)
    result = await orch.run("question", handler)
    assert result.error is None and result.report.text == "Report citing [1]."


async def test_a_budget_stop_ends_with_an_error_event(scripted, fake_store, fake_embedder):
    scripted.behaviour = {"a": "budget"}
    events = []
    orch = _orchestrator(_plan(("a", []), ("b", [])), fake_store, fake_embedder)
    await orch.run("question", events.append)
    assert events[-1].type == "error"
    assert events[-1].data == {"message": "token budget 10 exceeded (11)"}
    assert "report_ready" not in [e.type for e in events]


async def test_a_crash_sends_an_error_event_and_still_raises(
    scripted, fake_store, fake_embedder, monkeypatch
):
    async def broken_planner(*args, **kwargs):
        raise RuntimeError("planner down")

    monkeypatch.setattr(orchestrator_module, "plan_query", broken_planner)
    events = []
    with pytest.raises(RuntimeError, match="planner down"):
        await _orchestrator(_plan(), fake_store, fake_embedder).run("question", events.append)
    assert [(e.type, e.data) for e in events] == [("error", {"message": "planner down"})]


async def test_closed_book_events(scripted):
    events = []
    orch = Orchestrator(UntouchableStore(), retrieval_strategy="closed_book", llm=FakeLLM("x"))
    await orch.run("What is RRF?", events.append)
    assert [e.type for e in events] == ["synthesis_started", "report_ready"]
