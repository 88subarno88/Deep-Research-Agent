"""The research loop: the gap finder, and the orchestrator's iterations."""

from __future__ import annotations

import pytest

from evals.generate import arm_name, arm_tags, output_row
from src.agents.gaps import find_gaps
from src.agents.synthesizer import NOT_FOUND
from src.config import settings
from src.observability import BudgetExceeded, CostTracker
from tests.fakes import FakeLLM
from tests.test_orchestrator import _orchestrator, _plan, scripted  # noqa: F401 - a fixture

# The orchestrator tests run on ScriptedWorker, which never touches the web.
pytestmark = pytest.mark.usefixtures("scripted")


def _gaps(*questions: str) -> dict:
    return {"gaps": [{"question": q, "reason": "missing"} for q in questions]}


# ---- the gap finder ----


async def test_gaps_skip_what_was_researched_and_are_capped():
    llm = FakeLLM(_gaps("What is BM25?", "  what is bm25 ", "Who made BM25?", "Is it fast?"))
    gaps = await find_gaps("q", "draft", [("What is BM25", True)], llm, CostTracker(), max_gaps=1)
    assert [g.question for g in gaps] == ["Who made BM25?"]


async def test_the_prompt_marks_thin_sub_questions_and_fences_the_draft(monkeypatch):
    monkeypatch.setattr(settings, "today", "2026-01-02")
    llm = FakeLLM(_gaps())
    await find_gaps(
        "Q?", "The draft.", [("a?", True), ("b?", False)], llm, CostTracker(), max_gaps=2
    )
    call = llm.calls[0]
    assert f"- b? {NOT_FOUND}" in call["prompt"] and "- a?\n" in call["prompt"]
    assert "<draft>\nThe draft.\n</draft>" in call["prompt"]
    assert "At most 2" in call["system"] and "2026-01-02" in call["system"]


@pytest.mark.parametrize("reply", ["not json", RuntimeError("server down")])
async def test_a_broken_gap_finder_ends_the_loop_quietly(reply, caplog):
    assert await find_gaps("q", "d", [], FakeLLM(reply), CostTracker(), max_gaps=3) == []
    assert "stopping the research loop" in caplog.text


async def test_gap_finder_budget_errors_propagate():
    with pytest.raises(BudgetExceeded):
        await find_gaps("q", "d", [], FakeLLM(_gaps("x?")), CostTracker(max_tokens=1), 3)


async def test_no_room_means_no_call():
    llm = FakeLLM(_gaps("x?"))
    assert await find_gaps("q", "d", [], llm, CostTracker(), max_gaps=0) == []
    assert llm.calls == []


# ---- the loop ----


def _looping(fake_store, fake_embedder, *replies):
    orch = _orchestrator(_plan(("a", []), ("b", [])), fake_store, fake_embedder)
    orch.models.planner.replies = [_plan(("a", []), ("b", [])), *replies]
    return orch


async def test_one_iteration_is_the_old_pipeline(fake_store, fake_embedder):
    orch = _orchestrator(
        _plan(
            ("a", []),
        ),
        fake_store,
        fake_embedder,
    )
    result = await orch.run("question")
    assert result.iterations == 1 and result.drafts == []
    assert len(orch.models.planner.calls) == 2  # plan and report: no gap finder


async def test_gaps_are_researched_and_the_report_rewritten(
    fake_store,
    fake_embedder,
    monkeypatch,  # noqa: F811
):
    monkeypatch.setattr(settings, "max_iterations", 3)
    events = []
    orch = _looping(
        fake_store, fake_embedder, "Draft [1].", _gaps("c?", "a"), "Final [1].", _gaps()
    )

    result = await orch.run("question", on_event=lambda e: events.append(e))

    assert [sq.id for sq in result.plan.subquestions] == ["a", "b", "i2q1"]  # "a" was done
    assert [wr.sub_question for wr in result.worker_results] == ["a", "b", "c?"]
    assert result.report.text == "Final [1]." and result.iterations == 2
    [draft] = result.drafts
    assert (draft.iteration, draft.report.text, draft.subquestions) == (1, "Draft [1].", 2)
    types = [e.type for e in events]
    assert types == [
        "plan_ready",
        "worker_done",
        "worker_done",
        "synthesis_started",
        "gaps_found",
        "worker_done",
        "synthesis_started",
        "report_ready",
    ]
    gaps = events[4].data
    assert gaps["iteration"] == 2 and gaps["subquestions"][0]["question"] == "c?"

    row = output_row({"id": "q1", "question": "question"}, result, 1.0, None)
    assert row["iterations"] == 2 and row["answer"] == "Final [1]."
    assert [d["answer"] for d in row["drafts"]] == ["Draft [1]."]
    assert row["drafts"][0]["sources"][0]["url"] == "https://a.example"


async def test_the_loop_stops_at_max_iterations(
    fake_store,
    fake_embedder,
    monkeypatch,  # noqa: F811
):
    monkeypatch.setattr(settings, "max_iterations", 2)
    orch = _looping(fake_store, fake_embedder, "Draft.", _gaps("c?"), "Final.", _gaps("d?"))
    result = await orch.run("question")
    assert result.iterations == 2 and result.report.text == "Final."
    assert len(orch.models.planner.calls) == 4  # no gap finder after the last report


async def test_the_loop_stops_at_max_total_subquestions(
    fake_store,
    fake_embedder,
    monkeypatch,  # noqa: F811
):
    monkeypatch.setattr(settings, "max_iterations", 5)
    monkeypatch.setattr(settings, "max_total_subquestions", 3)
    replies = ("Draft.", _gaps("c?", "d?"), "Final.", _gaps("e?"))
    result = await _looping(fake_store, fake_embedder, *replies).run("question")
    assert [sq.question for sq in result.plan.subquestions] == ["a", "b", "c?"]
    assert result.iterations == 2  # no room for a third


def test_runs_with_the_loop_are_their_own_arm(monkeypatch):
    assert arm_tags({"max_iterations": 1}) == [] and arm_tags({}) == []
    monkeypatch.setattr(settings, "max_iterations", 3)
    assert arm_name("hybrid").endswith("+iter3")
