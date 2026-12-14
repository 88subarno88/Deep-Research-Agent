"""Planner: parsing the plan and falling back when the reply is unusable."""

from __future__ import annotations

import json

import pytest

from src.agents.planner import plan_query
from src.config import settings
from src.observability import BudgetExceeded, CostTracker
from tests.fakes import FakeLLM

QUESTION = "How does hybrid search work?"
GOOD = {
    "subquestions": [
        {"id": "q1", "question": "What is BM25?", "depends_on": []},
        {"id": "q2", "question": "How is it fused with dense search?", "depends_on": ["q1"]},
    ]
}


def _questions(plan):
    return [(sq.id, sq.question, sq.depends_on) for sq in plan.subquestions]


async def test_valid_json():
    plan = await plan_query(QUESTION, FakeLLM(GOOD), CostTracker())
    assert _questions(plan) == [
        ("q1", "What is BM25?", []),
        ("q2", "How is it fused with dense search?", ["q1"]),
    ]


@pytest.mark.parametrize(
    "reply",
    [
        "Sorry, I can't help with that.",  # not JSON
        "```json\n" + json.dumps(GOOD) + "\n```",  # the provider ignored the schema
        '{"subquestions": "q1"}',  # wrong shape
        '{"steps": []}',  # missing key
        '{"subquestions": [{"id": "q1"}]}',  # missing question
        '{"subquestions": []}',  # empty plan
        '{"subquestions": [{"id": "q1", "question": "  "}]}',  # blank question
    ],
)
async def test_unusable_replies_fall_back_to_the_question(reply, caplog):
    cost = CostTracker()
    plan = await plan_query(QUESTION, FakeLLM(reply), cost)
    assert _questions(plan) == [("q1", QUESTION, [])]
    assert cost.llm_calls == 1  # the failed call still counts
    assert "researching the question as one step" in caplog.text


async def test_caps_count_and_drops_bad_dependencies(monkeypatch):
    monkeypatch.setattr(settings, "max_subquestions", 2)
    reply = {
        "subquestions": [
            {"id": "q1", "question": "a", "depends_on": ["q1", "q9"]},
            {"id": "q2", "question": "b", "depends_on": ["q1", "q3"]},
            {"id": "q3", "question": "c", "depends_on": []},
        ]
    }
    plan = await plan_query(QUESTION, FakeLLM(reply), CostTracker())
    assert _questions(plan) == [("q1", "a", []), ("q2", "b", ["q1"])]


async def test_budget_errors_are_not_swallowed():
    with pytest.raises(BudgetExceeded):
        await plan_query(QUESTION, FakeLLM(GOOD), CostTracker(max_tokens=1))


async def test_the_prompt_gives_the_limit_and_the_date(monkeypatch):
    # Regression: the prompt asked for "3 to 6" sub-questions whatever
    # MAX_SUBQUESTIONS was, and no agent was told the date.
    monkeypatch.setattr(settings, "max_subquestions", 4)
    monkeypatch.setattr(settings, "today", "2026-01-02")
    llm = FakeLLM(GOOD)
    await plan_query(QUESTION, llm, CostTracker())
    system = llm.calls[0]["system"]
    assert "at most 4" in system and "2026-01-02" in system
    assert "{" + "max_subquestions}" not in system and "3 to 6" not in system
