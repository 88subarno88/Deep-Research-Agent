"""
Planner agent: query -> sub-questions + dependency graph.

The dependency graph is what lets the orchestrator run independent work in
parallel while still respecting "B needs A first". Output is validated into
pydantic models; a malformed reply falls back to researching the question as
a single step instead of failing the run.
"""

from __future__ import annotations

import logging
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

from src.config import settings
from src.models.llm import JSONParseError, LLMClient
from src.observability import CostTracker

log = logging.getLogger(__name__)

_PROMPT = (Path(__file__).parent / "prompts" / "planner.txt").read_text()


class SubQuestion(BaseModel):
    id: str
    question: str
    depends_on: list[str] = Field(default_factory=list)


class Plan(BaseModel):
    subquestions: list[SubQuestion]


async def plan_query(query: str, llm: LLMClient, cost: CostTracker) -> Plan:
    """Split the question into sub-questions; fall back to the question itself.

    A reply that isn't valid JSON or doesn't match the Plan schema used to fail
    the whole question. Now the run continues with one sub-question, the
    original question, and a warning is logged. Budget errors still propagate.
    """
    system = _PROMPT.replace("{max_subquestions}", str(settings.max_subquestions))
    try:
        data = await llm.generate_json(f"Research question: {query}", system=system, cost=cost)
        plan = Plan.model_validate(data)
    except (JSONParseError, ValidationError) as exc:
        log.warning("planner reply unusable (%s); researching the question as one step", exc)
        return fallback_plan(query)

    # Safety: drop empty questions, cap the count, and drop dangling dependencies.
    plan.subquestions = [sq for sq in plan.subquestions if sq.question.strip()]
    plan.subquestions = plan.subquestions[: settings.max_subquestions]
    if not plan.subquestions:
        log.warning("planner returned no sub-questions; researching the question as one step")
        return fallback_plan(query)
    valid_ids = {sq.id for sq in plan.subquestions}
    for sq in plan.subquestions:
        sq.depends_on = [d for d in sq.depends_on if d in valid_ids and d != sq.id]
    return plan


def fallback_plan(query: str) -> Plan:
    return Plan(subquestions=[SubQuestion(id="q1", question=query)])
