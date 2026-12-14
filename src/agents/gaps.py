"""
Gap finder: what a draft report still doesn't answer, as new sub-questions.

The iterative loop (MAX_ITERATIONS, src/orchestrator.py) researches these and
rewrites the report. An empty list, or a reply that doesn't validate, ends the
loop: a broken gap finder costs the extra depth, never the answer.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, Field

from src.agents.synthesizer import NOT_FOUND, Researched
from src.config import settings
from src.models.llm import LLMClient, StructuredOutputError
from src.observability import BudgetExceeded, CostTracker

log = logging.getLogger(__name__)

_PROMPT = (Path(__file__).parent / "prompts" / "gap_finder.txt").read_text()


class Gap(BaseModel):
    question: str
    reason: str = ""


class Gaps(BaseModel):
    gaps: list[Gap] = Field(default_factory=list)


def _norm(question: str) -> str:
    return " ".join(question.lower().split()).rstrip("?")


def system_prompt(max_gaps: int) -> str:
    return _PROMPT.replace("{max_gaps}", str(max_gaps)).replace("{today}", settings.today_iso())


async def find_gaps(
    query: str,
    report: str,
    researched: Sequence[Researched],
    llm: LLMClient,
    cost: CostTracker,
    max_gaps: int,
) -> list[Gap]:
    """Up to `max_gaps` new sub-questions for what `report` doesn't answer.

    Questions already researched (ignoring case and spacing) are dropped.
    Budget errors propagate; any other failure returns no gaps.
    """
    if max_gaps <= 0:
        return []
    done = "\n".join(f"- {q}" + (f" {NOT_FOUND}" if ok is False else "") for q, ok in researched)
    prompt = (
        f"Original question: {query}\n\n"
        f"Sub-questions researched:\n{done}\n\n"
        f"<draft>\n{report}\n</draft>"
    )
    try:
        reply = await llm.generate_structured(
            prompt, Gaps, system=system_prompt(max_gaps), cost=cost
        )
    except BudgetExceeded:
        raise
    except StructuredOutputError as exc:
        log.warning("gap finder reply unusable (%s); stopping the research loop", exc)
        return []
    except Exception as exc:  # noqa: BLE001 - the draft is still a report
        log.warning("gap finder failed (%r); stopping the research loop", exc)
        return []
    seen = {_norm(q) for q, _ in researched}
    gaps: list[Gap] = []
    for gap in reply.gaps:
        key = _norm(gap.question)
        if key and key not in seen:
            seen.add(key)
            gaps.append(gap)
    return gaps[:max_gaps]
