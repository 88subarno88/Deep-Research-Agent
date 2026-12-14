"""
How much research a question needs: one search, or the full pipeline.

With RESEARCH_EFFORT=auto, one short LLM call reads the question before the
planner does. "single" researches the question itself as one sub-question and
skips the planner; "full" plans as usual. Whether memory can answer instead of
the web isn't decided here: nobody can tell from the question what memory
holds, so the worker looks and has the passages graded (src/agents/worker.py).

Any failure means "full": a broken classifier costs time, never depth.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from src.config import settings
from src.models.llm import LLMClient
from src.observability import BudgetExceeded, CostTracker

log = logging.getLogger(__name__)

PROMPT = (Path(__file__).parent / "prompts" / "effort.txt").read_text()

Effort = Literal["single", "full"]


class EffortChoice(BaseModel):
    reason: str = ""  # first, so the model says why before it chooses
    effort: Effort


async def choose_effort(query: str, llm: LLMClient, cost: CostTracker) -> EffortChoice:
    """One search or the full pipeline. Budget errors propagate."""
    try:
        return await llm.generate_structured(
            f"Question: {query}",
            EffortChoice,
            system=PROMPT.replace("{today}", settings.today_iso()),
            cost=cost,
            temperature=0.0,
        )
    except BudgetExceeded:
        raise
    except Exception as exc:  # noqa: BLE001 - the full pipeline is the safe choice
        log.warning("effort classifier failed (%r); doing the full research", exc)
        return EffortChoice(reason="classifier failed", effort="full")
