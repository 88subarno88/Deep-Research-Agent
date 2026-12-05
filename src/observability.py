"""
Observability and cost accounting.

  1. A timing trace of every step (planner, each worker, synthesizer).
  2. Token and dollar accounting per query, with a budget that stops the run.

Langfuse is optional: without keys, @trace only logs step timings, and
CostTracker still reports token and cost totals.
"""

from __future__ import annotations

import functools
import logging
import time
from dataclasses import dataclass, field

from src.config import settings
from src.models.pricing import call_cost_usd

logger = logging.getLogger(__name__)

# --- Optional Langfuse ---
_langfuse = None
if settings.langfuse_public_key and settings.langfuse_secret_key:
    try:
        from langfuse import Langfuse

        _langfuse = Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_host,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Langfuse disabled: %s", exc)


class BudgetExceeded(Exception):
    pass


@dataclass
class CostTracker:
    """Token usage and cost of one query (or one judge run), with a token budget.

    Every LLM call must go through record_llm, including JSON calls
    (LLMClient.generate_json records them when given the tracker). Cost is
    priced per call from the model that answered (src/models/pricing.py), so a
    run that mixes local and cloud models is priced correctly.

    max_tokens=None disables the budget (used for the eval judge).
    """

    max_tokens: int | None = field(default_factory=lambda: settings.max_tokens_per_query)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    llm_calls: int = 0
    unpriced_calls: int = 0  # cloud calls to a model with no known price
    json_failures: int = 0  # JSON-mode replies that couldn't be parsed
    tool_calls: int = 0
    events: list[str] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def record_llm(self, resp):
        self.input_tokens += resp.input_tokens
        self.output_tokens += resp.output_tokens
        self.llm_calls += 1
        cost = call_cost_usd(resp.provider, resp.model, resp.input_tokens, resp.output_tokens)
        if cost is None:
            self.unpriced_calls += 1
        else:
            self.cost_usd += cost
        if self.max_tokens is not None and self.total_tokens > self.max_tokens:
            raise BudgetExceeded(f"token budget {self.max_tokens} exceeded ({self.total_tokens})")

    def record_tool(self, name: str):
        self.tool_calls += 1
        self.events.append(name)

    def summary(self) -> dict:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "llm_calls": self.llm_calls,
            "tool_calls": self.tool_calls,
            "cost_usd": round(self.cost_usd, 6),
            "unpriced_calls": self.unpriced_calls,
            "json_failures": self.json_failures,
        }


def trace(name: str):
    """Decorator that times a coroutine and (optionally) logs a Langfuse span."""

    def decorator(fn):
        @functools.wraps(fn)
        async def wrapper(*args, **kwargs):
            t0 = time.perf_counter()
            span = None
            if _langfuse:
                try:
                    span = _langfuse.span(name=name)
                except Exception:  # noqa: BLE001
                    span = None
            try:
                result = await fn(*args, **kwargs)
                return result
            finally:
                dt = (time.perf_counter() - t0) * 1000
                logger.info("%s took %.0f ms", name, dt)
                if span:
                    try:
                        span.end()
                    except Exception:  # noqa: BLE001
                        pass

        return wrapper

    return decorator
