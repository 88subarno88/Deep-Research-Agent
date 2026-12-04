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
    """Accumulates token usage for a single query and enforces the budget."""

    input_tokens: int = 0
    output_tokens: int = 0
    llm_calls: int = 0
    tool_calls: int = 0
    events: list[str] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def cost_usd(self) -> float:
        return (
            self.input_tokens / 1_000_000 * settings.price_in_per_mtok
            + self.output_tokens / 1_000_000 * settings.price_out_per_mtok
        )

    def record_llm(self, resp):
        self.input_tokens += getattr(resp, "input_tokens", 0)
        self.output_tokens += getattr(resp, "output_tokens", 0)
        self.llm_calls += 1
        if self.total_tokens > settings.max_tokens_per_query:
            raise BudgetExceeded(
                f"token budget {settings.max_tokens_per_query} exceeded "
                f"({self.total_tokens})"
            )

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