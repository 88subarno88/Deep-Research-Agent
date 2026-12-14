"""
Observability and cost accounting.

  1. Spans: every stage of a run (plan, search, scrape, chunk, embed, store,
     retrieve, rerank, grade, synthesize) is an OpenTelemetry span. Each run is
     its own trace, and its spans are kept in memory until the run collects
     them, so the run outputs carry a time per stage and a trace id.
  2. Token and dollar accounting per query, with a budget that stops the run.

Exporting the spans is optional: with LANGFUSE_PUBLIC_KEY and
LANGFUSE_SECRET_KEY set they go to Langfuse's OTLP endpoint, and with
OTEL_EXPORTER_OTLP_TRACES_ENDPOINT (or OTEL_EXPORTER_OTLP_ENDPOINT) to any
OpenTelemetry collector. Both need the `obs` extra (the OTLP/HTTP exporter).
"""

from __future__ import annotations

import base64
import functools
import logging
import os
import threading
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

from opentelemetry.context import Context
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace import Span

from src.config import settings
from src.models.pricing import call_cost_usd

logger = logging.getLogger(__name__)

# The stages a run's time is split into. Other spans (run, worker) group them.
STAGES = (
    "plan",
    "rewrite",
    "search",
    "scrape",
    "chunk",
    "embed",
    "store",
    "retrieve",
    "rerank",
    "grade",
    "synthesize",
    "verify",
)


class RunSpans(SpanProcessor):
    """Keeps the finished spans of watched traces until their run takes them.
    Spans of other traces (a retriever used on its own, say) aren't kept."""

    def __init__(self) -> None:
        self._spans: dict[int, list[ReadableSpan]] = {}
        self._lock = threading.Lock()

    def watch(self, trace_id: int) -> None:
        with self._lock:
            self._spans.setdefault(trace_id, [])

    def on_end(self, span: ReadableSpan) -> None:
        with self._lock:
            kept = self._spans.get(span.context.trace_id)
            if kept is not None:
                kept.append(span)

    def pop(self, trace_id: int) -> list[ReadableSpan]:
        with self._lock:
            return self._spans.pop(trace_id, [])

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


SERVICE = "deep-research-agent"
run_spans = RunSpans()
_provider: TracerProvider | None = None


def export_target() -> tuple[str | None, dict | None] | None:
    """Where spans go: (endpoint, headers) for Langfuse, (None, None) to let the
    exporter read the OTEL_EXPORTER_OTLP_* variables, or None for nowhere."""
    if settings.langfuse_public_key and settings.langfuse_secret_key:
        token = base64.b64encode(
            f"{settings.langfuse_public_key}:{settings.langfuse_secret_key}".encode()
        ).decode()
        endpoint = settings.langfuse_host.rstrip("/") + "/api/public/otel/v1/traces"
        return endpoint, {"Authorization": f"Basic {token}", "x-langfuse-ingestion-version": "4"}
    if os.environ.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT") or os.environ.get(
        "OTEL_EXPORTER_OTLP_ENDPOINT"
    ):
        return None, None
    return None


def _exporter():
    target = export_target()
    if target is None:
        return None
    try:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    except ImportError:
        logger.warning("span export is configured but the `obs` extra isn't installed")
        return None
    endpoint, headers = target
    return OTLPSpanExporter(endpoint=endpoint, headers=headers)


def tracer():
    """This app's tracer. Its provider is its own, not the global one, so
    nothing else in the process changes where these spans go."""
    global _provider
    if _provider is None:
        _provider = TracerProvider(resource=Resource.create({"service.name": SERVICE}))
        _provider.add_span_processor(run_spans)
        exporter = _exporter()
        if exporter is not None:
            _provider.add_span_processor(BatchSpanProcessor(exporter))
    return _provider.get_tracer(SERVICE)


def _attributes(attributes: dict) -> dict:
    """OpenTelemetry takes str, bool, int and float values; drop None, stringify the rest."""
    return {
        k: v if isinstance(v, str | bool | int | float) else str(v)
        for k, v in attributes.items()
        if v is not None
    }


@contextmanager
def span(name: str, **attributes) -> Iterator[Span]:
    """A span around a block, a child of the current one (contextvars carry it
    across awaits and into tasks)."""
    with tracer().start_as_current_span(name, attributes=_attributes(attributes)) as s:
        yield s


@contextmanager
def root_span(name: str, **attributes) -> Iterator[Span]:
    """A span that starts a new trace, whatever span is current."""
    with tracer().start_as_current_span(
        name, context=Context(), attributes=_attributes(attributes)
    ) as s:
        yield s


def traced(name: str, **attributes):
    """Decorator: run a coroutine inside a span."""

    def decorator(fn):
        @functools.wraps(fn)
        async def wrapper(*args, **kwargs):
            with span(name, **attributes):
                return await fn(*args, **kwargs)

        return wrapper

    return decorator


def _union_seconds(intervals: list[tuple[int, int]]) -> float:
    """How long at least one of the intervals (in ns) was open."""
    total, end = 0, None
    for s, e in sorted(intervals):
        if end is None or s > end:
            total += e - s
            end = e
        elif e > end:
            total += e - end
            end = e
    return total / 1e9


def stage_timings(spans: list[ReadableSpan]) -> dict[str, dict]:
    """Per stage: `wall_s`, the time at least one span of it was running (what
    making it concurrent shortens), `busy_s`, the sum of its spans, and `count`."""
    by_stage: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for s in spans:
        if s.name in STAGES and s.start_time is not None and s.end_time is not None:
            by_stage[s.name].append((s.start_time, s.end_time))
    return {
        stage: {
            "wall_s": round(_union_seconds(intervals), 3),
            "busy_s": round(sum(e - s for s, e in intervals) / 1e9, 3),
            "count": len(intervals),
        }
        for stage in STAGES
        if (intervals := by_stage.get(stage))
    }


def trace_id_hex(s: Span) -> str:
    return f"{s.get_span_context().trace_id:032x}"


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
