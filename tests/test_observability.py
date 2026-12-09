"""Spans: per-stage timings of a run, one trace per run, optional OTLP export."""

from __future__ import annotations

import asyncio
import base64

from src import observability as obs
from src.orchestrator import Orchestrator
from tests.fakes import FakeLLM


def test_union_counts_overlapping_time_once():
    s = 1_000_000_000  # one second in ns
    assert obs._union_seconds([(0, 2 * s), (1 * s, 3 * s), (5 * s, 6 * s)]) == 4.0
    assert obs._union_seconds([(0, 4 * s), (1 * s, 2 * s)]) == 4.0  # nested
    assert obs._union_seconds([]) == 0.0


class _Span:
    def __init__(self, name, start, end):
        self.name, self.start_time, self.end_time = name, start, end


def test_stage_timings_sum_and_union_per_stage():
    s = 1_000_000_000
    spans = [
        _Span("search", 0, 2 * s),
        _Span("search", 0, 2 * s),  # two sources in parallel
        _Span("embed", 2 * s, 3 * s),
        _Span("worker", 0, 3 * s),  # a grouping span, not a stage
    ]
    timings = obs.stage_timings(spans)
    assert timings["search"] == {"wall_s": 2.0, "busy_s": 4.0, "count": 2}
    assert timings["embed"]["wall_s"] == 1.0
    assert "worker" not in timings


def _plan(*questions):
    return {"subquestions": [{"id": f"s{i}", "question": q, "depends_on": []}
                             for i, q in enumerate(questions)]}  # fmt: skip


async def test_a_run_reports_its_own_trace_and_stage_times(fake_store, fake_embedder):
    llm = FakeLLM(_plan("What is RRF?", "Who made BM25?"), "Report [1].")
    orch = Orchestrator(fake_store, embedder=fake_embedder, llm=llm, mode="frozen")
    result = await orch.run("What is RRF?")
    assert len(result.trace_id) == 32
    assert set(result.timings) == {"plan", "embed", "retrieve", "synthesize"}
    assert result.timings["retrieve"]["count"] == 2  # one per sub-question
    assert int(result.trace_id, 16) not in obs.run_spans._spans  # collected, nothing left


def test_spans_outside_a_run_are_not_kept():
    with obs.span("retrieve") as s:
        pass
    assert s.get_span_context().trace_id not in obs.run_spans._spans


async def test_concurrent_runs_keep_their_spans_apart(fake_store, fake_embedder):
    def orch():
        llm = FakeLLM(_plan("a", "b", "c"), "Report.")
        return Orchestrator(fake_store, embedder=fake_embedder, llm=llm, mode="frozen")

    with obs.span("an unrelated outer span"):  # runs start their own traces anyway
        one, two = await asyncio.gather(orch().run("q1"), orch().run("q2"))
    assert one.trace_id != two.trace_id
    assert one.timings["retrieve"]["count"] == two.timings["retrieve"]["count"] == 3


def test_no_export_without_configuration(monkeypatch):
    monkeypatch.setattr(obs.settings, "langfuse_public_key", "")
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", raising=False)
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    assert obs.export_target() is None
    assert obs._exporter() is None
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://collector:4318")
    assert obs.export_target() == (None, None)  # the exporter reads the variables


def test_langfuse_keys_export_to_its_otlp_endpoint(monkeypatch):
    monkeypatch.setattr(obs.settings, "langfuse_public_key", "pk-lf-1")
    monkeypatch.setattr(obs.settings, "langfuse_secret_key", "sk-lf-2")
    monkeypatch.setattr(obs.settings, "langfuse_host", "https://cloud.langfuse.com/")
    endpoint, headers = obs.export_target()
    assert endpoint == "https://cloud.langfuse.com/api/public/otel/v1/traces"
    token = base64.b64encode(b"pk-lf-1:sk-lf-2").decode()
    assert headers["Authorization"] == f"Basic {token}"
    assert headers["x-langfuse-ingestion-version"] == "4"


# ---- the timing table ----


def test_timing_summary_and_table():
    from evals import timing

    rows = [
        {"latency_sec": 10.0, "timings": {"search": {"wall_s": 4.0}, "embed": {"wall_s": 2.0}}},
        {"latency_sec": 20.0, "timings": {"search": {"wall_s": 6.0}}},
        {"latency_sec": 99.0, "error": "boom", "timings": {}},
    ]
    rows[0]["cost"] = {"cost_usd": 0.02, "total_tokens": 3000}
    rows[1]["cost"] = {"cost_usd": 0.0, "total_tokens": 1000}
    rows[1]["failed_workers"] = 2
    rows[0]["workers"] = [
        {"notes": ["Tavily failed: Wikipedia and arXiv only", "arXiv search timed out"]},
        {"notes": ["arXiv search failed", "corrective retry -> 'x'"]},
    ]
    s = timing.summary(rows)
    assert (s["cost_usd"], s["tokens"]) == (0.01, 2000)
    assert (s["questions"], s["errors"], s["p50"]) == (2, 1, 15.0)
    assert s["stages"]["search"] == {"median": 5.0, "mean": 5.0}
    assert s["stages"]["embed"]["median"] == 1.0  # a question without it counts 0
    text = timing.table({"before": s, "after": s})
    assert "| search | 5.0 / 5.0 | 5.0 / 5.0 |" in text
    assert "| **latency p50** | 15.0 | 15.0 |" in text
    assert "| failed sub-questions | 2 | 2 |" in text
    assert s["source_failures"] == {"Tavily": 1, "Wikipedia": 0, "arXiv": 2}
    assert "| searches with no results: Tavily / Wikipedia / arXiv | 1 / 0 / 2 |" in text


def test_timed_runs_lists_only_runs_with_timings(tmp_path):
    import json

    from evals import timing

    for run_id, timings in [("20261201-a", None), ("20261202-b", {"plan": {"wall_s": 1.0}}),
                            ("20261203-c", {"plan": {"wall_s": 2.0}})]:  # fmt: skip
        (tmp_path / run_id).mkdir()
        row = {"id": "q1", "latency_sec": 1.0} | ({"timings": timings} if timings else {})
        (tmp_path / run_id / "outputs.jsonl").write_text(json.dumps(row) + "\n")
    assert timing.timed_runs(tmp_path) == ["20261203-c", "20261202-b"]
    assert timing.timed_runs(tmp_path / "missing") == []
