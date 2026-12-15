"""evals.api_latency: client-side timings and their percentiles."""

from __future__ import annotations

import json

import httpx

from app.api_client import ResearchApi
from evals.api_latency import measure, summary, table

JOB = "11111111-1111-4111-8111-111111111111"
STREAM = (
    'id: 1\nevent: plan_ready\ndata: {"t": 5.0, "subquestions": []}\n\n'
    'id: 2\nevent: report_ready\ndata: {"t": 30.0, "n_sources": 1}\n\n'
)


def handler(request: httpx.Request) -> httpx.Response:
    if request.method == "POST":
        body = json.loads(request.read())
        assert body == {"question": "What is RRF?", "strategy": "rerank", "scope": "web"}
        return httpx.Response(202, json={"id": JOB})
    if request.url.path.endswith("/stream"):
        return httpx.Response(200, text=STREAM)
    return httpx.Response(
        200,
        json={"id": JOB, "status": "done", "error": None, "queued_s": 0.01, "run_s": 30.2},
    )


def test_measure_times_a_question_from_the_client_side():
    api = ResearchApi("http://api.test", transport=httpx.MockTransport(handler))
    row = measure(api, {"id": "q1", "question": "What is RRF?", "type": "definition"}, "rerank")
    assert row["status"] == "done" and row["run_s"] == 30.2
    assert [e["type"] for e in row["events"]] == ["plan_ready", "report_ready"]
    assert [e["t"] for e in row["events"]] == [5.0, 30.0]  # the server's clock, kept
    assert 0 <= row["first_event_s"] <= row["latency_s"]


def test_an_unreachable_api_is_a_failed_row():
    def down(request):
        raise httpx.ConnectError("refused")

    api = ResearchApi("http://api.test", transport=httpx.MockTransport(down))
    row = measure(api, {"id": "q1", "question": "q"}, "hybrid")
    assert row["status"] == "error" and "can't reach" in row["error"]


def test_summary_uses_only_finished_questions():
    rows = [
        {"status": "done", "first_event_s": float(i), "latency_s": 10.0 * i, "queued_s": 0.0,
         "run_s": 10.0 * i}
        for i in range(1, 11)
    ] + [{"status": "failed", "first_event_s": 99.0, "latency_s": 999.0}]  # fmt: skip
    s = summary(rows)
    assert s["questions"] == 11 and s["done"] == 10
    assert s["first_event_s"] == {"p50": 5.5, "p95": 9.5}  # 9.55, rounded as a float
    assert s["latency_s"] == {"p50": 55.0, "p95": 95.5}
    assert "| end-to-end latency | 55.0 | 95.5 |" in table(s)
