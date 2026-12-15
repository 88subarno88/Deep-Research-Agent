"""The Streamlit app, rendered headless, with a fake research API."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

pytest.importorskip("reportlab")
AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

APP = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"

JOB = "11111111-1111-4111-8111-111111111111"
STREAM = (
    'id: 1\nevent: plan_ready\ndata: {"t": 5.0, "subquestions": ['
    '{"id": "q1", "question": "What is RRF?", "depends_on": []}]}\n\n'
    ": keep-alive\n\n"
    'id: 2\nevent: worker_done\ndata: {"t": 9.0, "id": "q1", "done": 1, "total": 1,'
    ' "n_chunks": 5, "used_memory_only": true, "failed": false}\n\n'
    'id: 3\nevent: synthesis_started\ndata: {"t": 9.1, "n_chunks": 5}\n\n'
    'id: 4\nevent: report_ready\ndata: {"t": 30.0, "n_sources": 1}\n\n'
)
DONE = {
    "id": JOB,
    "status": "done",
    "run_s": 30.0,
    "error": None,
    "result": {
        "answer": "RRF sums reciprocal ranks [1].",
        "sources": ["https://rrf.example"],
        "workers": [{"sub_question": "What is RRF?", "n_chunks": 5}],
        "cost": {"cost_usd": 0.0, "total_tokens": 1234},
        "timings": {"synthesize": {"wall_s": 20.0, "busy_s": 20.0, "count": 1}},
        "trace_id": "abc",
    },
}


def fake_api(request: httpx.Request) -> httpx.Response:
    path = request.url.path
    if path == "/strategies":
        return httpx.Response(
            200, json={"strategies": ["closed_book", "hybrid"], "default": "hybrid"}
        )
    if path == "/research" and request.method == "POST":
        return httpx.Response(202, json={"id": JOB, "status": "queued"})
    if path == f"/research/{JOB}/stream":
        return httpx.Response(200, text=STREAM, headers={"content-type": "text/event-stream"})
    if path == f"/research/{JOB}":
        return httpx.Response(200, json=DONE)
    return httpx.Response(404, json={"detail": "no such thing"})


@pytest.fixture(autouse=True)
def api(monkeypatch):
    """Points the app at `fake_api`; set `api.handler` to serve something else."""
    from app import api_client

    class Api(api_client.ResearchApi):
        handler = staticmethod(fake_api)

        def __init__(self, base_url):
            super().__init__(base_url, transport=httpx.MockTransport(lambda r: Api.handler(r)))

    monkeypatch.setattr(api_client, "ResearchApi", Api)
    return Api


def test_time_and_cost_tab_shows_a_run(tmp_path, monkeypatch):
    from evals import generate

    run = tmp_path / "20261209-120000-rerank-ollama-abc1234"
    run.mkdir()
    rows = [
        {"id": f"q{i}", "latency_sec": 60.0 + i, "error": None,
         "cost": {"cost_usd": 0.0, "total_tokens": 9000},
         "timings": {"search": {"wall_s": 5.0, "busy_s": 9.0, "count": 6},
                     "synthesize": {"wall_s": 25.0, "busy_s": 25.0, "count": 1}}}
        for i in range(3)
    ]  # fmt: skip
    (run / "outputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(generate, "RUNS_DIR", tmp_path)

    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception
    metrics = {m.label: m.value for m in app.metric}
    assert metrics["Latency p50 / p90"] == "61 / 62 s"
    assert metrics["Questions"] == "3 (0 errors)"
    assert any("| synthesize | 25.0 / 25.0 |" in md.value for md in app.markdown)


def test_time_and_cost_tab_without_runs(tmp_path, monkeypatch):
    from evals import generate

    monkeypatch.setattr(generate, "RUNS_DIR", tmp_path / "none")
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception
    assert any("No runs with per-stage timings" in i.value for i in app.info)


def test_a_question_goes_through_the_api_with_live_progress():
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception
    assert app.selectbox[0].options == ["closed_book", "hybrid"]
    assert app.selectbox[0].value == "hybrid"

    app.button[0].click().run()

    assert not app.exception and not app.error
    texts = [m.value for m in app.markdown]
    assert "RRF sums reciprocal ranks [1]." in texts
    # Each sub-question's progress is drawn in the plan diagram, an iframe.
    plan = app.get("iframe")[-1].proto.srcdoc
    assert "Q1 · Done" in plan and "5 passages · memory · 9 s" in plan
    assert any("Writing from 5 passages" in t for t in texts)
    assert {m.label: m.value for m in app.metric}["Time"] == "30 s"


def test_the_claim_check_is_shown_on_the_report(monkeypatch):
    answer = "RRF sums reciprocal ranks [1]. It was invented on the moon."
    verification = {
        "counts": {"verified": 1, "cited": 0, "unverified": 1},
        "sentences": [
            {"sentence": "RRF sums reciprocal ranks [1].", "status": "verified"},
            {"sentence": "It was invented on the moon.", "status": "unverified"},
        ],
    }
    monkeypatch.setitem(
        DONE, "result", DONE["result"] | {"answer": answer, "verification": verification}
    )
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    app.button[0].click().run()

    assert not app.exception
    texts = [m.value for m in app.markdown]
    assert (
        "RRF sums reciprocal ranks [1]. It was invented on the moon. :orange-badge[not confirmed]"
    ) in texts
    assert any("1 not confirmed by any passage" in c.value for c in app.caption)


def test_an_unreachable_api_is_explained(api):
    def down(request):
        raise httpx.ConnectError("connection refused")

    api.handler = staticmethod(down)
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception
    assert any("isn't reachable" in w.value for w in app.warning)
    assert not app.button  # nothing to submit to


def test_a_refused_question_shows_the_apis_reason(api):
    def limited(request):
        if request.method == "POST":
            return httpx.Response(429, headers={"retry-after": "42"}, json={"error": "limit"})
        return fake_api(request)

    api.handler = staticmethod(limited)
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    app.button[0].click().run()
    assert any("try again in 42 s" in e.value for e in app.error)


def test_a_question_can_be_asked_of_the_users_documents(api):
    asked = []

    def handler(request):
        if request.url.path == "/strategies":
            strategies = {"strategies": ["hybrid"], "default": "hybrid", "documents": True}
            return httpx.Response(200, json=strategies)
        if request.url.path == "/documents":
            docs = [{"name": "plan.pdf", "chunks": 3, "added_at": "2026-12-15T00:00:00"}]
            return httpx.Response(200, json={"documents": docs})
        if request.method == "POST":
            asked.append(json.loads(request.read()))
        if request.url.path == f"/research/{JOB}":
            sources = ["upload://plan.pdf#page=2"]
            return httpx.Response(
                200, json=DONE | {"result": DONE["result"] | {"sources": sources}}
            )
        return fake_api(request)

    api.handler = staticmethod(handler)
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception
    assert app.radio[0].value == "Web"  # documents are only read when asked for
    assert any("plan.pdf (3 passages)" in t.value for t in app.text)

    app.radio[0].set_value("My documents")
    next(b for b in app.button if b.label == "Research").click().run()

    assert not app.exception and not app.error
    assert asked[0]["scope"] == "docs"
    assert any("[1] plan.pdf, page 2" in m.value for m in app.markdown)
