"""The research API: job lifecycle, the SSE stream, limits and failures.

The app runs in-process (Starlette's TestClient) with an in-memory job store
and a scripted orchestrator, so no database, model or network is touched.
"""

from __future__ import annotations

import json
import time

import pytest
from fastapi.testclient import TestClient

from src.agents.planner import Plan
from src.agents.synthesizer import Report
from src.agents.worker import WorkerResult
from src.api.app import Documents, Services, create_app
from src.api.runner import JobRunner, result_payload
from src.config import settings
from src.memory.store import Retrieved
from src.orchestrator import Orchestrator, ProgressEvent, RunResult, _Emitter
from tests.fakes import FakeLLM, InMemoryJobStore
from tests.pdfs import make_pdf

PLAN = {
    "subquestions": [
        {"id": "q1", "question": "What is RRF?", "depends_on": []},
        {"id": "q2", "question": "Who proposed it?", "depends_on": ["q1"]},
    ]
}


class ScriptedOrchestrator:
    """Emits the events a real run would, `step` seconds apart. `crash` raises
    after the plan; `budget` ends with a budget error."""

    def __init__(self, step: float = 0.01, crash: bool = False, budget: bool = False):
        self.step, self.crash, self.budget = step, crash, budget
        self.questions: list[str] = []
        self.scopes: list[str] = []

    async def run(self, query: str, on_event=None, scope="web") -> RunResult:
        import asyncio

        self.questions.append(query)
        self.scopes.append(scope)
        emit = _Emitter(on_event)
        plan = Plan.model_validate(PLAN)
        try:
            await emit("plan_ready", subquestions=PLAN["subquestions"])
            if self.crash:
                raise RuntimeError("model unreachable")
            workers = []
            for i, sq in enumerate(plan.subquestions, 1):
                await asyncio.sleep(self.step)
                chunk = Retrieved(i, f"About {sq.question}", f"https://s{i}.example", "t", 1.0)
                workers.append(WorkerResult(sq.question, [chunk]))
                await emit("worker_done", id=sq.id, done=i, total=2, failed=False)
            await emit("synthesis_started", n_chunks=2)
            await asyncio.sleep(self.step)
        except Exception as exc:
            await emit("error", message=str(exc))
            raise
        error = "token budget 10 exceeded (11)" if self.budget else None
        report = Report(f"Answer to {query} [1].", ["https://s1.example"])
        result = RunResult(query, plan, workers, report, {"total_tokens": 42}, "hybrid", error)
        await emit("error", message=error) if error else await emit("report_ready", n_sources=1)
        return result


def make_client(
    orchestrator=None,
    *,
    jobs=None,
    max_concurrent=1,
    max_queued=20,
    setup_error=None,
    search=None,
    documents=None,
):
    jobs = jobs if jobs is not None else InMemoryJobStore()
    orchestrator = orchestrator or ScriptedOrchestrator()
    asked: list[str] = []

    async def orchestrator_for(strategy: str):
        asked.append(strategy)
        if setup_error:
            raise setup_error
        return orchestrator

    async def services() -> Services:
        runner = JobRunner(
            jobs, orchestrator_for, max_concurrent=max_concurrent, max_queued=max_queued
        )

        async def check_database():
            if jobs.fail:
                raise ConnectionError("down")

        return Services(jobs, runner, check_database, runner.aclose, search, documents)

    client = TestClient(create_app(services))
    client.jobs, client.orchestrator, client.strategies_asked = jobs, orchestrator, asked
    return client


def read_stream(client, job_id, last_event_id=None) -> list[tuple[int, str, dict]]:
    headers = {"Last-Event-ID": str(last_event_id)} if last_event_id is not None else {}
    events, current = [], {}
    with client.stream("GET", f"/research/{job_id}/stream", headers=headers) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        for line in response.iter_lines():
            if line.startswith(":"):
                continue
            if not line:
                if current:
                    events.append(
                        (int(current["id"]), current["event"], json.loads(current["data"]))
                    )
                current = {}
                continue
            key, _, value = line.partition(": ")
            current[key] = value
    return events


def wait_finished(client, job_id, timeout=5.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = client.get(f"/research/{job_id}").json()
        if job["status"] in ("done", "failed"):
            return job
        time.sleep(0.01)
    raise AssertionError(f"job {job_id} still {job['status']}")


# ---- lifecycle ----


def test_a_job_runs_and_its_stream_ends_with_the_report():
    with make_client(ScriptedOrchestrator(step=0.05)) as client:
        response = client.post("/research", json={"question": "  What is RRF?  "})
        assert response.status_code == 202
        job = response.json()
        assert job["status"] in ("queued", "running") and job["question"] == "What is RRF?"
        assert response.headers["location"] == f"/research/{job['id']}"
        assert job["links"]["stream"] == f"/research/{job['id']}/stream"

        events = read_stream(client, job["id"])  # opened while the job runs

        assert [e[1] for e in events] == [
            "plan_ready",
            "worker_done",
            "worker_done",
            "synthesis_started",
            "report_ready",
        ]
        assert [e[0] for e in events] == [1, 2, 3, 4, 5]
        assert events[0][2]["subquestions"][1]["depends_on"] == ["q1"]
        assert all("t" in e[2] for e in events)

        # The terminal event comes after the result is stored: no polling needed.
        done = client.get(f"/research/{job['id']}").json()
        assert done["status"] == "done" and done["error"] is None
        assert done["result"]["answer"] == "Answer to What is RRF? [1]."
        assert done["result"]["sources"] == ["https://s1.example"]
        assert [w["n_chunks"] for w in done["result"]["workers"]] == [1, 1]
        assert done["queued_s"] >= 0 and done["run_s"] > 0
        assert client.strategies_asked == ["hybrid"]


def test_a_finished_jobs_stream_replays_and_resumes_after_last_event_id():
    with make_client() as client:
        job_id = client.post("/research", json={"question": "q"}).json()["id"]
        wait_finished(client, job_id)
        assert [e[0] for e in read_stream(client, job_id)] == [1, 2, 3, 4, 5]
        resumed = read_stream(client, job_id, last_event_id=3)
        assert [(e[0], e[1]) for e in resumed] == [(4, "synthesis_started"), (5, "report_ready")]
        assert [e[0] for e in read_stream(client, job_id, last_event_id="junk")] == [1, 2, 3, 4, 5]


def test_jobs_run_one_at_a_time_by_default():
    with make_client(ScriptedOrchestrator(step=0.03)) as client:
        ids = [client.post("/research", json={"question": f"q{i}"}).json()["id"] for i in range(2)]
        first, second = (wait_finished(client, i) for i in ids)
        assert second["started_at"] >= first["finished_at"]
        assert second["queued_s"] > 0


def test_the_strategy_is_passed_on_and_checked():
    with make_client() as client:
        job = client.post("/research", json={"question": "q", "strategy": "rerank"}).json()
        wait_finished(client, job["id"])
        assert job["strategy"] == "rerank" and client.strategies_asked == ["rerank"]
        bad = client.post("/research", json={"question": "q", "strategy": "bm25"})
        assert bad.status_code == 422 and "unknown strategy" in bad.text
        assert client.get("/strategies").json()["default"] == "hybrid"


@pytest.mark.parametrize("body", [{}, {"question": ""}, {"question": "   "}, {"question": 3}])
def test_bad_questions_are_rejected(body):
    with make_client() as client:
        assert client.post("/research", json=body).status_code == 422
        assert client.jobs.jobs == {}


def test_unknown_jobs_are_404_and_bad_ids_422():
    with make_client() as client:
        missing = "00000000-0000-4000-8000-000000000000"
        assert client.get(f"/research/{missing}").status_code == 404
        assert client.get(f"/research/{missing}/stream").status_code == 404
        assert client.get("/research/not-a-uuid").status_code == 422


# ---- failures ----


def test_a_crashed_run_fails_the_job_and_ends_the_stream_with_an_error():
    with make_client(ScriptedOrchestrator(crash=True)) as client:
        job_id = client.post("/research", json={"question": "q"}).json()["id"]
        events = read_stream(client, job_id)
        assert [e[1] for e in events] == ["plan_ready", "error"]
        assert events[-1][2]["message"] == "model unreachable"
        job = client.get(f"/research/{job_id}").json()
        assert job["status"] == "failed" and job["error"] == "model unreachable"
        assert job["result"] is None


def test_a_budget_stop_keeps_the_partial_result():
    with make_client(ScriptedOrchestrator(budget=True)) as client:
        job_id = client.post("/research", json={"question": "q"}).json()["id"]
        assert read_stream(client, job_id)[-1][1] == "error"
        job = client.get(f"/research/{job_id}").json()
        assert job["status"] == "failed" and job["error"].startswith("token budget")
        assert job["result"]["workers"]  # what was found before the stop


def test_a_setup_failure_still_ends_the_stream():
    with make_client(setup_error=RuntimeError("reranker failed to load")) as client:
        job_id = client.post("/research", json={"question": "q"}).json()["id"]
        events = read_stream(client, job_id)
        assert [(e[1], e[2]["message"]) for e in events] == [("error", "reranker failed to load")]
        assert client.get(f"/research/{job_id}").json()["status"] == "failed"


def test_a_full_queue_answers_503():
    with make_client(ScriptedOrchestrator(step=0.2), max_queued=1) as client:
        assert client.post("/research", json={"question": "a"}).status_code == 202
        full = client.post("/research", json={"question": "b"})
        assert full.status_code == 503 and full.headers["retry-after"] == "30"
        assert len(client.jobs.jobs) == 1


def test_shutting_down_fails_the_jobs_in_flight():
    jobs = InMemoryJobStore()
    with make_client(ScriptedOrchestrator(step=1.0), jobs=jobs, max_queued=5) as client:
        ids = [client.post("/research", json={"question": f"q{i}"}).json()["id"] for i in range(2)]
    # One was running, one queued; both end failed, with an error event.
    for job_id in ids:
        assert jobs.jobs[job_id].status == "failed"
        assert "shut down" in jobs.jobs[job_id].error
        assert jobs.log[job_id][-1].type == "error"


def test_jobs_left_unfinished_by_a_dead_process_are_failed():
    jobs = InMemoryJobStore()
    import asyncio

    job = asyncio.run(jobs.create("q", "hybrid"))
    assert asyncio.run(jobs.fail_unfinished("interrupted")) == 1
    assert jobs.jobs[job.id].status == "failed" and jobs.log[job.id][-1].type == "error"


# ---- health ----


def test_health_reports_the_database_and_the_jobs():
    with make_client() as client:
        assert client.get("/health").json() == {
            "status": "ok",
            "database": "ok",
            "jobs": {"queued": 0, "running": 0},
        }
        client.jobs.fail = True
        down = client.get("/health")
        assert down.status_code == 503 and down.json()["database"] == "unreachable"


# ---- the real orchestrator's output fits the API ----


async def test_real_run_results_and_events_serialise(fake_store, fake_embedder, monkeypatch):
    from src import orchestrator as orchestrator_module
    from tests.test_orchestrator import ScriptedWorker

    ScriptedWorker.behaviour, ScriptedWorker.events, ScriptedWorker.priors = {}, [], {}
    monkeypatch.setattr(orchestrator_module, "Worker", ScriptedWorker)
    orch = Orchestrator(fake_store, embedder=fake_embedder, llm=FakeLLM(PLAN, "Report [1]."))
    events: list[ProgressEvent] = []
    result = await orch.run("What is RRF?", events.append)

    payload = json.loads(json.dumps(result_payload(result)))
    assert payload["answer"] == "Report [1]." and len(payload["workers"]) == 2
    assert payload["verification"] is None  # VERIFY_CLAIMS is off
    assert payload["plan"][1]["depends_on"] == ["q1"]
    assert "Context for" not in json.dumps(payload)  # no passage text
    for event in events:
        json.dumps(event.data)


# ---- abuse limits ----


def test_each_client_ip_gets_a_few_questions(monkeypatch):
    from src.config import settings

    monkeypatch.setattr(settings, "api_rate_limit", "2/minute")
    with make_client() as client:
        first = client.post("/research", json={"question": "a"})
        assert first.status_code == 202 and first.headers["x-ratelimit-limit"] == "2"
        assert client.post("/research", json={"question": "b"}).status_code == 202
        limited = client.post("/research", json={"question": "c"})
        assert limited.status_code == 429 and int(limited.headers["retry-after"]) > 0
        assert len(client.jobs.jobs) == 2
        # Reading jobs and streams isn't limited.
        assert client.get("/health").status_code == 200


def test_rejected_questions_do_not_use_up_the_limit(monkeypatch):
    from src.config import settings

    monkeypatch.setattr(settings, "api_rate_limit", "1/minute")
    with make_client() as client:
        assert client.post("/research", json={"question": ""}).status_code == 422
        assert client.post("/research", json={"question": "a"}).status_code == 202


def test_questions_have_a_maximum_length(monkeypatch):
    from src.config import settings

    monkeypatch.setattr(settings, "api_max_question_chars", 20)
    with make_client() as client:
        assert client.post("/research", json={"question": "x" * 20}).status_code == 202
        too_long = client.post("/research", json={"question": "x" * 21})
        assert too_long.status_code == 422 and "at most 20" in too_long.text
        # Surrounding whitespace doesn't count.
        assert client.post("/research", json={"question": f"  {'y' * 20}  "}).status_code == 202


def test_a_global_limit_caps_everyone_together(monkeypatch):
    from src.config import settings

    monkeypatch.setattr(settings, "api_rate_limit", "10/minute")
    monkeypatch.setattr(settings, "api_global_rate_limit", "2/day")
    with make_client() as client:
        visitors = ["198.51.100.1", "198.51.100.2", "198.51.100.3"]
        codes = [
            client.post(
                "/research", json={"question": "q"}, headers={"X-Forwarded-For": ip}
            ).status_code
            for ip in visitors
        ]
        # TestClient's address isn't a trusted proxy, so these all count as one
        # client; the per-IP limit (10) isn't reached, the global one (2) is.
        assert codes == [202, 202, 429]


def test_a_limit_says_which_limit_it_is(monkeypatch):
    from src.config import settings

    monkeypatch.setattr(settings, "api_rate_limit", "1/minute")
    with make_client() as client:
        client.post("/research", json={"question": "a"})
        limited = client.post("/research", json={"question": "b"})
        assert limited.json() == {"detail": "Too many questions from your address"}
        assert limited.headers["retry-after"] and limited.headers["x-ratelimit-limit"] == "1"

    monkeypatch.setattr(settings, "api_rate_limit", "10/minute")
    monkeypatch.setattr(settings, "api_global_rate_limit", "1/day")
    with make_client() as client:
        client.post("/research", json={"question": "a"})
        detail = client.post("/research", json={"question": "b"}).json()["detail"]
        assert detail.startswith("The demo has answered as many questions")


def test_the_offered_strategies_can_be_limited(monkeypatch):
    from src.config import settings

    monkeypatch.setattr(settings, "api_strategies", "closed_book, dense_only")
    with make_client() as client:
        assert client.get("/strategies").json() == {
            "strategies": ["closed_book", "dense_only"],
            "default": "closed_book",  # hybrid isn't offered
            "documents": True,
        }
        rerank = client.post("/research", json={"question": "q", "strategy": "rerank"})
        assert rerank.status_code == 422 and "unknown strategy 'rerank'" in rerank.text
        job = client.post("/research", json={"question": "q"}).json()
        assert job["strategy"] == "closed_book"


# Memory search


def recording_search(chunks=None):
    calls = []

    async def search(query, strategy, k, namespace):
        calls.append((query, strategy, k, namespace))
        found = (
            chunks
            if chunks is not None
            else [Retrieved(7, "RRF sums 1/(k + rank).", "https://rrf.example", "RRF", 0.03)]
        )
        return found[:k]

    search.calls = calls
    return search


def test_memory_search_returns_passages_with_the_default_strategy():
    search = recording_search()
    with make_client(search=search) as client:
        r = client.get("/memory/search", params={"q": "  what is RRF ", "k": 3})
    assert r.status_code == 200
    assert r.json() == {
        "query": "what is RRF",
        "strategy": "hybrid",
        "scope": "web",
        "results": [
            {
                "chunk_id": 7,
                "content": "RRF sums 1/(k + rank).",
                "source_url": "https://rrf.example",
                "source_title": "RRF",
                "score": 0.03,
            }
        ],
    }
    assert search.calls == [("what is RRF", "hybrid", 3, "web")]


def test_memory_search_takes_only_retrieval_strategies(monkeypatch):
    with make_client(search=recording_search()) as client:
        ok = client.get("/memory/search", params={"q": "x", "strategy": "rerank"})
        assert ok.status_code == 200
        for bad in ("closed_book", "bm25"):
            r = client.get("/memory/search", params={"q": "x", "strategy": bad})
            assert r.status_code == 422 and "unknown strategy" in r.json()["detail"]
        # With only closed_book offered there is nothing to search with.
        monkeypatch.setattr(settings, "api_strategies", "closed_book")
        assert client.get("/memory/search", params={"q": "x"}).status_code == 503


def test_memory_search_validates_the_query_and_k():
    search = recording_search()
    with make_client(search=search) as client:
        for params in ({"q": ""}, {"q": "   "}, {"q": "x", "k": 0}, {"q": "x", "k": 21}):
            assert client.get("/memory/search", params=params).status_code == 422, params
    assert search.calls == []


def test_memory_search_without_a_search_service_is_unavailable():
    with make_client() as client:
        assert client.get("/memory/search", params={"q": "x"}).status_code == 503


# The user's documents


@pytest.fixture
def docs_client(fake_store, fake_embedder):
    async def embedder():
        return fake_embedder

    with make_client(documents=Documents(fake_store, embedder)) as client:
        yield client


def test_documents_are_uploaded_listed_replaced_and_deleted(docs_client):
    put = docs_client.put("/documents/my%20plan.pdf", content=make_pdf("Ship in May.", ""))
    assert put.status_code == 201
    assert put.json() == {
        "name": "my plan.pdf",
        "status": "inserted",
        "chunks": 1,
        "pages": 2,
        "pages_without_text": 1,
    }
    again = docs_client.put("/documents/my%20plan.pdf", content=make_pdf("Ship in June."))
    assert (again.status_code, again.json()["status"]) == (200, "replaced")
    [listed] = docs_client.get("/documents").json()["documents"]
    assert (listed["name"], listed["chunks"]) == ("my plan.pdf", 1)

    assert docs_client.delete("/documents/my%20plan.pdf").status_code == 204
    assert docs_client.delete("/documents/my%20plan.pdf").status_code == 404
    assert docs_client.get("/documents").json() == {"documents": []}


def test_a_bad_upload_is_refused_with_the_reason(docs_client, monkeypatch):
    wrong = docs_client.put("/documents/a.exe", content=b"x")
    assert wrong.status_code == 422 and "unsupported file type" in wrong.json()["detail"]
    scan = docs_client.put("/documents/scan.pdf", content=make_pdf(""))
    assert scan.status_code == 422 and "no OCR" in scan.json()["detail"]

    monkeypatch.setattr(settings, "max_upload_mb", 1)
    big = b"x" * (1024 * 1024 + 1)
    assert docs_client.put("/documents/a.txt", content=big).status_code == 413
    parts = (big[i : i + 65536] for i in range(0, len(big), 65536))  # no Content-Length
    assert docs_client.put("/documents/a.txt", content=parts).status_code == 413
    assert docs_client.get("/documents").json() == {"documents": []}


def test_a_question_can_be_limited_to_the_documents(docs_client):
    body = {"question": "When?", "scope": "docs"}
    early = docs_client.post("/research", json=body)
    assert early.status_code == 409 and "upload one first" in early.json()["detail"]

    docs_client.put("/documents/a.md", content=b"Ship in May.")
    job = docs_client.post("/research", json=body).json()
    assert job["scope"] == "docs"
    wait_finished(docs_client, job["id"])
    assert docs_client.orchestrator.scopes == ["docs"]

    closed = docs_client.post("/research", json=body | {"strategy": "closed_book"})
    assert closed.status_code == 422 and "reads nothing" in closed.json()["detail"]
    assert docs_client.post("/research", json=body | {"scope": "all"}).status_code == 422


def test_documents_can_be_turned_off():
    with make_client(search=recording_search()) as client:
        assert client.get("/documents").status_code == 403
        assert client.put("/documents/a.md", content=b"x").status_code == 403
        assert client.delete("/documents/a.md").status_code == 403
        body = {"question": "q", "scope": "both"}
        assert client.post("/research", json=body).status_code == 403
        params = {"q": "x", "scope": "docs"}
        assert client.get("/memory/search", params=params).status_code == 403


def test_another_site_cant_upload_from_a_browser(docs_client):
    # A browser asks first before a cross-site PUT. No CORS headers means no.
    preflight = docs_client.options(
        "/documents/a.md",
        headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "PUT"},
    )
    assert preflight.status_code == 405
    assert "access-control-allow-origin" not in preflight.headers
    # The request a page can send without asking isn't accepted at all.
    assert docs_client.post("/documents/a.md", content=b"x").status_code == 405
