"""The MCP server, end to end in one process.

An MCP client (in memory) calls the tools; the server calls the real API app
over httpx's ASGI transport; the API runs jobs with a scripted orchestrator and
an in-memory job store. No database, model, network or subprocess.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

import httpx
import pytest

pytest.importorskip("mcp")

from mcp import Client  # noqa: E402

from app.api_client import AsyncResearchApi, Event  # noqa: E402
from app.mcp_server import PASSAGE_CHARS, Progress, check_summary, create_server  # noqa: E402
from src.api.app import Documents, Services, create_app  # noqa: E402
from src.api.runner import JobRunner  # noqa: E402
from src.memory.store import Retrieved  # noqa: E402
from tests.fakes import InMemoryJobStore  # noqa: E402
from tests.test_api import ScriptedOrchestrator, recording_search  # noqa: E402


@asynccontextmanager
async def connected(orchestrator=None, *, search=None, transport=None, documents=None):
    """An MCP client connected to the server, which talks to an in-process API
    (or to `transport`, to fake an API that is down)."""
    jobs = InMemoryJobStore()
    orchestrator = orchestrator or ScriptedOrchestrator()

    async def orchestrator_for(strategy):
        return orchestrator

    async def services():
        runner = JobRunner(jobs, orchestrator_for, max_concurrent=1, max_queued=5)

        async def check_database():
            return None

        return Services(jobs, runner, check_database, runner.aclose, search, documents)

    app = create_app(services)
    async with app.router.lifespan_context(app):
        transport = transport or httpx.ASGITransport(app=app)
        server = create_server(lambda: AsyncResearchApi("http://api", transport=transport))
        async with Client(server, raise_exceptions=True) as client:
            client.jobs = jobs
            yield client


def text_of(result) -> str:
    return "\n".join(block.text for block in result.content)


async def test_lists_its_tools_with_their_inputs_and_hints():
    async with connected() as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
    assert set(tools) == {"research", "search_memory", "get_sources", "list_documents"}
    research = tools["research"].input_schema
    assert research["required"] == ["question"]
    assert set(research["properties"]) == {"question", "strategy", "scope"}  # no ctx
    assert research["properties"]["scope"]["default"] == "web"
    assert tools["search_memory"].input_schema["properties"]["k"]["maximum"] == 20
    assert tools["research"].annotations.read_only_hint is False
    assert tools["search_memory"].annotations.read_only_hint is True
    assert tools["get_sources"].annotations.read_only_hint is True


async def test_research_returns_a_cited_report_and_reports_progress():
    updates = []

    async def on_progress(progress, total, message):
        updates.append((progress, total, message))

    async with connected() as client:
        result = await client.call_tool(
            "research", {"question": "What is RRF?"}, progress_callback=on_progress
        )
        job_id = next(iter(client.jobs.jobs))
    assert not result.is_error
    text = text_of(result)
    assert text.startswith("Answer to What is RRF? [1].")
    assert "Sources:\n[1] https://s1.example" in text
    assert f"job {job_id}" in text and "strategy hybrid" in text and "42 tokens" in text

    assert [m for _, _, m in updates] == [
        "Plan: 2 sub-question(s)",
        "q1 done: 0 passages from the web",
        "q2 done: 0 passages from the web",
        "Writing the report from 2 passages",
        "Report ready",
    ]
    steps = [p for p, _, _ in updates]
    assert steps == sorted(set(steps))  # strictly increasing, as the spec requires
    assert updates[-1][:2] == (5.0, 5.0)


async def test_research_passes_the_strategy_and_reports_a_failed_run():
    orchestrator = ScriptedOrchestrator(crash=True)
    async with connected(orchestrator) as client:
        result = await client.call_tool(
            "research", {"question": "What is RRF?", "strategy": "dense_only"}
        )
        job = next(iter(client.jobs.jobs.values()))
    assert job.strategy == "dense_only"
    assert result.is_error
    assert "The research failed: model unreachable" in text_of(result)


async def test_research_explains_a_refused_question():
    async with connected() as client:
        result = await client.call_tool("research", {"question": "x", "strategy": "bm25"})
    assert result.is_error
    assert "unknown strategy 'bm25'" in text_of(result)


async def test_tools_say_how_to_start_an_api_that_is_down():
    def refuse(request):
        raise httpx.ConnectError("connection refused")

    async with connected(transport=httpx.MockTransport(refuse)) as client:
        for name, args in [
            ("research", {"question": "What is RRF?"}),
            ("search_memory", {"query": "RRF"}),
        ]:
            result = await client.call_tool(name, args)
            assert result.is_error
            assert "can't reach the API at http://api" in text_of(result)
            assert "Start it with `make api`" in text_of(result)


async def test_search_memory_lists_passages_and_trims_long_ones():
    long = "word " * 400
    chunks = [
        Retrieved(1, "RRF sums 1/(k + rank).", "https://rrf.example", "RRF", 0.03),
        Retrieved(2, long, None, None, 0.02),
    ]
    search = recording_search(chunks)
    async with connected(search=search) as client:
        result = await client.call_tool("search_memory", {"query": "RRF", "k": 2})
    assert search.calls == [("RRF", "hybrid", 2, "web")]
    text = text_of(result)
    assert text.startswith("2 passage(s) from memory (hybrid):")
    assert "[1] RRF: https://rrf.example\nRRF sums 1/(k + rank)." in text
    assert "[2] untitled: no URL" in text
    assert text.endswith(" [...]") and len(text) < len(long) + 200
    assert len(text.split("[2] untitled: no URL\n")[1]) <= PASSAGE_CHARS + len(" [...]")


async def test_search_memory_says_when_memory_has_nothing():
    async with connected(search=recording_search([])) as client:
        result = await client.call_tool("search_memory", {"query": "RRF"})
    assert "No passages in memory match 'RRF'" in text_of(result)


async def test_search_memory_rejects_a_k_out_of_range():
    async with connected(search=recording_search()) as client:
        result = await client.call_tool("search_memory", {"query": "RRF", "k": 50})
    assert result.is_error


async def test_get_sources_of_a_finished_job_and_of_unknown_ones():
    async with connected() as client:
        await client.call_tool("research", {"question": "What is RRF?"})
        job_id = next(iter(client.jobs.jobs))
        done = text_of(await client.call_tool("get_sources", {"job_id": job_id}))
        unknown = await client.call_tool(
            "get_sources", {"job_id": "00000000-0000-0000-0000-000000000000"}
        )
        not_an_id = await client.call_tool("get_sources", {"job_id": "abc"})
    assert done == f"Job {job_id}: 'What is RRF?' cited:\n[1] https://s1.example"
    assert unknown.is_error and "no job" in text_of(unknown)
    assert not_an_id.is_error and "isn't a job id" in text_of(not_an_id)


def test_progress_without_a_plan_counts_up_with_no_total():
    # closed_book: no plan, no workers.
    progress = Progress()
    updates = [
        progress.on(Event(1, "synthesis_started", {"n_chunks": 0})),
        progress.on(Event(2, "report_ready", {"n_sources": 0})),
    ]
    assert updates == [
        (1.0, None, "Writing the report from 0 passages"),
        (2.0, None, "Report ready"),
    ]


def test_progress_names_memory_hits_failures_and_ignores_errors():
    progress = Progress()
    progress.on(Event(1, "plan_ready", {"subquestions": [{}, {}, {}]}))
    memory = progress.on(
        Event(2, "worker_done", {"id": "q1", "n_chunks": 4, "used_memory_only": True})
    )
    failed = progress.on(Event(3, "worker_done", {"id": "q2", "failed": True}))
    assert memory == (2.0, 6.0, "q1 done: 4 passages from memory")
    assert failed == (3.0, 6.0, "q2 done: failed")
    assert progress.on(Event(4, "error", {"message": "boom"})) is None
    # A run that skips steps still ends on the total.
    assert progress.on(Event(5, "report_ready", {}))[:2] == (6.0, 6.0)


def test_the_claim_check_is_summed_up_when_it_ran():
    assert check_summary(None) is None
    line = check_summary({"counts": {"verified": 7, "cited": 2, "unverified": 1}})
    assert line.startswith("Claim check: 7 sentences confirmed")
    assert "2 given the citation" in line and "1 not confirmed" in line


def test_progress_grows_with_each_round_of_gaps():
    progress = Progress()
    progress.on(Event(1, "plan_ready", {"subquestions": [{}]}))  # total 4
    progress.on(Event(2, "worker_done", {"id": "q1", "n_chunks": 1}))
    progress.on(Event(3, "synthesis_started", {"n_chunks": 1}))
    gaps = progress.on(Event(4, "gaps_found", {"iteration": 2, "subquestions": [{}, {}]}))
    assert gaps == (4.0, 7.0, "Iteration 2: 2 gap(s) to research")
    assert progress.on(Event(5, "report_ready", {}))[:2] == (7.0, 7.0)


# ---- the user's documents ----


async def test_research_and_search_can_read_the_users_documents(fake_store, fake_embedder):
    async def embedder():
        return fake_embedder

    documents = Documents(fake_store, embedder)
    await documents.add("my notes.md", b"The launch is on Friday.")
    passage = Retrieved(
        1, "The launch is on Friday.", "upload://my%20notes.md", "my notes.md", 0.5, "docs"
    )
    search = recording_search([passage])
    orchestrator = ScriptedOrchestrator()
    async with connected(orchestrator, search=search, documents=documents) as client:
        listed = text_of(await client.call_tool("list_documents", {}))
        await client.call_tool("research", {"question": "When?", "scope": "docs"})
        found = text_of(
            await client.call_tool("search_memory", {"query": "launch", "scope": "docs"})
        )
    assert listed == "- my notes.md (1 passages)"
    assert orchestrator.scopes == ["docs"]
    assert search.calls == [("launch", "hybrid", 5, "docs")]
    assert found.startswith("1 passage(s) from the uploaded documents") and "upload://" not in found


async def test_research_on_documents_says_when_there_are_none(fake_store):
    async with connected(documents=Documents(fake_store, None)) as client:
        assert "No documents yet" in text_of(await client.call_tool("list_documents", {}))
        result = await client.call_tool("research", {"question": "When?", "scope": "docs"})
    assert result.is_error and "upload one first" in text_of(result)
