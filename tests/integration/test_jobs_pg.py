"""PgJobStore against a real Postgres: lifecycle, event numbering, restarts."""

from __future__ import annotations

import asyncio

from src.api.jobs import PgJobStore
from tests.integration.conftest import INTEGRATION

pytestmark = INTEGRATION


async def test_a_job_goes_from_queued_to_done(pg_store):
    jobs = PgJobStore(pg_store)
    job = await jobs.create("What is RRF?", "hybrid")
    assert job.status == "queued" and job.started_at is None
    assert await jobs.counts() == {"queued": 1, "running": 0}

    await jobs.start(job.id)
    assert (await jobs.get(job.id)).status == "running"
    await jobs.finish(job.id, {"answer": "RRF [1].", "sources": ["https://a.example"]}, None)

    done = await jobs.get(job.id)
    assert done.status == "done" and done.error is None
    assert done.result == {"answer": "RRF [1].", "sources": ["https://a.example"]}
    assert done.to_dict()["run_s"] >= 0
    assert await jobs.counts() == {"queued": 0, "running": 0}


async def test_an_error_fails_the_job(pg_store):
    jobs = PgJobStore(pg_store)
    job = await jobs.create("q", "rerank")
    await jobs.finish(job.id, None, "model unreachable")
    failed = await jobs.get(job.id)
    assert failed.status == "failed" and failed.result is None
    assert failed.error == "model unreachable"


async def test_events_are_numbered_per_job_and_read_after_an_id(pg_store):
    jobs = PgJobStore(pg_store)
    a, b = await jobs.create("a", "hybrid"), await jobs.create("b", "hybrid")
    assert await jobs.add_event(a.id, "plan_ready", {"subquestions": []}, 0.5) == 1
    assert await jobs.add_event(b.id, "plan_ready", {}, 0.1) == 1
    assert await jobs.add_event(a.id, "worker_done", {"id": "q1", "done": 1}, 2.25) == 2

    events = await jobs.events(a.id)
    assert [(e.seq, e.type, e.data) for e in events] == [
        (1, "plan_ready", {"subquestions": []}),
        (2, "worker_done", {"id": "q1", "done": 1}),
    ]
    assert events[1].t == 2.25
    assert [e.seq for e in await jobs.events(a.id, after=1)] == [2]


async def test_unfinished_jobs_from_a_dead_process_are_failed(pg_store):
    jobs = PgJobStore(pg_store)
    queued, running, done = [await jobs.create(q, "hybrid") for q in "abc"]
    await jobs.start(running.id)
    await jobs.add_event(running.id, "plan_ready", {}, 0.1)
    await jobs.start(done.id)
    await jobs.finish(done.id, {"answer": "x"}, None)

    assert await jobs.fail_unfinished("interrupted: the API restarted") == 2

    for job in (queued, running):
        stale = await jobs.get(job.id)
        assert stale.status == "failed" and stale.error == "interrupted: the API restarted"
        assert (await jobs.events(job.id))[-1].type == "error"
    assert [e.seq for e in await jobs.events(running.id)] == [1, 2]
    assert (await jobs.get(done.id)).status == "done"


async def test_unknown_jobs_are_none(pg_store):
    assert await PgJobStore(pg_store).get("00000000-0000-4000-8000-000000000000") is None


async def test_concurrent_jobs_each_number_their_own_events(pg_store):
    jobs = PgJobStore(pg_store)
    created = [await jobs.create(str(i), "hybrid") for i in range(5)]

    async def emit(job_id: str) -> list[int]:
        return [await jobs.add_event(job_id, "worker_done", {"done": n}, n) for n in range(4)]

    numbered = await asyncio.gather(*(emit(j.id) for j in created))
    assert numbered == [[1, 2, 3, 4]] * 5
