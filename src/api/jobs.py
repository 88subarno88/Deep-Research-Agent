"""
Research jobs and their progress events, kept in Postgres (migration 005).

A job is one question researched in the background: queued, then running,
then done or failed. Its progress events are numbered from 1; the number is
the server-sent event id, so a stream can resume after a reconnect, and a
finished job's whole stream can be replayed.

`JobStore` is the interface the API and the runner use; `PgJobStore` is the
real one, sharing the memory store's connection pool. The tests use an
in-memory one (tests/fakes.py).
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from src.memory.store import MemoryStore

JOB_STATUSES = ("queued", "running", "done", "failed")
UNFINISHED = ("queued", "running")


@dataclass
class Job:
    id: str
    question: str
    strategy: str
    status: str  # one of JOB_STATUSES
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    result: dict | None = None
    error: str | None = None
    scope: str = "web"  # what it may read: web, docs or both

    def to_dict(self) -> dict:
        """The job as the API returns it, with the seconds spent queued and running."""

        def seconds(start: datetime | None, end: datetime | None) -> float | None:
            return round((end - start).total_seconds(), 3) if start and end else None

        return {
            "id": self.id,
            "question": self.question,
            "strategy": self.strategy,
            "scope": self.scope,
            "status": self.status,
            "created_at": self.created_at.isoformat(),
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "finished_at": self.finished_at.isoformat() if self.finished_at else None,
            "queued_s": seconds(self.created_at, self.started_at),
            "run_s": seconds(self.started_at, self.finished_at),
            "result": self.result,
            "error": self.error,
        }


@dataclass(frozen=True)
class JobEvent:
    seq: int  # 1, 2, ... within a job
    type: str  # one of src.orchestrator.EVENT_TYPES
    data: dict
    t: float  # seconds since the run started


class JobStore(Protocol):
    async def create(self, question: str, strategy: str, scope: str = "web") -> Job: ...
    async def get(self, job_id: str) -> Job | None: ...
    async def start(self, job_id: str) -> None: ...
    async def finish(self, job_id: str, result: dict | None, error: str | None) -> None: ...
    async def add_event(self, job_id: str, type_: str, data: dict, t: float) -> int: ...
    async def events(self, job_id: str, after: int = 0) -> list[JobEvent]: ...
    async def fail_unfinished(self, reason: str) -> int: ...
    async def counts(self) -> dict[str, int]: ...


def new_job_id() -> str:
    return str(uuid.uuid4())


class PgJobStore:
    def __init__(self, store: MemoryStore):
        self.store = store

    async def create(self, question: str, strategy: str, scope: str = "web") -> Job:
        pool = await self.store.connect()
        row = await pool.fetchrow(
            "INSERT INTO jobs (id, question, strategy, scope, status) "
            "VALUES ($1, $2, $3, $4, 'queued') RETURNING *",
            uuid.UUID(new_job_id()),
            question,
            strategy,
            scope,
        )
        return _job(row)

    async def get(self, job_id: str) -> Job | None:
        pool = await self.store.connect()
        row = await pool.fetchrow("SELECT * FROM jobs WHERE id = $1", uuid.UUID(job_id))
        return _job(row) if row else None

    async def start(self, job_id: str) -> None:
        pool = await self.store.connect()
        await pool.execute(
            "UPDATE jobs SET status = 'running', started_at = now() WHERE id = $1",
            uuid.UUID(job_id),
        )

    async def finish(self, job_id: str, result: dict | None, error: str | None) -> None:
        pool = await self.store.connect()
        await pool.execute(
            "UPDATE jobs SET status = $2, finished_at = now(), result = $3::jsonb, error = $4 "
            "WHERE id = $1",
            uuid.UUID(job_id),
            "failed" if error else "done",
            None if result is None else json.dumps(result),
            error,
        )

    async def add_event(self, job_id: str, type_: str, data: dict, t: float) -> int:
        # One writer per job (its runner task), so MAX + 1 can't collide.
        pool = await self.store.connect()
        return await pool.fetchval(
            "INSERT INTO job_events (job_id, seq, type, data, t) "
            "VALUES ($1, (SELECT COALESCE(MAX(seq), 0) + 1 FROM job_events WHERE job_id = $1),"
            " $2, $3::jsonb, $4) RETURNING seq",
            uuid.UUID(job_id),
            type_,
            json.dumps(data),
            t,
        )

    async def events(self, job_id: str, after: int = 0) -> list[JobEvent]:
        pool = await self.store.connect()
        rows = await pool.fetch(
            "SELECT seq, type, data, t FROM job_events WHERE job_id = $1 AND seq > $2 ORDER BY seq",
            uuid.UUID(job_id),
            after,
        )
        return [JobEvent(r["seq"], r["type"], json.loads(r["data"]), r["t"]) for r in rows]

    async def fail_unfinished(self, reason: str) -> int:
        """Fail every job left queued or running (by a process that died), with
        an `error` event so its stream ends. Returns how many there were."""
        pool = await self.store.connect()
        async with pool.acquire() as conn, conn.transaction():
            ids = await conn.fetch(
                "UPDATE jobs SET status = 'failed', finished_at = now(), error = $1 "
                "WHERE status IN ('queued', 'running') RETURNING id",
                reason,
            )
            for row in ids:
                await conn.execute(
                    "INSERT INTO job_events (job_id, seq, type, data, t) "
                    "VALUES ($1, (SELECT COALESCE(MAX(seq), 0) + 1 FROM job_events"
                    " WHERE job_id = $1), 'error', $2::jsonb, 0)",
                    row["id"],
                    json.dumps({"message": reason}),
                )
        return len(ids)

    async def counts(self) -> dict[str, int]:
        pool = await self.store.connect()
        rows = await pool.fetch(
            "SELECT status, count(*) AS n FROM jobs WHERE status IN ('queued', 'running') "
            "GROUP BY status"
        )
        return {"queued": 0, "running": 0} | {r["status"]: r["n"] for r in rows}


def _job(row) -> Job:
    return Job(
        id=str(row["id"]),
        question=row["question"],
        strategy=row["strategy"],
        status=row["status"],
        created_at=row["created_at"],
        started_at=row["started_at"],
        finished_at=row["finished_at"],
        result=json.loads(row["result"]) if row["result"] is not None else None,
        error=row["error"],
        scope=row["scope"],
    )
