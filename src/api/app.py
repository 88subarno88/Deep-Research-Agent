"""
The research API: submit a question, then poll it or stream its progress.

    POST /research               {"question": ..., "strategy": "hybrid"} -> 202, a job
    GET  /research/{id}          the job: status, timings, and the report when done
    GET  /research/{id}/stream   its progress as server-sent events, ending with
                                 `report_ready` or `error`; resumes from Last-Event-ID
    GET  /strategies             the retrieval strategies a job may use
    GET  /memory/search?q=&k=    the passages in memory closest to q (no web, no LLM)
    GET  /health                 database reachable, jobs queued and running

A question may be at most API_MAX_QUESTION_CHARS long, and each client IP may
submit API_RATE_LIMIT questions, and everyone together API_GLOBAL_RATE_LIMIT
(429 beyond either, with Retry-After). API_STRATEGIES limits the strategies.

Run it with `make api` (uvicorn on port 8000). Jobs run in this process, a
bounded number at a time (src/api/runner.py); jobs and events live in Postgres
(src/api/jobs.py). Why this shape: docs/adr/0005-api-and-jobs.md.
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from src.api.jobs import JobEvent, JobStore, PgJobStore
from src.api.runner import JobRunner, QueueFull
from src.config import settings
from src.memory.retrieval import RETRIEVAL_STRATEGIES
from src.memory.store import MemoryStore, Retrieved
from src.memory.store import store as default_store
from src.orchestrator import STRATEGIES, TERMINAL_EVENTS, Orchestrator

log = logging.getLogger(__name__)

KEEPALIVE_S = 15.0  # a comment line this often keeps proxies from closing a quiet stream


class Orchestrators:
    """One orchestrator per strategy, set up on first use and then shared:
    setup loads the models, which takes seconds and GPU memory."""

    def __init__(self, store: MemoryStore, factory: Callable[..., Orchestrator] = Orchestrator):
        self.store = store
        self.factory = factory
        self._ready: dict[str, Orchestrator] = {}
        self._lock = asyncio.Lock()

    async def get(self, strategy: str) -> Orchestrator:
        async with self._lock:
            if strategy not in self._ready:
                orchestrator = self.factory(self.store, retrieval_strategy=strategy)
                await orchestrator.setup()
                self._ready[strategy] = orchestrator
            return self._ready[strategy]

    async def aclose(self) -> None:
        for orchestrator in self._ready.values():
            await orchestrator.aclose()


# (query, retrieval strategy, k) -> the top k passages in memory
Search = Callable[[str, str, int], Awaitable[list[Retrieved]]]


@dataclass
class Services:
    jobs: JobStore
    runner: JobRunner
    check_database: Callable[[], Awaitable[None]]
    close: Callable[[], Awaitable[None]]
    search: Search | None = None


async def default_services() -> Services:
    store = default_store
    await store.init_schema()
    jobs = PgJobStore(store)
    stale = await jobs.fail_unfinished("interrupted: the API restarted")
    if stale:
        log.warning("marked %d unfinished job(s) from an earlier process as failed", stale)
    orchestrators = Orchestrators(store)
    runner = JobRunner(
        jobs,
        orchestrators.get,
        max_concurrent=settings.api_max_concurrent_jobs,
        max_queued=settings.api_max_queued_jobs,
    )

    async def warm_up() -> None:
        # Load the default strategy's models now, so the first job doesn't wait.
        try:
            await orchestrators.get(default_strategy())
        except Exception:  # noqa: BLE001 - the first job will retry and report it
            log.exception("warming up the %s orchestrator failed", default_strategy())

    warming = asyncio.create_task(warm_up())

    async def check_database() -> None:
        pool = await store.connect()
        await pool.fetchval("SELECT 1")

    async def search(query: str, strategy: str, k: int) -> list[Retrieved]:
        orchestrator = await orchestrators.get(strategy)
        return (await orchestrator.retriever.retrieve(query, strategy, k)).chunks

    async def close() -> None:
        warming.cancel()
        await runner.aclose()
        await orchestrators.aclose()
        await store.close()

    return Services(jobs, runner, check_database, close, search)


def offered_strategies() -> list[str]:
    """The strategies this API offers (API_STRATEGIES; all when unset)."""
    wanted = {s.strip() for s in settings.api_strategies.split(",") if s.strip()}
    return [s for s in STRATEGIES if not wanted or s in wanted]


def default_strategy() -> str:
    """DEFAULT_STRATEGY if this API offers it, else the first strategy it offers."""
    offered = offered_strategies()
    return settings.default_strategy if settings.default_strategy in offered else offered[0]


def retrieval_strategies() -> list[str]:
    """The offered strategies that search memory (all but closed_book)."""
    return [s for s in offered_strategies() if s in RETRIEVAL_STRATEGIES]


class ResearchRequest(BaseModel):
    question: str = Field(min_length=1)
    strategy: str | None = Field(default=None, validate_default=True)

    @field_validator("question")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("the question is empty")
        if len(value) > settings.api_max_question_chars:
            raise ValueError(
                f"the question is {len(value)} characters; "
                f"at most {settings.api_max_question_chars} are allowed"
            )
        return value

    @field_validator("strategy")
    @classmethod
    def _offered_strategy(cls, value: str | None) -> str:
        if value is None:
            return default_strategy()
        if value not in offered_strategies():
            raise ValueError(f"unknown strategy {value!r}; expected one of {offered_strategies()}")
        return value


def sse(event: JobEvent) -> str:
    """One server-sent event: its id is the event's number within the job."""
    data = json.dumps({"t": event.t, **event.data})
    return f"id: {event.seq}\nevent: {event.type}\ndata: {data}\n\n"


def _last_event_id(value: str | None) -> int:
    try:
        return max(int(value or 0), 0)
    except ValueError:
        return 0


def _everyone(request: Request) -> str:
    return "everyone"


async def _rate_limited(request: Request, exc: RateLimitExceeded) -> Response:
    """429 with the limit's own message, and slowapi's Retry-After and X-RateLimit headers."""
    headers = _rate_limit_exceeded_handler(request, exc).headers
    keep = {
        k: v for k, v in headers.items() if k.lower().startswith(("retry-after", "x-ratelimit"))
    }
    return JSONResponse({"detail": exc.detail}, status_code=429, headers=keep)


def create_app(services: Callable[[], Awaitable[Services]] = default_services) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.services = await services()
        try:
            yield
        finally:
            await app.state.services.close()

    app = FastAPI(
        title="Deep Research Agent",
        summary="Multi-agent research with cited reports, as background jobs.",
        lifespan=lifespan,
    )
    # Per client IP, in this process's memory: each app counts on its own.
    limiter = Limiter(key_func=get_remote_address, headers_enabled=True)
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limited)

    def get_services(request: Request) -> Services:
        return request.app.state.services

    async def submit(body: ResearchRequest, request: Request, response: Response) -> dict:
        svc = get_services(request)
        try:
            job = await svc.runner.submit(body.question, body.strategy)
        except QueueFull as exc:
            raise HTTPException(503, str(exc), headers={"Retry-After": "30"}) from None
        response.headers["Location"] = f"/research/{job.id}"
        return job.to_dict() | {
            "links": {"self": f"/research/{job.id}", "stream": f"/research/{job.id}/stream"}
        }

    limited = limiter.limit(
        lambda: settings.api_rate_limit,
        error_message="Too many questions from your address",
    )(submit)
    if settings.api_global_rate_limit:
        limited = limiter.limit(
            settings.api_global_rate_limit,
            key_func=_everyone,
            error_message="The demo has answered as many questions as it can for now",
        )(limited)
    app.post("/research", status_code=202)(limited)

    async def _job_or_404(svc: Services, job_id: uuid.UUID):
        job = await svc.jobs.get(str(job_id))
        if job is None:
            raise HTTPException(404, f"no job {job_id}")
        return job

    @app.get("/research/{job_id}")
    async def get_job(job_id: uuid.UUID, request: Request) -> dict:
        return (await _job_or_404(get_services(request), job_id)).to_dict()

    @app.get("/research/{job_id}/stream")
    async def stream(
        job_id: uuid.UUID,
        request: Request,
        last_event_id: str | None = Header(default=None),
    ) -> StreamingResponse:
        svc = get_services(request)
        await _job_or_404(svc, job_id)
        return StreamingResponse(
            _events(svc, str(job_id), _last_event_id(last_event_id)),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/strategies")
    async def strategies() -> dict:
        return {"strategies": offered_strategies(), "default": default_strategy()}

    @app.get("/memory/search")
    async def search_memory(
        request: Request,
        q: str = Query(min_length=1, max_length=settings.api_max_question_chars),
        k: int = Query(5, ge=1, le=settings.overfetch_k),
        strategy: str | None = None,
    ) -> dict:
        svc = get_services(request)
        offered = retrieval_strategies()
        if svc.search is None or not offered:
            raise HTTPException(503, "memory search isn't available here")
        if strategy is None:
            strategy = default_strategy() if default_strategy() in offered else offered[0]
        elif strategy not in offered:
            raise HTTPException(422, f"unknown strategy {strategy!r}; expected one of {offered}")
        if not q.strip():
            raise HTTPException(422, "the query is empty")
        chunks = await svc.search(q.strip(), strategy, k)
        return {
            "query": q.strip(),
            "strategy": strategy,
            "results": [
                {
                    "chunk_id": c.chunk_id,
                    "content": c.content,
                    "source_url": c.source_url,
                    "source_title": c.source_title,
                    "score": c.score,
                }
                for c in chunks
            ],
        }

    @app.get("/health")
    async def health(request: Request):
        svc = get_services(request)
        try:
            await svc.check_database()
            jobs = await svc.jobs.counts()
        except Exception as exc:  # noqa: BLE001 - report it, don't crash the probe
            log.warning("health check failed: %r", exc)
            return JSONResponse({"status": "unavailable", "database": "unreachable"}, 503)
        return {"status": "ok", "database": "ok", "jobs": jobs}

    return app


async def _events(svc: Services, job_id: str, after: int) -> AsyncIterator[str]:
    """The job's events after `after`, as they happen, up to the terminal one."""
    finished_seen = False
    while True:
        changed = svc.runner.changed(job_id)  # before reading, so no event slips by
        events = await svc.jobs.events(job_id, after)
        for event in events:
            yield sse(event)
            after = event.seq
            if event.type in TERMINAL_EVENTS:
                return
        if finished_seen and not events:
            return  # finished without a terminal event: nothing more will come
        try:
            await asyncio.wait_for(changed.wait(), KEEPALIVE_S)
        except TimeoutError:
            yield ": keep-alive\n\n"
            job = await svc.jobs.get(job_id)
            finished_seen = job is None or job.status in ("done", "failed")


app = create_app()
