"""
Runs research jobs in the background, a bounded number at a time.

An asyncio task per job, behind a semaphore: with one local GPU, two questions
at once only make both slower, so the default is one (API_MAX_CONCURRENT_JOBS).
No Celery or Arq: one process holds the models anyway, and jobs live in
Postgres, so a separate queue would add a broker without adding durability
(docs/adr/0005-api-and-jobs.md).

Each job's progress events are stored as they come (src/api/jobs.py) and
wake the streams waiting on that job. The terminal event, `report_ready` or
`error`, is stored only after the job's result, so a client that sees it can
fetch the finished job straight away.
"""

from __future__ import annotations

import asyncio
import logging
import weakref
from collections.abc import Awaitable, Callable

from src.api.jobs import Job, JobStore
from src.orchestrator import TERMINAL_EVENTS, Orchestrator, ProgressEvent, RunResult

log = logging.getLogger(__name__)

# strategy -> a set-up orchestrator for it
OrchestratorFor = Callable[[str], Awaitable[Orchestrator]]


class QueueFull(RuntimeError):
    pass


def result_payload(result: RunResult) -> dict:
    """What a finished job returns: the report and how it was made, no passage text."""
    return {
        "answer": result.report.text,
        "sources": result.report.sources,
        # Each sentence's check (VERIFY_CLAIMS), or None when it's off.
        "verification": (
            result.report.verification.to_dict() if result.report.verification else None
        ),
        "strategy": result.strategy,
        "plan": [
            {"id": sq.id, "question": sq.question, "depends_on": list(sq.depends_on)}
            for sq in result.plan.subquestions
        ],
        "workers": [
            {
                "sub_question": wr.sub_question,
                "n_chunks": len(wr.chunks),
                "n_docs": wr.n_docs,
                "used_memory_only": wr.used_memory_only,
                "retries": wr.retries,
                "failed": wr.failed,
            }
            for wr in result.worker_results
        ],
        "cost": result.cost,
        "timings": result.timings,
        "trace_id": result.trace_id,
        # Reports written (MAX_ITERATIONS); the plan includes the later ones' gaps.
        "iterations": result.iterations,
        # "single" (one search) or "full" (planned); RESEARCH_EFFORT.
        "effort": result.effort,
        "scope": result.scope,
    }


class JobRunner:
    def __init__(
        self,
        jobs: JobStore,
        orchestrator_for: OrchestratorFor,
        *,
        max_concurrent: int = 1,
        max_queued: int = 20,
    ):
        self.jobs = jobs
        self.orchestrator_for = orchestrator_for
        self.max_queued = max_queued
        self._slots = asyncio.Semaphore(max_concurrent)
        self._tasks: dict[str, asyncio.Task] = {}
        # job id -> an Event set at its next progress event. Weak, so a job
        # nobody is watching leaves nothing behind.
        self._changed: weakref.WeakValueDictionary[str, asyncio.Event] = (
            weakref.WeakValueDictionary()
        )

    @property
    def in_flight(self) -> int:
        """Jobs queued or running in this process."""
        return len(self._tasks)

    async def submit(self, question: str, strategy: str, scope: str = "web") -> Job:
        if self.in_flight >= self.max_queued:
            raise QueueFull(f"{self.in_flight} jobs already waiting; try again later")
        job = await self.jobs.create(question, strategy, scope)
        task = asyncio.create_task(self._run(job), name=f"job {job.id}")
        self._tasks[job.id] = task
        task.add_done_callback(lambda _: self._tasks.pop(job.id, None))
        return job

    def changed(self, job_id: str) -> asyncio.Event:
        """An Event set at the job's next progress event. Take it *before*
        reading the events already stored, so none can slip in between."""
        event = self._changed.get(job_id)
        if event is None:
            event = asyncio.Event()
            self._changed[job_id] = event
        return event

    def _notify(self, job_id: str) -> None:
        event = self._changed.pop(job_id, None)
        if event is not None:
            event.set()

    async def _record(self, job_id: str, event: ProgressEvent) -> None:
        await self.jobs.add_event(job_id, event.type, event.data, event.t)
        self._notify(job_id)

    async def _run(self, job: Job) -> None:
        terminal: list[ProgressEvent] = []

        async def on_event(event: ProgressEvent) -> None:
            if event.type in TERMINAL_EVENTS:
                terminal.append(event)  # stored after the result, below
            else:
                await self._record(job.id, event)

        payload: dict | None = None
        try:
            async with self._slots:  # queued until a slot is free
                await self.jobs.start(job.id)
                orchestrator = await self.orchestrator_for(job.strategy)
                result = await orchestrator.run(job.question, on_event, scope=job.scope)
        except asyncio.CancelledError:  # shutdown, queued or running
            error = "the server shut down before the job finished"
            await self._close(job.id, None, error, ProgressEvent("error", {"message": error}, 0))
            raise
        except Exception as exc:  # noqa: BLE001 - one job's failure is its own
            log.exception("job %s failed", job.id)
            error = str(exc) or type(exc).__name__
        else:
            payload, error = result_payload(result), result.error
        if not terminal:  # e.g. the orchestrator's setup failed before the run began
            terminal.append(ProgressEvent("error", {"message": error or "no result"}, 0))
        await self._close(job.id, payload, error, terminal[-1])

    async def _close(
        self, job_id: str, result: dict | None, error: str | None, last: ProgressEvent
    ) -> None:
        await self.jobs.finish(job_id, result, error)
        await self._record(job_id, last)

    async def aclose(self) -> None:
        """Cancel the jobs still in flight; each is marked failed."""
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
