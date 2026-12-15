"""
Orchestrator — the brain.

Runs the planner, then executes worker agents respecting the dependency graph:
independent sub-questions run concurrently; dependent ones wait for their
prerequisites. Finally the synthesizer produces a grounded, cited report. The
whole run shares one CostTracker so you get per-query token/$ totals.

The `retrieval_strategy` argument is what makes this benchmarkable: run the
exact same pipeline with "dense_only", "hybrid", "rerank" and compare scores.
"closed_book" is the no-retrieval baseline: the model answers from its own
knowledge, with no planner, search or memory. It shows how much retrieval
adds at all.

Each LLM role (planner, grader, synthesizer) has its own model, set in
settings (src/models/roles.py); `llm` overrides them all with one model.

`mode` is the workers' mode (see worker.py): "live" for normal use, "build"
while building a frozen corpus, "frozen" for benchmarks on one. `plans` maps a
question to the plan saved when its corpus was built; such a question skips
the planner, so every strategy researches exactly the same sub-questions.

RESEARCH_EFFORT decides how much research a question gets: "full" plans
sub-questions, "single" searches once for the question itself, and "auto" has a
classifier (src/agents/effort.py) pick. Corpus builds always do the full
research.

`run(query, scope=...)` sets what a question may read: "web" (the default),
"docs" (the user's documents, no web) or "both" (src/agents/worker.py). With
"both" there is no research loop: its gap finder reads the draft, documents
included, and what it asks next would be searched on the web.

With MAX_ITERATIONS above 1 the run is a research loop: after each report, a
gap finder (src/agents/gaps.py) lists what it still doesn't answer as new
sub-questions; they are researched and the report is written again, until no
gaps remain, MAX_TOTAL_SUBQUESTIONS is reached or the iterations run out.
Every report before the last is kept as a draft, so one run shows what each
iteration added.

`run(query, on_event=...)` reports progress as it goes, for the API's live
stream: `plan_ready` (the effort and the sub-questions), `worker_done` (one per sub-question,
as each finishes), `synthesis_started`, and, for each further iteration,
`gaps_found` (its new sub-questions) followed by their `worker_done` events and
another `synthesis_started`; then exactly one of `report_ready` or `error`.
Each event carries the seconds since the run started. The handler may be sync
or async; if it raises, the error is logged and the run carries on.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from src.agents.effort import Effort, choose_effort
from src.agents.gaps import find_gaps
from src.agents.planner import Plan, SubQuestion, fallback_plan, plan_query
from src.agents.synthesizer import Report, researched, synthesize
from src.agents.verifier import load_nli, verify
from src.agents.worker import (
    SCOPES,
    WORKER_MODES,
    FetchForbidden,
    SourceUnavailable,
    Worker,
    WorkerResult,
)
from src.config import settings
from src.memory.retrieval import RETRIEVAL_STRATEGIES, Retriever, load_reranker
from src.memory.store import MemoryStore
from src.memory.store import store as default_store
from src.models.embeddings import EmbeddingClient
from src.models.llm import LLMClient
from src.models.roles import RoleModels
from src.observability import (
    BudgetExceeded,
    CostTracker,
    root_span,
    run_spans,
    span,
    stage_timings,
    trace_id_hex,
    traced,
)

log = logging.getLogger(__name__)


STRATEGIES = ("closed_book", *RETRIEVAL_STRATEGIES)


def default_strategy() -> str:
    """The strategy used when none is named: DEFAULT_STRATEGY in settings."""
    return settings.default_strategy


_CLOSED_BOOK_PROMPT = (Path(__file__).parent / "agents" / "prompts" / "closed_book.txt").read_text()


EVENT_TYPES = (
    "plan_ready",
    "worker_done",
    "synthesis_started",
    "gaps_found",
    "report_ready",
    "error",
)
TERMINAL_EVENTS = ("report_ready", "error")


@dataclass(frozen=True)
class ProgressEvent:
    type: str  # one of EVENT_TYPES
    data: dict
    t: float  # seconds since the run started


EventHandler = Callable[[ProgressEvent], Awaitable[None] | None]


class _Emitter:
    """Sends a run's events to its handler; a broken handler never breaks the run."""

    def __init__(self, handler: EventHandler | None = None):
        self.handler = handler
        self.start = time.perf_counter()

    async def __call__(self, type_: str, **data) -> None:
        if self.handler is None:
            return
        event = ProgressEvent(type_, data, round(time.perf_counter() - self.start, 3))
        try:
            out = self.handler(event)
            if inspect.isawaitable(out):
                await out
        except Exception:  # noqa: BLE001 - progress reporting is best effort
            log.exception("progress handler failed on %s", type_)


@dataclass
class Draft:
    """A report written before the loop's last iteration."""

    iteration: int  # 1: the report on the planner's sub-questions
    report: Report
    subquestions: int  # sub-questions researched so far
    seconds: float  # since the run started
    cost: dict  # the run's cost so far


@dataclass
class RunResult:
    query: str
    plan: Plan
    worker_results: list[WorkerResult]
    report: Report
    cost: dict
    strategy: str
    error: str | None = None
    trace_id: str | None = None
    timings: dict = field(default_factory=dict)  # stage -> wall_s, busy_s, count
    # Reports before the last iteration's, oldest first (MAX_ITERATIONS > 1).
    drafts: list[Draft] = field(default_factory=list)
    # How much research it got: one search, or planned. None: closed book.
    effort: Effort | None = None
    scope: str = "web"  # what it could read: web, docs or both

    @property
    def iterations(self) -> int:
        return len(self.drafts) + 1


class Orchestrator:
    def __init__(
        self,
        store: MemoryStore | None = None,
        provider: str | None = None,
        retrieval_strategy: str | None = None,
        *,
        embedder: EmbeddingClient | None = None,
        llm: LLMClient | None = None,
        models: RoleModels | None = None,
        mode: str = "live",
        plans: Mapping[str, Plan] | None = None,
    ):
        if retrieval_strategy is None:
            retrieval_strategy = default_strategy()
        if retrieval_strategy not in STRATEGIES:
            raise ValueError(
                f"unknown strategy {retrieval_strategy!r}; expected one of {STRATEGIES}"
            )
        if mode not in WORKER_MODES:
            raise ValueError(f"unknown mode {mode!r}; expected one of {WORKER_MODES}")
        self.strategy = retrieval_strategy
        self.mode = mode
        self.plans = plans
        self.store = store or default_store
        # A model per role (src/models/roles.py); `llm` puts one model in every role.
        if models is None:
            models = RoleModels.same(llm) if llm is not None else RoleModels.from_settings(provider)
        self.models = models
        if self.closed_book:
            # No retrieval: don't load the embedding model at all.
            self.embedder = embedder
            self.retriever = None
        else:
            self.embedder = embedder or EmbeddingClient()
            self.retriever = Retriever(self.store, self.embedder)

    @property
    def closed_book(self) -> bool:
        return self.strategy == "closed_book"

    async def aclose(self) -> None:
        """Close the model clients' connections. The store may be shared; close it yourself."""
        await self.models.aclose()

    async def setup(self):
        if self.closed_book:
            return  # never touches the database
        await self.store.init_schema()
        await self.store.check_embedding_model(self.embedder.model_name)
        # The local LLM loads first, so it isn't squeezed into what the
        # embedder and reranker leave of the GPU (src/models/gpu.py).
        await self.models.preload()
        await asyncio.to_thread(self.embedder.place)
        if self.strategy == "rerank":
            # Load it now, so a broken reranker fails before the first question,
            # and in a thread: loading takes seconds and would stall the event loop.
            await asyncio.to_thread(load_reranker)
        if settings.verify_claims:
            await asyncio.to_thread(load_nli)  # likewise: fail early, off the event loop

    def check_scope(self, scope: str) -> None:
        if scope not in SCOPES:
            raise ValueError(f"unknown scope {scope!r}; expected one of {SCOPES}")
        if scope != "web" and (self.closed_book or self.mode != "live"):
            what = "closed_book reads nothing" if self.closed_book else f"a {self.mode} run"
            raise ValueError(f"scope {scope!r} needs a live run with retrieval ({what})")

    async def run(
        self, query: str, on_event: EventHandler | None = None, scope: str = "web"
    ) -> RunResult:
        """One question, as its own trace: the result carries the trace id and
        the time spent in each stage (src/observability.py). `on_event` gets
        the progress events listed in the module docstring."""
        self.check_scope(scope)
        emit = _Emitter(on_event)
        attributes = {"strategy": self.strategy, "mode": self.mode, "scope": scope}
        with root_span("run", question=query, **attributes) as root:
            trace_id = root.get_span_context().trace_id
            run_spans.watch(trace_id)
            try:
                result = await self._run(query, emit, scope)
            except BaseException as exc:
                run_spans.pop(trace_id)
                if isinstance(exc, Exception):  # not on cancellation
                    await emit("error", message=str(exc) or type(exc).__name__)
                raise
        result.scope = scope
        result.trace_id = trace_id_hex(root)
        result.timings = stage_timings(run_spans.pop(trace_id))
        if result.error:
            await emit("error", message=result.error)
        else:
            await emit("report_ready", n_sources=len(result.report.sources))
        return result

    async def _run(self, query: str, emit: _Emitter, scope: str = "web") -> RunResult:
        cost = CostTracker()
        plan = Plan(subquestions=[])
        worker_results: list[WorkerResult] = []
        effort: Effort | None = None
        try:
            if self.closed_book:
                await emit("synthesis_started", n_chunks=0)
                report = await self._answer_closed_book(query, cost)
                return RunResult(query, plan, [], report, cost.summary(), self.strategy)
            effort = await self.effort(query, cost)
            plan = fallback_plan(query) if effort == "single" else await self.plan(query, cost)
            await emit(
                "plan_ready",
                effort=effort,
                subquestions=[
                    {"id": sq.id, "question": sq.question, "depends_on": list(sq.depends_on)}
                    for sq in plan.subquestions
                ],
            )
            worker_results = await self.run_workers(plan, cost, emit, scope)
            report = await self._write(query, worker_results, cost, emit)
            drafts: list[Draft] = []
            iterations = 1 if scope == "both" else settings.max_iterations
            for iteration in range(2, iterations + 1):
                room = settings.max_total_subquestions - len(plan.subquestions)
                with span("gaps", iteration=iteration):
                    gaps = await find_gaps(
                        query,
                        report.text,
                        researched(worker_results),
                        self.models.planner,
                        cost,
                        max_gaps=min(settings.max_subquestions, room),
                    )
                if not gaps:
                    break
                drafts.append(
                    Draft(
                        iteration - 1,
                        report,
                        len(plan.subquestions),
                        round(time.perf_counter() - emit.start, 3),
                        cost.summary(),
                    )
                )
                new = [
                    SubQuestion(id=f"i{iteration}q{n}", question=gap.question)
                    for n, gap in enumerate(gaps, 1)
                ]
                plan.subquestions.extend(new)
                await emit(
                    "gaps_found",
                    iteration=iteration,
                    subquestions=[
                        {"id": sq.id, "question": sq.question, "reason": gap.reason}
                        for sq, gap in zip(new, gaps, strict=True)
                    ],
                )
                worker_results += await self.run_workers(Plan(subquestions=new), cost, emit, scope)
                report = await self._write(query, worker_results, cost, emit)
            return RunResult(
                query,
                plan,
                worker_results,
                report,
                cost.summary(),
                self.strategy,
                drafts=drafts,
                effort=effort,
            )
        except BudgetExceeded as exc:
            return RunResult(
                query,
                plan,
                worker_results,
                Report(text=f"Stopped: {exc}", sources=[]),
                cost.summary(),
                self.strategy,
                error=str(exc),
                effort=effort,
            )

    async def _write(
        self, query: str, worker_results: list[WorkerResult], cost: CostTracker, emit: _Emitter
    ) -> Report:
        """The report on everything researched so far, claims checked if VERIFY_CLAIMS."""
        await emit("synthesis_started", n_chunks=sum(len(wr.chunks) for wr in worker_results))
        report = await synthesize(query, worker_results, self.models.synth, cost)
        if settings.verify_claims:
            report = await verify(report)
        return report

    async def effort(self, query: str, cost: CostTracker) -> Effort:
        """How much research this question gets (RESEARCH_EFFORT)."""
        if self.mode == "build":  # a corpus needs every sub-question's pages
            return "full"
        if settings.research_effort != "auto":
            return settings.research_effort
        with span("effort"):
            choice = await choose_effort(query, self.models.planner, cost)
        log.info("effort %s: %s", choice.effort, choice.reason)
        return choice.effort

    async def plan(self, query: str, cost: CostTracker) -> Plan:
        """The saved plan for this question, if there are saved plans; else the planner's."""
        if self.plans is None:
            with span("plan"):
                return await plan_query(query, self.models.planner, cost)
        if query not in self.plans:
            raise KeyError(f"no saved plan for {query!r}")
        return self.plans[query].model_copy(deep=True)

    @traced("synthesize", closed_book=True)
    async def _answer_closed_book(self, query: str, cost: CostTracker) -> Report:
        resp = await self.models.synth.generate(
            query,
            system=f"{_CLOSED_BOOK_PROMPT}\nToday's date: {settings.today_iso()}",
            temperature=0.1,
            max_tokens=settings.synth_max_output_tokens,
        )
        cost.record_llm(resp)
        return Report(text=resp.text, sources=[])

    async def run_workers(
        self,
        plan: Plan,
        cost: CostTracker,
        emit: _Emitter | None = None,
        scope: str = "web",
    ) -> list[WorkerResult]:
        """Run sub-questions in dependency waves; each wave runs concurrently.

        A worker that raises is logged and replaced by an empty result with a
        note, so one bad sub-question doesn't sink the report. BudgetExceeded
        is different: it cancels the rest of the wave and ends the run, and so
        do FetchForbidden (the frozen-corpus guarantee is broken) and
        SourceUnavailable (a corpus build lost its web search). Each finished
        sub-question is reported as a `worker_done` event.
        """
        emit = emit or _Emitter()
        worker = Worker(
            self.store,
            self.retriever,
            self.embedder,
            self.models.grader,
            cost,
            self.strategy,
            mode=self.mode,
            scope=scope,
        )
        results: dict[str, WorkerResult] = {}
        by_id = {sq.id: sq for sq in plan.subquestions}
        pending = set(by_id)

        async def guarded(sid: str, prior: list[WorkerResult]) -> WorkerResult:
            question = by_id[sid].question
            try:
                result = await worker.run(question, prior)
            except (BudgetExceeded, FetchForbidden, SourceUnavailable):
                raise
            except Exception as exc:  # noqa: BLE001 - isolate one sub-question's failure
                log.exception("worker failed on %r", question)
                result = WorkerResult(
                    question, chunks=[], notes=[f"worker failed: {exc!r}"], failed=True
                )
            done.append(sid)
            await emit(
                "worker_done",
                id=sid,
                question=question,
                n_chunks=len(result.chunks),
                n_docs=result.n_docs,
                used_memory_only=result.used_memory_only,
                failed=result.failed,
                done=len(done),
                total=len(by_id),
            )
            return result

        done: list[str] = []

        # Topological waves: each pass runs every sub-question whose deps are done.
        while pending:
            ready = [sid for sid in pending if all(dep in results for dep in by_id[sid].depends_on)]
            if not ready:  # dependency cycle safety valve -> run the rest flat
                ready = list(pending)
            ready.sort(key=list(by_id).index)  # plan order, for reproducible logs
            try:
                # TaskGroup, not gather: when one task raises (only BudgetExceeded
                # gets past `guarded`), the others are cancelled instead of
                # running on and spending tokens in the background.
                async with asyncio.TaskGroup() as group:
                    tasks = {
                        sid: group.create_task(
                            guarded(
                                sid,
                                [results[dep] for dep in by_id[sid].depends_on if dep in results],
                            )
                        )
                        for sid in ready
                    }
            except* (BudgetExceeded, FetchForbidden, SourceUnavailable) as group_error:
                raise group_error.exceptions[0] from None
            for sid, task in tasks.items():
                results[sid] = task.result()
                pending.discard(sid)

        return [results[sq.id] for sq in plan.subquestions]


async def _demo():
    """`python -m src.orchestrator "your question" [strategy]` for a quick end-to-end test."""
    import sys

    from src.logging_setup import configure_logging

    configure_logging()
    query = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "What is Reciprocal Rank Fusion and why is it used in hybrid search?"
    )
    strategy = sys.argv[2] if len(sys.argv) > 2 else default_strategy()
    orch = Orchestrator(retrieval_strategy=strategy)
    await orch.setup()
    result = await orch.run(query)
    print("\n=== PLAN ===")
    for sq in result.plan.subquestions:
        print(f"  {sq.id}: {sq.question}  (deps={sq.depends_on})")
    print("\n=== REPORT ===\n")
    print(result.report.text)
    print("\n=== COST ===")
    print(result.cost)
    await orch.store.close()
    await orch.aclose()


if __name__ == "__main__":
    asyncio.run(_demo())
