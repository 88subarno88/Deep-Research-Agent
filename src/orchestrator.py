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
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from src.agents.planner import Plan, plan_query
from src.agents.synthesizer import Report, synthesize
from src.agents.worker import (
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
DEFAULT_STRATEGY = "hybrid"

_CLOSED_BOOK_PROMPT = (Path(__file__).parent / "agents" / "prompts" / "closed_book.txt").read_text()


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


class Orchestrator:
    def __init__(
        self,
        store: MemoryStore | None = None,
        provider: str | None = None,
        retrieval_strategy: str = DEFAULT_STRATEGY,
        *,
        embedder: EmbeddingClient | None = None,
        llm: LLMClient | None = None,
        models: RoleModels | None = None,
        mode: str = "live",
        plans: Mapping[str, Plan] | None = None,
    ):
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

    async def run(self, query: str) -> RunResult:
        """One question, as its own trace: the result carries the trace id and
        the time spent in each stage (src/observability.py)."""
        with root_span("run", strategy=self.strategy, mode=self.mode, question=query) as root:
            trace_id = root.get_span_context().trace_id
            run_spans.watch(trace_id)
            try:
                result = await self._run(query)
            except BaseException:
                run_spans.pop(trace_id)
                raise
        result.trace_id = trace_id_hex(root)
        result.timings = stage_timings(run_spans.pop(trace_id))
        return result

    async def _run(self, query: str) -> RunResult:
        cost = CostTracker()
        plan = Plan(subquestions=[])
        worker_results: list[WorkerResult] = []
        try:
            if self.closed_book:
                report = await self._answer_closed_book(query, cost)
                return RunResult(query, plan, [], report, cost.summary(), self.strategy)
            plan = await self.plan(query, cost)
            worker_results = await self.run_workers(plan, cost)
            report = await synthesize(query, worker_results, self.models.synth, cost)
            return RunResult(query, plan, worker_results, report, cost.summary(), self.strategy)
        except BudgetExceeded as exc:
            return RunResult(
                query,
                plan,
                worker_results,
                Report(text=f"Stopped: {exc}", sources=[]),
                cost.summary(),
                self.strategy,
                error=str(exc),
            )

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
            system=_CLOSED_BOOK_PROMPT,
            temperature=0.1,
            max_tokens=settings.synth_max_output_tokens,
        )
        cost.record_llm(resp)
        return Report(text=resp.text, sources=[])

    async def run_workers(self, plan: Plan, cost: CostTracker) -> list[WorkerResult]:
        """Run sub-questions in dependency waves; each wave runs concurrently.

        A worker that raises is logged and replaced by an empty result with a
        note, so one bad sub-question doesn't sink the report. BudgetExceeded
        is different: it cancels the rest of the wave and ends the run, and so
        do FetchForbidden (the frozen-corpus guarantee is broken) and
        SourceUnavailable (a corpus build lost its web search).
        """
        worker = Worker(
            self.store,
            self.retriever,
            self.embedder,
            self.models.grader,
            cost,
            self.strategy,
            mode=self.mode,
        )
        results: dict[str, WorkerResult] = {}
        by_id = {sq.id: sq for sq in plan.subquestions}
        pending = set(by_id)

        async def guarded(question: str, prior: list[WorkerResult]) -> WorkerResult:
            try:
                return await worker.run(question, prior)
            except (BudgetExceeded, FetchForbidden, SourceUnavailable):
                raise
            except Exception as exc:  # noqa: BLE001 - isolate one sub-question's failure
                log.exception("worker failed on %r", question)
                return WorkerResult(
                    question, chunks=[], notes=[f"worker failed: {exc!r}"], failed=True
                )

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
                                by_id[sid].question,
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
    strategy = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_STRATEGY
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
