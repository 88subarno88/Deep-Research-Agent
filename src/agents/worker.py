"""
Worker agent: research ONE sub-question.

Flow (a corrective-RAG loop):
  1. Memory-first: retrieve from the store; if enough strong matches come from
     pages fetched recently, but before this question started, and the grader
     finds them sufficient, skip the web.
  2. Else fetch -> chunk -> embed -> write back to memory, then retrieve.
     Fetch prefers Tavily's server-side content (raw_content), adds Wikipedia +
     arXiv (full text where arXiv has an HTML version) as reliable sources,
     and only scrapes URLs Tavily didn't extract.
     If Tavily is unavailable (no key, quota, timeout), Wikipedia and arXiv
     carry on alone.
  3. Grade the context; if weak, rewrite the query and retry (bounded). A
     retry's passages are added to the earlier attempts', not swapped in.
  4. Return the chunks, and the last verdict, for the synthesizer.

Modes:
  live    the loop above (the default)
  build   building a frozen corpus: always fetch, even when memory already has
          good matches, so every sub-question's pages end up in the corpus.
          Tavily failing (no key, quota used up) stops the build instead of
          quietly building the rest of the corpus without web pages
  frozen  benchmarking on a frozen corpus: retrieve from memory only. No web,
          no grading, no rewritten queries, so two strategies see the same
          corpus and differ only in how they rank it. The corrective loop's
          pages are in the corpus already: the build ran it.

Scopes (what a live question may read; src/memory/documents.py):
  web     the loop above, on web pages only (the default)
  docs    the user's documents only: the same grade-and-retry loop, but every
          search stays in the database. Nothing is sent to a search engine
  both    the web loop, then the documents' best passages added to it. The web
          loop never sees them: its queries are rewritten from what it read, so
          a document's text could otherwise end up in a web search
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

from pydantic import BaseModel

from src.config import settings
from src.memory.chunker import chunk_text
from src.memory.retrieval import Retriever
from src.memory.store import MemoryStore, Retrieved, content_hash
from src.models.embeddings import EmbeddingClient
from src.models.llm import LLMClient
from src.observability import BudgetExceeded, CostTracker, span
from src.tools.scrape import scrape_many
from src.tools.search import (
    SearchResult,
    arxiv_full_text,
    arxiv_search,
    tavily_search,
    wikipedia_search,
)

log = logging.getLogger(__name__)

_GRADER_PROMPT = (Path(__file__).parent / "prompts" / "worker_grader.txt").read_text()
_DOCS_GRADER_PROMPT = (Path(__file__).parent / "prompts" / "worker_grader_docs.txt").read_text()
_PRIOR_PROMPT = (Path(__file__).parent / "prompts" / "query_rewrite.txt").read_text()

# What a dependent sub-question's query rewrite sees of each prerequisite.
PRIOR_CHUNKS = 3
PRIOR_CHUNK_CHARS = 500


class PriorQuery(BaseModel):
    """A dependent sub-question's search query, written from earlier findings."""

    query: str


class GraderVerdict(BaseModel):
    """The grader's reply: are the passages enough, and if not, what to search."""

    sufficient: bool
    reasoning: str
    rewritten_query: str  # empty when sufficient


class DocsVerdict(BaseModel):
    """The grader's reply on the user's documents: the reason comes first.

    A verdict written before its reason was almost always "insufficient" on
    documents, where one page holds the answer and the rest is off-topic
    (docs/adr/0010-own-documents.md).
    """

    reasoning: str
    sufficient: bool
    rewritten_query: str


_warned: set[str] = set()


def _warn_once(message: str) -> None:
    if message not in _warned:
        _warned.add(message)
        log.warning(message)


WORKER_MODES = ("live", "build", "frozen")


SCOPES = ("web", "docs", "both")


class FetchForbidden(RuntimeError):
    """Something tried to reach the web in frozen mode."""


class SourceUnavailable(RuntimeError):
    """A corpus build lost its web search; the build must stop, not degrade."""


@dataclass
class WorkerResult:
    sub_question: str
    chunks: list[Retrieved]
    used_memory_only: bool = False
    retries: int = 0
    notes: list[str] = field(default_factory=list)
    queries: list[str] = field(default_factory=list)  # every query sent to the web
    failed: bool = False  # the worker raised; the answer is written without it
    # The query written from prerequisite findings (DEPENDENCY_PASSING), if
    # it differs from the sub-question.
    prior_query: str | None = None
    # The grader's last verdict on the chunks; None when nothing graded them
    # (frozen mode, a failed worker). The synthesizer is told which
    # sub-questions the search may have missed.
    sufficient: bool | None = None

    @property
    def n_docs(self) -> int:
        """How many of the chunks come from the user's documents."""
        return sum(c.namespace == "docs" for c in self.chunks)


def _merge(new: list[Retrieved], earlier: list[Retrieved]) -> list[Retrieved]:
    """The latest attempt's chunks, then earlier attempts' chunks not among them."""
    ids = {c.chunk_id for c in new}
    return [*new, *(c for c in earlier if c.chunk_id not in ids)]


class Worker:
    def __init__(
        self,
        store: MemoryStore,
        retriever: Retriever,
        embedder: EmbeddingClient,
        llm: LLMClient,
        cost: CostTracker,
        retrieval_strategy: str = "hybrid",
        mode: str = "live",
        scope: str = "web",
    ):
        if mode not in WORKER_MODES:
            raise ValueError(f"unknown worker mode {mode!r}; expected one of {WORKER_MODES}")
        if scope not in SCOPES:
            raise ValueError(f"unknown scope {scope!r}; expected one of {SCOPES}")
        if scope != "web" and mode != "live":
            raise ValueError(f"{mode} runs read the corpus only, not documents")
        self.store = store
        self.retriever = retriever
        self.embedder = embedder
        self.llm = llm
        self.cost = cost
        self.strategy = retrieval_strategy
        self.mode = mode
        self.scope = scope
        # Every URL this worker's searches returned. One Worker serves one
        # question, so these are the pages fetched for it: they don't count as
        # memory, or a dependent sub-question would answer from the pages its
        # own question's first wave had just stored.
        self.fetched_urls: set[str] = set()

    async def run(self, sub_question: str, prior: Sequence[WorkerResult] = ()) -> WorkerResult:
        """Research one sub-question. `prior` holds the results of the
        sub-questions it depends on; with DEPENDENCY_PASSING on, their
        findings shape its first search query."""
        with span("worker", sub_question=sub_question, mode=self.mode):
            return await self._run(sub_question, prior)

    async def _run(self, sub_question: str, prior: Sequence[WorkerResult] = ()) -> WorkerResult:
        result = WorkerResult(sub_question=sub_question, chunks=[])
        query = sub_question
        if self.scope == "both":  # this query goes to the web: web findings only
            prior = [
                replace(p, chunks=[c for c in p.chunks if c.namespace == "web"]) for p in prior
            ]
        prior = [p for p in prior if p.chunks]
        if settings.dependency_passing and prior:
            query = await self._query_from_prior(sub_question, prior)
            if query != sub_question:
                result.prior_query = query
                result.notes.append(f"query from earlier findings -> '{query[:80]}'")

        if self.mode == "frozen":
            result.used_memory_only = True
            result.chunks = (await self.retriever.retrieve(query, strategy=self.strategy)).chunks
            return result
        if self.scope == "docs":
            return await self._search_documents(sub_question, query, result)

        await self._search_web(sub_question, query, result)
        if self.scope == "both":
            found = await self.retriever.retrieve(
                sub_question, strategy=self.strategy, namespace="docs"
            )
            result.chunks = _merge(result.chunks, found.chunks)
            if found.chunks and not result.sufficient:
                # The documents may hold what the web lacked. Only the verdict
                # is used; its rewritten query, written from both, goes nowhere.
                grade = await self._grade(sub_question, result.chunks, docs=True)
                result.sufficient = grade.sufficient
        return result

    async def _search_documents(
        self, sub_question: str, query: str, result: WorkerResult
    ) -> WorkerResult:
        """The corrective loop on the user's documents: no web, no writes."""
        for attempt in range(settings.max_corrective_retries + 1):
            found = await self.retriever.retrieve(query, strategy=self.strategy, namespace="docs")
            result.chunks = _merge(found.chunks, result.chunks)
            grade = await self._grade(sub_question, result.chunks, docs=True)
            result.sufficient = grade.sufficient
            if grade.sufficient or attempt == settings.max_corrective_retries:
                break
            result.retries += 1
            query = grade.rewritten_query.strip() or query
            result.notes.append(f"corrective retry in the documents -> '{query[:60]}'")
        return result

    async def _search_web(
        self, sub_question: str, query: str, result: WorkerResult
    ) -> WorkerResult:
        """Memory first, then the web with the corrective loop."""
        # 1) Memory-first check (skipped when building a corpus: every
        #    sub-question must fetch its own pages).
        if self.mode == "live" and await self._memory_is_enough(sub_question, query, result):
            return result

        # 2) Fetch what's missing, then 3) grade + corrective retry.
        for attempt in range(settings.max_corrective_retries + 1):
            result.queries.append(query)
            result.notes.extend(await self._fetch_and_store(query))
            retrieved = await self.retriever.retrieve(query, strategy=self.strategy)
            # A retry adds to what earlier attempts found: its query is a
            # rewrite, and the first query's passages may hold part of the answer.
            result.chunks = _merge(retrieved.chunks, result.chunks)

            grade = await self._grade(sub_question, result.chunks)
            result.sufficient = grade.sufficient
            if grade.sufficient or attempt == settings.max_corrective_retries:
                if not grade.sufficient:
                    result.notes.append("retries exhausted; using best available context")
                break

            # Corrective step: rewrite and retry.
            result.retries += 1
            query = grade.rewritten_query.strip() or query
            result.notes.append(f"corrective retry -> '{query[:60]}'")

        return result

    async def _memory_is_enough(self, sub_question: str, query: str, result: WorkerResult) -> bool:
        """Answer from memory if it holds RETRIEVAL_K strong matches from pages
        fetched within MEMORY_MAX_AGE_DAYS, none of them fetched for this
        question, and the grader finds the passages sufficient. Fills in
        `result` and returns True if so."""
        hits = await self.retriever.retrieve(query, strategy="dense_only")
        strong = [
            c
            for c in hits.chunks
            if c.score >= settings.memory_hit_threshold and c.source_url not in self.fetched_urls
        ]
        if len(strong) < settings.retrieval_k:
            return False
        with span("store", op="fresh_urls"):
            recent = await self.store.fresh_urls(
                sorted({c.source_url for c in strong if c.source_url}),
                settings.memory_max_age_days,
            )
        if sum(c.source_url in recent for c in strong) < settings.retrieval_k:
            result.notes.append("memory matches are too old; searching the web")
            return False
        full = await self.retriever.retrieve(query, strategy=self.strategy)
        grade = await self._grade(sub_question, full.chunks)
        if not grade.sufficient:
            result.notes.append("memory matches graded insufficient; searching the web")
            return False
        result.used_memory_only = True
        result.sufficient = True
        result.chunks = full.chunks
        result.notes.append("answered from memory (no web fetch)")
        return True

    async def _fetch_and_store(self, query: str) -> list[str]:
        """Gather page texts, preferring sources that don't need scraping.

        URLs stored within the last REFETCH_AFTER_DAYS are skipped: they're
        already in memory, and re-reading them would only cost time.
        """
        if self.mode == "frozen":
            raise FetchForbidden(f"frozen mode must not fetch (query {query!r})")
        # The three sources are searched at once; each one's notes are kept
        # apart so they come out in the same order every time.
        web_notes: list[str] = []
        try:
            async with asyncio.TaskGroup() as group:
                web = group.create_task(self._web_search(query, web_notes))
                wiki = group.create_task(self._wikipedia(query))
                arxiv = group.create_task(self._arxiv(query))
        except* SourceUnavailable as group_error:
            raise group_error.exceptions[0] from None
        (wiki_doc, wiki_note), (papers, arxiv_note) = wiki.result(), arxiv.result()
        notes = web_notes + [n for n in (wiki_note, arxiv_note) if n]

        docs: list[tuple[str, str, str]] = []  # (url, title, text)
        to_scrape: list[tuple[str, str]] = []  # (url, title) needing a scrape

        for r in web.result():
            if not r.url:
                continue
            if r.raw_content and r.raw_content.strip():
                docs.append((r.url, r.title, r.raw_content))  # Tavily already has it
            else:
                to_scrape.append((r.url, r.title))  # fall back to scraping
        if wiki_doc:
            docs.append(wiki_doc)
        docs.extend(papers)

        with span("store", op="fresh_urls"):
            fresh = await self.store.fresh_urls(
                [url for url, _, _ in docs] + [url for url, _ in to_scrape],
                settings.refetch_after_days,
            )
        if fresh:
            log.debug("skipping %d recently fetched URLs", len(fresh))
        self.fetched_urls.update(url for url, _, _ in docs)
        self.fetched_urls.update(url for url, _ in to_scrape)
        docs = [d for d in docs if d[0] not in fresh]
        to_scrape = [t for t in to_scrape if t[0] not in fresh]

        # Scrape only the ones Tavily didn't return content for, concurrently.
        if to_scrape:
            self.cost.record_tool("scrape")
            pages = await scrape_many([url for url, _ in to_scrape])
            for (_, title), page in zip(to_scrape, pages, strict=True):
                if page and page.text.strip():
                    docs.append((page.url, page.title or title, page.text))

        await self._store_documents(docs)
        return notes

    def _optional_source_deadline(self) -> float | None:
        """Seconds to wait for Wikipedia or arXiv: bounded when answering live,
        unbounded in a corpus build, which needs every source it can get."""
        return settings.optional_source_timeout_s if self.mode == "live" else None

    async def _wikipedia(self, query: str) -> tuple[tuple[str, str, str] | None, str | None]:
        """Wikipedia's top page as (url, title, text), and a note if the search failed.
        Reliable and never blocked; also the fallback when Tavily fails."""
        self.cost.record_tool("wikipedia")
        try:
            with span("search", source="wikipedia"):
                async with asyncio.timeout(self._optional_source_deadline()):
                    wiki = await wikipedia_search(query)
        except TimeoutError:
            log.warning("Wikipedia search took over %.0f s; going on without it",
                        settings.optional_source_timeout_s)  # fmt: skip
            return None, "Wikipedia search timed out"
        except Exception as exc:  # noqa: BLE001 - one source failing mustn't stop the others
            log.warning("Wikipedia search failed: %r", exc)
            return None, "Wikipedia search failed"
        if wiki and wiki.raw_content:
            return (wiki.url, wiki.title, wiki.raw_content), None
        return None, None

    async def _arxiv(self, query: str) -> tuple[list[tuple[str, str, str]], str | None]:
        """arXiv papers (primary sources for ML topics), and a note if the search failed.

        The search returns abstracts; each paper's full text replaces its
        abstract if it can be fetched in time. Live, the search and the full
        texts share one OPTIONAL_SOURCE_TIMEOUT_S; arXiv asks for 15 s between
        page requests, so usually one paper gets its full text and the rest
        keep their abstracts. A corpus build waits for every full text.
        """
        self.cost.record_tool("arxiv")
        seconds = self._optional_source_deadline()
        deadline = None if seconds is None else asyncio.get_running_loop().time() + seconds
        try:
            with span("search", source="arxiv"):
                async with asyncio.timeout_at(deadline):
                    papers = await arxiv_search(query, max_results=2)
        except TimeoutError:
            log.warning("arXiv search took over %.0f s; going on without it",
                        settings.optional_source_timeout_s)  # fmt: skip
            return [], "arXiv search timed out"
        except Exception as exc:  # noqa: BLE001 - one source failing mustn't stop the others
            log.warning("arXiv search failed: %r", exc)
            return [], "arXiv search failed"
        papers = [p for p in papers if p.raw_content]
        # Papers stored recently are skipped later anyway; don't spend a fetch on them.
        stored = await self.store.fresh_urls([p.url for p in papers], settings.refetch_after_days)
        docs = []
        for p in papers:
            text = None
            if p.url not in stored:
                text = await self._arxiv_full_text(p.url, deadline)
            docs.append((p.url, p.title, text or p.raw_content))
        return docs, None

    async def _arxiv_full_text(self, url: str, deadline: float | None) -> str | None:
        """The paper's full text, or None (no HTML version, a failure, out of time)."""
        try:
            with span("search", source="arxiv_full_text"):
                async with asyncio.timeout_at(deadline):
                    return await arxiv_full_text(url)
        except TimeoutError:
            return None
        except Exception as exc:  # noqa: BLE001 - the abstract is still there
            log.warning("arXiv full text of %s failed: %r", url, exc)
            return None

    async def _web_search(self, query: str, notes: list[str]) -> list[SearchResult]:
        """Tavily results, or none if Tavily is unavailable.

        A missing key, an exhausted quota (429), a timeout or any other error
        leaves Wikipedia and arXiv as the only sources instead of failing the
        worker.
        """
        if not settings.tavily_api_key:
            if self.mode == "build":
                raise SourceUnavailable("TAVILY_API_KEY is not set; a corpus build needs it")
            _warn_once("TAVILY_API_KEY is not set; searching Wikipedia and arXiv only")
            notes.append("no Tavily key: Wikipedia and arXiv only")
            return []
        self.cost.record_tool("tavily_search")
        try:
            with span("search", source="tavily"):
                return await tavily_search(query, max_results=5, include_raw=True)
        except Exception as exc:  # noqa: BLE001 - fall back to the other sources
            if self.mode == "build":
                raise SourceUnavailable(f"Tavily search failed: {exc!r}") from exc
            log.warning("Tavily search failed (%r); using Wikipedia and arXiv only", exc)
            notes.append("Tavily failed: Wikipedia and arXiv only")
            return []

    async def _store_documents(self, docs: list[tuple[str, str, str]]):
        """Chunk, embed and write each (url, title, text) page to memory.

        A page whose stored copy has the same content hash isn't chunked or
        embedded again. When two sources return the same URL in one batch
        (Tavily and the Wikipedia API, say), the first copy wins; otherwise
        the two texts would keep replacing each other.
        """
        seen: set[str] = set()
        for url, title, text in docs:
            if url in seen:
                continue
            seen.add(url)
            text = text.replace("\x00", "")  # Postgres TEXT can't hold NUL
            if len(text) > settings.max_page_chars:
                log.warning(
                    "page %s has %d characters; keeping the first %d",
                    url,
                    len(text),
                    settings.max_page_chars,
                )
                text = text[: settings.max_page_chars]
            if not text.strip():
                continue
            with span("store", op="document_hash"):
                if await self.store.document_hash(url) == content_hash(text):
                    await self.store.touch_source(url)
                    continue
            with span("chunk", chars=len(text)):
                chunks = chunk_text(
                    text,
                    count_tokens=self.embedder.count_tokens,
                    metadata={"url": url, "title": title},
                )
            if not chunks:
                continue
            with span("embed", kind="documents", chunks=len(chunks)):
                embeddings = await self.embedder.embed_async([c.content for c in chunks])
            with span("store", op="upsert", chunks=len(chunks)):
                status = await self.store.upsert_document(
                    url=url,
                    title=title,
                    content=text,
                    chunks=chunks,
                    embeddings=embeddings,
                )
            log.debug("%s %s (%d chunks)", status, url, len(chunks))

    async def _query_from_prior(self, sub_question: str, prior: Sequence[WorkerResult]) -> str:
        """A search query for `sub_question` that names what its prerequisites
        found. Falls back to the sub-question if the model fails or returns
        nothing: a missing rewrite only loses the improvement."""
        findings = "\n\n".join(
            f"Earlier sub-question: {p.sub_question}\nFindings:\n"
            + "\n".join(f"- {c.content[:PRIOR_CHUNK_CHARS]}" for c in p.chunks[:PRIOR_CHUNKS])
            for p in prior
        )
        prompt = (
            f"Today's date: {settings.today_iso()}\n\n{findings}\n\nSub-question: {sub_question}"
        )
        try:
            with span("rewrite"):
                reply = await self.llm.generate_structured(
                    prompt, PriorQuery, system=_PRIOR_PROMPT, cost=self.cost
                )
        except BudgetExceeded:
            raise
        except Exception as exc:  # noqa: BLE001
            log.warning("query rewrite failed (%s); searching the sub-question as asked", exc)
            return sub_question
        return reply.query.strip() or sub_question

    async def _grade(
        self, sub_question: str, chunks: list[Retrieved], docs: bool = False
    ) -> GraderVerdict:
        """Are these passages enough? `docs`: some come from the user's
        documents, which get their own prompt, page titles and the reason first."""
        if not chunks:
            return GraderVerdict(
                sufficient=False, reasoning="nothing retrieved", rewritten_query=sub_question
            )
        # Whole passages: cut to 600 characters (about a third of a chunk), the
        # 7B called passages that answer the sub-question insufficient far
        # more often.
        if docs:
            # The title names the document and page, which a page itself may
            # not ("the project"); it says nothing about the subject on the web.
            texts = [f"(from {c.source_title or c.source_url})\n{c.content}" for c in chunks]
        else:
            texts = [c.content for c in chunks]
        context = "\n\n".join(f"[{i + 1}] {t}" for i, t in enumerate(texts))
        prompt = (
            f"Today's date: {settings.today_iso()}\n\n"
            f"Sub-question: {sub_question}\n\nRetrieved context:\n{context}"
        )
        try:
            with span("grade"):
                if not docs:
                    return await self.llm.generate_structured(
                        prompt, GraderVerdict, system=_GRADER_PROMPT, cost=self.cost
                    )
                reply = await self.llm.generate_structured(
                    prompt, DocsVerdict, system=_DOCS_GRADER_PROMPT, cost=self.cost
                )
                return GraderVerdict(**reply.model_dump())
        except BudgetExceeded:
            raise
        except Exception as exc:  # noqa: BLE001
            # Fail open: a grader hiccup shouldn't block the answer.
            log.warning("grader failed (%s); treating the context as sufficient", exc)
            return GraderVerdict(sufficient=True, reasoning="grader failed", rewritten_query="")
