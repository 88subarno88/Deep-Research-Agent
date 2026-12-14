"""What the worker writes to memory for the pages it fetched."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from src.agents import worker as worker_module
from src.agents.worker import Worker
from src.config import settings
from src.memory.retrieval import Retriever
from src.memory.store import Retrieved
from src.observability import CostTracker
from src.tools.scrape import ScrapedPage
from src.tools.search import SearchResult
from tests.fakes import GRADE_SUFFICIENT, FakeLLM, subword_tokens


@pytest.fixture
def worker(fake_store, fake_embedder):
    return Worker(
        fake_store,
        Retriever(fake_store, fake_embedder),
        fake_embedder,
        FakeLLM(GRADE_SUFFICIENT),
        CostTracker(),
        retrieval_strategy="hybrid",  # rerank would load the real cross-encoder
    )


def _long_page(n_paragraphs: int) -> str:
    return "\n\n".join(
        f"Paragraph {i} explains one more detail about hybrid retrieval and rank fusion."
        for i in range(n_paragraphs)
    )


async def test_the_whole_page_is_chunked(worker, fake_store):
    # Regression: pages were cut to their first 5,000 characters.
    page = _long_page(300) + "\n\nThe final paragraph names the sentinel term zebrafish."
    assert len(page) > 20_000
    await worker._store_documents([("https://a.example", "A", page)])

    assert fake_store.documents[0]["content"] == page
    assert any("zebrafish" in c["content"] for c in fake_store.chunks)
    hits = await fake_store.keyword_search("zebrafish", k=1)
    assert hits and "zebrafish" in hits[0].content


async def test_chunks_respect_the_token_limit(worker, fake_store):
    await worker._store_documents([("https://a.example", "A", _long_page(200))])
    assert all(
        subword_tokens(c["content"]) <= settings.chunk_size_tokens for c in fake_store.chunks
    )


async def test_oversized_pages_are_capped(worker, fake_store, monkeypatch, caplog):
    monkeypatch.setattr(settings, "max_page_chars", 1_000)
    await worker._store_documents([("https://big.example", "Big", _long_page(100))])
    assert len(fake_store.documents[0]["content"]) == 1_000
    assert "keeping the first 1000" in caplog.text


async def test_nul_characters_are_removed(worker, fake_store):
    await worker._store_documents([("https://a.example", "A", "Some\x00 text.")])
    assert fake_store.documents[0]["content"] == "Some text."


async def test_blank_pages_are_skipped(worker, fake_store):
    await worker._store_documents([("https://a.example", "A", " \n\x00 ")])
    assert fake_store.documents == []


# ---- duplicates and refetching ----


async def test_storing_the_same_page_twice_changes_nothing(worker, fake_store, fake_embedder):
    # Regression: every fetch inserted another copy of the page's chunks.
    page = _long_page(40)
    await worker._store_documents([("https://a.example", "A", page)])
    chunks_before = list(fake_store.chunks)
    embedded_before = len(fake_embedder.embedded)

    await worker._store_documents([("https://a.example", "A", page)])

    assert fake_store.chunks == chunks_before
    assert len(fake_store.documents) == 1
    assert len(fake_embedder.embedded) == embedded_before  # not embedded again


async def test_a_changed_page_replaces_the_old_copy(worker, fake_store):
    await worker._store_documents([("https://a.example", "A", "Old text about llamas.")])
    await worker._store_documents([("https://a.example", "A", "New text about alpacas.")])

    assert [d["content"] for d in fake_store.documents] == ["New text about alpacas."]
    assert [c["content"] for c in fake_store.chunks] == ["New text about alpacas."]


async def test_the_first_copy_of_a_url_in_a_batch_wins(worker, fake_store):
    await worker._store_documents(
        [("https://w.example", "W", "From Tavily."), ("https://w.example", "W", "From the API.")]
    )
    assert [d["content"] for d in fake_store.documents] == ["From Tavily."]


async def test_an_unchanged_page_counts_as_freshly_fetched(worker, fake_store):
    long_ago = datetime(2020, 1, 1, tzinfo=UTC)
    fake_store.now = lambda: long_ago
    await worker._store_documents([("https://a.example", "A", "Same text.")])
    fake_store.now = lambda: datetime.now(UTC)

    await worker._store_documents([("https://a.example", "A", "Same text.")])
    assert fake_store.sources["https://a.example"]["fetched_at"] > long_ago


WEB_TOOLS = ("tavily_search", "wikipedia_search", "arxiv_search", "arxiv_full_text", "scrape_many")


class FakeTools:
    """Stands in for the search and scrape functions the worker imports.

    Set tavily_error, wikipedia_error or arxiv_error to make that source fail.
    """

    def __init__(self, tavily_results, wikipedia=None, arxiv=(), full_texts=None):
        self.tavily_results = tavily_results
        self.wikipedia = wikipedia
        self.arxiv = list(arxiv)
        self.full_texts = dict(full_texts or {})  # abstract URL -> the paper's full text
        self.full_text_asked: list[str] = []
        self.tavily_error = self.wikipedia_error = self.arxiv_error = None
        self.tavily_calls = 0
        self.scraped: list[str] = []

    async def tavily_search(self, query, max_results, include_raw):
        self.tavily_calls += 1
        if self.tavily_error:
            raise self.tavily_error
        return self.tavily_results

    async def wikipedia_search(self, query):
        if self.wikipedia_error:
            raise self.wikipedia_error
        return self.wikipedia

    async def arxiv_search(self, query, max_results):
        if self.arxiv_error:
            raise self.arxiv_error
        return self.arxiv

    async def arxiv_full_text(self, url):
        self.full_text_asked.append(url)
        text = self.full_texts.get(url)
        if isinstance(text, BaseException):
            raise text
        return text

    async def scrape_many(self, urls):
        self.scraped.extend(urls)
        return [ScrapedPage(url=u, title="Scraped", text=f"Scraped text of {u}.") for u in urls]


def _install(monkeypatch, fake: FakeTools) -> FakeTools:
    for name in WEB_TOOLS:
        monkeypatch.setattr(worker_module, name, getattr(fake, name))
    monkeypatch.setattr(settings, "tavily_api_key", "test-key")
    return fake


@pytest.fixture
def tools(monkeypatch):
    return _install(
        monkeypatch,
        FakeTools(
            [
                SearchResult("https://old.example", "Old", "", raw_content="Updated old page."),
                SearchResult("https://new.example", "New", "", raw_content="A new page."),
                SearchResult("https://scrape-old.example", "SO", "", raw_content=None),
                SearchResult("https://scrape-new.example", "SN", "", raw_content=None),
            ]
        ),
    )


async def test_recently_fetched_urls_are_skipped(worker, fake_store, tools):
    await worker._store_documents(
        [
            ("https://old.example", "Old", "Original old page."),
            ("https://scrape-old.example", "SO", "Original scraped page."),
        ]
    )

    await worker._fetch_and_store("query")

    assert tools.scraped == ["https://scrape-new.example"]
    contents = {d["url"]: d["content"] for d in fake_store.documents}
    assert contents["https://old.example"] == "Original old page."  # not re-read
    assert contents["https://new.example"] == "A new page."
    assert contents["https://scrape-new.example"] == "Scraped text of https://scrape-new.example."


async def test_urls_older_than_the_refetch_window_are_read_again(
    worker, fake_store, tools, monkeypatch
):
    monkeypatch.setattr(settings, "refetch_after_days", 7)
    fake_store.now = lambda: datetime.now(UTC) - timedelta(days=8)
    await worker._store_documents([("https://old.example", "Old", "Original old page.")])
    fake_store.now = lambda: datetime.now(UTC)

    await worker._fetch_and_store("query")

    contents = {d["url"]: d["content"] for d in fake_store.documents}
    assert contents["https://old.example"] == "Updated old page."


# ---- Tavily fallback ----

WIKI = SearchResult(
    "https://en.wikipedia.org/wiki/Okapi_BM25", "Okapi BM25", "", "BM25 ranks documents."
)
PAPER = SearchResult("https://arxiv.org/abs/1", "A paper", "", "A paper\n\nAbout ranking.")


@pytest.fixture
def backup_tools(monkeypatch):
    tavily = [SearchResult("https://web.example", "Web", "", raw_content="A web page.")]
    return _install(monkeypatch, FakeTools(tavily, wikipedia=WIKI, arxiv=[PAPER]))


def _stored(fake_store) -> set[str]:
    return {d["url"] for d in fake_store.documents}


async def test_no_tavily_key_uses_wikipedia_and_arxiv(
    worker, fake_store, backup_tools, monkeypatch
):
    monkeypatch.setattr(settings, "tavily_api_key", "")
    notes = await worker._fetch_and_store("bm25")
    assert backup_tools.tavily_calls == 0
    assert _stored(fake_store) == {WIKI.url, PAPER.url}
    assert notes == ["no Tavily key: Wikipedia and arXiv only"]


@pytest.mark.parametrize(
    "error",
    [
        httpx.HTTPStatusError(
            "429 Too Many Requests",
            request=httpx.Request("POST", "https://api.tavily.com/search"),
            response=httpx.Response(429),
        ),
        httpx.ReadTimeout("timed out"),
        httpx.ConnectError("no route to host"),
    ],
    ids=["429", "timeout", "connect-error"],
)
async def test_tavily_failure_falls_back(worker, fake_store, backup_tools, error, caplog):
    backup_tools.tavily_error = error
    notes = await worker._fetch_and_store("bm25")
    assert _stored(fake_store) == {WIKI.url, PAPER.url}
    assert notes == ["Tavily failed: Wikipedia and arXiv only"]
    assert "Tavily search failed" in caplog.text


async def test_one_backup_source_failing_does_not_stop_the_other(worker, fake_store, backup_tools):
    backup_tools.wikipedia_error = httpx.ReadTimeout("slow")
    notes = await worker._fetch_and_store("bm25")
    assert _stored(fake_store) == {"https://web.example", PAPER.url}
    assert notes == ["Wikipedia search failed"]


async def test_worker_answers_without_tavily(worker, backup_tools, monkeypatch):
    monkeypatch.setattr(settings, "tavily_api_key", "")
    result = await worker.run("How does BM25 rank documents?")
    assert result.chunks, "the worker should still find context"
    assert {c.source_url for c in result.chunks} <= {WIKI.url, PAPER.url}
    assert "no Tavily key: Wikipedia and arXiv only" in result.notes


# ---- modes ----


class ExplodingTools:
    """Every web tool fails the test if called."""

    def __init__(self, monkeypatch):
        for name in WEB_TOOLS:
            monkeypatch.setattr(worker_module, name, self._forbidden(name))

    @staticmethod
    def _forbidden(name):
        async def call(*args, **kwargs):
            raise AssertionError(f"{name} called in frozen mode")

        return call


def _mode_worker(fake_store, fake_embedder, mode, llm=None):
    return Worker(
        fake_store,
        Retriever(fake_store, fake_embedder),
        fake_embedder,
        llm or FakeLLM(GRADE_SUFFICIENT),
        CostTracker(),
        retrieval_strategy="hybrid",
        mode=mode,
    )


def test_unknown_modes_are_rejected(fake_store, fake_embedder):
    with pytest.raises(ValueError, match="unknown worker mode"):
        _mode_worker(fake_store, fake_embedder, "offline")


async def test_frozen_mode_retrieves_from_memory_only(fake_store, fake_embedder, monkeypatch):
    ExplodingTools(monkeypatch)
    llm = FakeLLM(AssertionError("frozen mode must not call the LLM"))
    worker = _mode_worker(fake_store, fake_embedder, "frozen", llm)
    await worker._store_documents([("https://bm25.example", "BM25", "BM25 ranks documents.")])

    result = await worker.run("How does BM25 rank documents?")

    assert [c.source_url for c in result.chunks] == ["https://bm25.example"]
    assert result.used_memory_only and result.queries == [] and result.retries == 0
    assert llm.calls == [] and worker.cost.summary()["tool_calls"] == 0
    with pytest.raises(worker_module.FetchForbidden):
        await worker._fetch_and_store("anything")


async def test_build_mode_fetches_even_when_memory_has_good_matches(
    fake_store, fake_embedder, backup_tools, monkeypatch
):
    monkeypatch.setattr(settings, "memory_hit_threshold", 0.0)  # everything is "strong"
    monkeypatch.setattr(settings, "retrieval_k", 1)
    live = _mode_worker(fake_store, fake_embedder, "live")
    await live._store_documents([("https://bm25.example", "BM25", "BM25 ranks documents.")])

    assert (await live.run("bm25")).used_memory_only  # live mode trusts memory
    assert backup_tools.tavily_calls == 0

    built = await _mode_worker(fake_store, fake_embedder, "build").run("bm25")
    assert not built.used_memory_only and built.queries == ["bm25"]
    assert backup_tools.tavily_calls == 1
    assert {WIKI.url, PAPER.url, "https://web.example"} <= _stored(fake_store)


def _grade(sufficient: bool, rewrite: str = "") -> dict:
    return {"sufficient": sufficient, "reasoning": "r", "rewritten_query": rewrite}


@pytest.mark.parametrize(
    ("rewrite", "second_query"), [("bm25 ranking function", "bm25 ranking function"), ("", "bm25")]
)
async def test_an_insufficient_grade_retries_with_the_rewritten_query(
    fake_store, fake_embedder, backup_tools, rewrite, second_query
):
    grader = FakeLLM(_grade(False, rewrite), _grade(True))
    result = await _mode_worker(fake_store, fake_embedder, "build", grader).run("bm25")
    assert result.queries == ["bm25", second_query] and result.retries == 1
    assert len(grader.calls) == 2 and grader.calls[0]["schema"] is not None


async def test_the_three_sources_are_searched_at_once(worker, fake_store, monkeypatch):
    running, most = 0, 0

    def slow(result):
        async def search(*args, **kwargs):
            nonlocal running, most
            running += 1
            most = max(most, running)
            await asyncio.sleep(0.05)
            running -= 1
            return result

        return search

    monkeypatch.setattr(settings, "tavily_api_key", "test-key")
    monkeypatch.setattr(worker_module, "tavily_search", slow([]))
    monkeypatch.setattr(worker_module, "wikipedia_search", slow(None))
    monkeypatch.setattr(worker_module, "arxiv_search", slow([]))
    await worker._fetch_and_store("query")
    assert most == 3


async def test_source_notes_keep_their_order_when_all_fail(worker, monkeypatch):
    fake = _install(monkeypatch, FakeTools([]))
    fake.tavily_error = fake.wikipedia_error = fake.arxiv_error = RuntimeError("down")
    notes = await worker._fetch_and_store("query")
    assert notes == [
        "Tavily failed: Wikipedia and arXiv only",
        "Wikipedia search failed",
        "arXiv search failed",
    ]


def _hanging_sources(monkeypatch, delay):
    paper = SearchResult("https://arxiv.org/abs/1", "Paper", "", raw_content="An abstract.")

    async def slow_wikipedia(query):
        await asyncio.sleep(delay)
        return None

    async def slow_arxiv(query, max_results):
        await asyncio.sleep(delay)
        return [paper]

    fake = _install(monkeypatch, FakeTools(
        [SearchResult("https://web.example", "Web", "", raw_content="A web page.")]
    ))  # fmt: skip
    monkeypatch.setattr(worker_module, "wikipedia_search", slow_wikipedia)
    monkeypatch.setattr(worker_module, "arxiv_search", slow_arxiv)
    return fake


async def test_live_answers_dont_wait_for_a_stuck_optional_source(worker, fake_store, monkeypatch):
    # Regression: a busy arXiv (429 retries, read timeouts) held one
    # question's searches for 3.5 minutes.
    monkeypatch.setattr(settings, "optional_source_timeout_s", 0.05)
    _hanging_sources(monkeypatch, delay=10)
    notes = await asyncio.wait_for(worker._fetch_and_store("query"), timeout=2)
    assert notes == ["Wikipedia search timed out", "arXiv search timed out"]
    assert "https://web.example" in fake_store.sources  # Tavily's page is still stored


async def test_a_corpus_build_waits_for_slow_sources(fake_store, fake_embedder, monkeypatch):
    monkeypatch.setattr(settings, "optional_source_timeout_s", 0.01)
    _hanging_sources(monkeypatch, delay=0.1)
    notes = await _mode_worker(fake_store, fake_embedder, "build")._fetch_and_store("query")
    assert notes == []
    assert "https://arxiv.org/abs/1" in fake_store.sources


# ---- the memory shortcut ----


@pytest.fixture
def trusting_memory(monkeypatch):
    """Every stored chunk is a strong match, and one is enough."""
    monkeypatch.setattr(settings, "memory_hit_threshold", 0.0)
    monkeypatch.setattr(settings, "retrieval_k", 1)


async def test_pages_fetched_for_this_question_are_not_memory(
    fake_store, fake_embedder, backup_tools, trusting_memory
):
    # Regression: a dependent sub-question answered from the pages its own
    # question's first wave had just stored, and never searched the web.
    worker = _mode_worker(fake_store, fake_embedder, "live")
    first = await worker.run("bm25")
    assert not first.used_memory_only and backup_tools.tavily_calls == 1

    second = await worker.run("bm25 scoring")
    assert not second.used_memory_only and backup_tools.tavily_calls == 2

    # The next question's worker may use them: they were fetched before it started.
    later = await _mode_worker(fake_store, fake_embedder, "live").run("bm25")
    assert later.used_memory_only and later.sufficient is True
    assert backup_tools.tavily_calls == 2


async def test_old_pages_are_not_memory(fake_store, fake_embedder, backup_tools, trusting_memory):
    fake_store.now = lambda: datetime.now(UTC) - timedelta(days=settings.memory_max_age_days + 1)
    await _mode_worker(fake_store, fake_embedder, "build").run("bm25")
    fake_store.now = lambda: datetime.now(UTC)

    result = await _mode_worker(fake_store, fake_embedder, "live").run("bm25")
    assert not result.used_memory_only
    assert "memory matches are too old; searching the web" in result.notes


async def test_memory_matches_are_graded(fake_store, fake_embedder, backup_tools, trusting_memory):
    await _mode_worker(fake_store, fake_embedder, "build").run("bm25")
    calls = backup_tools.tavily_calls
    grader = FakeLLM(_grade(False, "bm25 formula"), _grade(True))

    result = await _mode_worker(fake_store, fake_embedder, "live", grader).run("bm25")

    assert not result.used_memory_only and backup_tools.tavily_calls == calls + 1
    assert "memory matches graded insufficient; searching the web" in result.notes
    assert result.sufficient is True and len(grader.calls) == 2


def _retrieved(chunk_id: int) -> Retrieved:
    return Retrieved(chunk_id, f"chunk {chunk_id}", f"https://{chunk_id}.example", None, 0.5)


def test_a_retry_adds_to_the_earlier_passages():
    merged = worker_module._merge([_retrieved(3), _retrieved(1)], [_retrieved(1), _retrieved(2)])
    assert [c.chunk_id for c in merged] == [3, 1, 2]


async def test_the_last_verdict_is_kept_and_earlier_passages_stay(
    fake_store, fake_embedder, backup_tools
):
    seen: list[str] = []

    def grade(prompt):
        seen.append(prompt)
        return _grade(False, "a rewritten query")

    result = await _mode_worker(fake_store, fake_embedder, "build", FakeLLM(grade)).run("bm25")

    assert result.sufficient is False and result.retries == 1
    assert "retries exhausted; using best available context" in result.notes
    first_ids = {c.chunk_id for c in result.chunks[: settings.retrieval_k]}
    assert first_ids <= {c.chunk_id for c in result.chunks}


async def test_the_grader_reads_whole_passages_and_the_date(fake_store, fake_embedder, monkeypatch):
    monkeypatch.setattr(settings, "today", "2026-01-02")
    grader = FakeLLM(GRADE_SUFFICIENT)
    worker = _mode_worker(fake_store, fake_embedder, "build", grader)
    passage = "BM25 ranks documents. " * 60  # ~1,300 characters

    await worker._grade(
        "How does BM25 rank?", [Retrieved(1, passage, "https://a.example", None, 1)]
    )

    prompt = grader.calls[0]["prompt"]
    assert passage in prompt and "Today's date: 2026-01-02" in prompt


# ---- arXiv full text ----

FULL_TEXT = "A paper\n\nIntroduction\n\nThe whole paper about ranking."


async def test_arxiv_papers_are_stored_with_their_full_text(worker, fake_store, backup_tools):
    backup_tools.full_texts[PAPER.url] = FULL_TEXT
    await worker._fetch_and_store("bm25")
    contents = {d["url"]: d["content"] for d in fake_store.documents}
    assert contents[PAPER.url] == FULL_TEXT


@pytest.mark.parametrize("full_text", [None, httpx.ConnectError("down")], ids=["none", "error"])
async def test_without_a_full_text_the_abstract_is_kept(
    worker, fake_store, backup_tools, full_text
):
    backup_tools.full_texts[PAPER.url] = full_text
    await worker._fetch_and_store("bm25")
    contents = {d["url"]: d["content"] for d in fake_store.documents}
    assert contents[PAPER.url] == PAPER.raw_content


async def test_a_paper_in_memory_is_not_fetched_again(worker, fake_store, backup_tools):
    await worker._store_documents([(PAPER.url, PAPER.title, "Stored copy.")])
    await worker._fetch_and_store("bm25")
    assert backup_tools.full_text_asked == []


async def test_a_slow_full_text_falls_back_to_the_abstract_in_time(
    worker, fake_store, backup_tools, monkeypatch
):
    monkeypatch.setattr(settings, "optional_source_timeout_s", 0.05)

    async def stuck(url):
        await asyncio.sleep(10)

    monkeypatch.setattr(worker_module, "arxiv_full_text", stuck)
    async with asyncio.timeout(2):
        await worker._fetch_and_store("bm25")
    contents = {d["url"]: d["content"] for d in fake_store.documents}
    assert contents[PAPER.url] == PAPER.raw_content
