"""Search tool query building, with HTTP replaced by a mock transport."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from src.tools import search
from src.tools.search import arxiv_search, keywords


def test_keywords_drop_question_words_and_duplicates():
    assert keywords("What is Reciprocal Rank Fusion?") == ["Reciprocal", "Rank", "Fusion"]
    assert keywords("How does BM25 compare to bm25-plus and BM25?") == ["BM25", "bm25-plus"]
    assert keywords("What is it?") == []


def test_keywords_are_capped():
    assert len(keywords("one two three four five six seven eight")) == 6


def _feed(*papers: tuple[str, str]) -> str:
    entries = "".join(
        f"<entry><id>http://arxiv.org/abs/{pid}</id><title>{title}</title>"
        f"<summary>Abstract of {title}.</summary></entry>"
        for pid, title in papers
    )
    return f'<feed xmlns="http://www.w3.org/2005/Atom">{entries}</feed>'


@pytest.fixture
def sleeps(monkeypatch):
    """Record arXiv waits instead of sleeping."""
    waited: list[float] = []

    async def sleep(seconds):
        waited.append(round(seconds, 1))

    monkeypatch.setattr(search, "_sleep", sleep)
    monkeypatch.setattr(search, "_arxiv_throttle", search._Throttle(lambda: 0.0))
    return waited


class FakeArxiv:
    """Canned feeds per search_query; the queries made; statuses to answer first."""

    def __init__(self):
        self.feeds: dict[str, str] = {}
        self.queries: list[str] = []
        self.busy: list[int] = []  # e.g. [429, 503]: answered before any feed

    def handler(self, request: httpx.Request) -> httpx.Response:
        query = request.url.params["search_query"]
        self.queries.append(query)
        if self.busy:
            status = self.busy.pop(0)
            return httpx.Response(status, headers={"Retry-After": "7"} if status == 503 else {})
        return httpx.Response(200, text=self.feeds.get(query, _feed()))


@pytest.fixture
def arxiv_api(monkeypatch, sleeps):
    api = FakeArxiv()
    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        search.httpx,
        "AsyncClient",
        lambda **kw: real_client(transport=httpx.MockTransport(api.handler), **kw),
    )
    return api


async def test_arxiv_requires_every_keyword_first(arxiv_api):
    feeds, queries = arxiv_api.feeds, arxiv_api.queries
    feeds["all:Reciprocal AND all:Rank AND all:Fusion"] = _feed(("1", "RRF A"), ("2", "RRF B"))

    papers = await arxiv_search("What is Reciprocal Rank Fusion?", max_results=2)

    assert [p.title for p in papers] == ["RRF A", "RRF B"]
    assert queries == ["all:Reciprocal AND all:Rank AND all:Fusion"]  # enough: no second query


async def test_arxiv_tops_up_from_the_broad_query(arxiv_api):
    feeds, queries = arxiv_api.feeds, arxiv_api.queries
    feeds["all:hybrid AND all:fusion"] = _feed(("1", "Exact match"))
    feeds["all:hybrid fusion"] = _feed(("1", "Exact match"), ("3", "Broad match"))

    papers = await arxiv_search("hybrid fusion", max_results=2)

    assert [p.title for p in papers] == ["Exact match", "Broad match"]  # deduplicated
    assert queries == ["all:hybrid AND all:fusion", "all:hybrid fusion"]


async def test_arxiv_with_no_keywords_uses_the_query(arxiv_api):
    queries = arxiv_api.queries
    assert await arxiv_search("what is it", max_results=2) == []
    assert queries == ["all:what is it"]


async def test_arxiv_retries_while_busy(arxiv_api, sleeps):
    feeds, queries = arxiv_api.feeds, arxiv_api.queries
    arxiv_api.busy.extend([429, 503])
    feeds["all:hybrid AND all:fusion"] = _feed(("1", "A"), ("2", "B"))

    papers = await arxiv_search("hybrid fusion", max_results=2)

    assert [p.title for p in papers] == ["A", "B"]
    assert len(queries) == 3
    assert sleeps == [10.0, 7.0]  # the default pause, then the server's Retry-After


async def test_arxiv_gives_up_after_the_last_retry(arxiv_api):
    arxiv_api.busy.extend([429, 429, 429])
    with pytest.raises(httpx.HTTPStatusError, match="429"):
        await arxiv_search("hybrid fusion", max_results=2)


async def test_arxiv_calls_are_spaced_across_tasks(monkeypatch):
    clock = [100.0]
    waited: list[float] = []

    async def sleep(seconds):
        waited.append(round(seconds, 1))
        clock[0] += seconds

    monkeypatch.setattr(search, "_sleep", sleep)
    monkeypatch.setattr(search.time, "monotonic", lambda: clock[0])
    throttle = search._Throttle(lambda: 3.0)

    await asyncio.gather(throttle.wait(), throttle.wait(), throttle.wait())

    assert waited == [3.0, 3.0]  # the first call goes at once
