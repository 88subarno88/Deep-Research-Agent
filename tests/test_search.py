"""Search tool query building, with HTTP replaced by a mock transport."""

from __future__ import annotations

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
def arxiv_api(monkeypatch):
    """Serve canned feeds per search_query; record the queries made."""
    feeds: dict[str, str] = {}
    queries: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        query = request.url.params["search_query"]
        queries.append(query)
        return httpx.Response(200, text=feeds.get(query, _feed()))

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        search.httpx,
        "AsyncClient",
        lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw),
    )
    return feeds, queries


async def test_arxiv_requires_every_keyword_first(arxiv_api):
    feeds, queries = arxiv_api
    feeds["all:Reciprocal AND all:Rank AND all:Fusion"] = _feed(("1", "RRF A"), ("2", "RRF B"))

    papers = await arxiv_search("What is Reciprocal Rank Fusion?", max_results=2)

    assert [p.title for p in papers] == ["RRF A", "RRF B"]
    assert queries == ["all:Reciprocal AND all:Rank AND all:Fusion"]  # enough: no second query


async def test_arxiv_tops_up_from_the_broad_query(arxiv_api):
    feeds, queries = arxiv_api
    feeds["all:hybrid AND all:fusion"] = _feed(("1", "Exact match"))
    feeds["all:hybrid fusion"] = _feed(("1", "Exact match"), ("3", "Broad match"))

    papers = await arxiv_search("hybrid fusion", max_results=2)

    assert [p.title for p in papers] == ["Exact match", "Broad match"]  # deduplicated
    assert queries == ["all:hybrid AND all:fusion", "all:hybrid fusion"]


async def test_arxiv_with_no_keywords_uses_the_query(arxiv_api):
    _, queries = arxiv_api
    assert await arxiv_search("what is it", max_results=2) == []
    assert queries == ["all:what is it"]
