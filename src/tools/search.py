"""
Tavily search wrapper, plus free no-key sources (Wikipedia, arXiv).

Tavily returns clean results and, with include_raw=True, the extracted page
content server-side (avoids scraping/403s). Wikipedia and arXiv are reliable,
never-blocked grounding sources well suited to technical/ML questions.
"""

from __future__ import annotations

import asyncio
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import httpx
from bs4 import BeautifulSoup

from src.config import settings

# Wikimedia asks API clients to identify themselves with a way to reach the
# operator: https://meta.wikimedia.org/wiki/User-Agent_policy
_USER_AGENT = "DeepResearchAgent/0.1 (+https://github.com/88subarno88/Deep-Research-Agent)"


# arXiv's API terms ask for at most one request every three seconds. Workers
# run in parallel, so without a shared limit a corpus build got 429s on a third
# of its arXiv searches. Busy responses are retried after a pause.
ARXIV_MIN_INTERVAL_SEC = 3.0
ARXIV_RETRY_DELAYS_SEC = (10.0, 30.0)
_ARXIV_BUSY = (429, 503)
_sleep = asyncio.sleep  # replaced in tests


class _Throttle:
    """Spaces calls at least `interval()` seconds apart, across all tasks."""

    def __init__(self, interval):
        self.interval = interval
        self._last = float("-inf")
        self._lock: asyncio.Lock | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    async def wait(self) -> None:
        loop = asyncio.get_running_loop()
        if self._loop is not loop:  # a lock belongs to one event loop
            self._loop, self._lock = loop, asyncio.Lock()
        async with self._lock:
            delay = self._last + self.interval() - time.monotonic()
            if delay > 0:
                await _sleep(delay)
            self._last = time.monotonic()


_arxiv_throttle = _Throttle(lambda: ARXIV_MIN_INTERVAL_SEC)
# A paper's full text is a page on arxiv.org, whose robots.txt allows /html
# but asks for 15 s between requests.
ARXIV_PAGE_INTERVAL_SEC = 15.0
_arxiv_page_throttle = _Throttle(lambda: ARXIV_PAGE_INTERVAL_SEC)


@dataclass
class SearchResult:
    url: str
    title: str
    snippet: str
    raw_content: str | None = None


async def tavily_search(
    query: str, max_results: int = 5, include_raw: bool = True, timeout: float = 30.0
) -> list[SearchResult]:
    if not settings.tavily_api_key:
        raise RuntimeError("TAVILY_API_KEY is not set (see .env.example).")
    body = {
        "api_key": settings.tavily_api_key,
        "query": query,
        "max_results": max_results,
        "search_depth": "advanced",
        "include_raw_content": include_raw,
    }
    async with httpx.AsyncClient(timeout=timeout) as client:
        r = await client.post("https://api.tavily.com/search", json=body)
        r.raise_for_status()
        data = r.json()

    return [
        SearchResult(
            url=item.get("url", ""),
            title=item.get("title", ""),
            snippet=item.get("content", ""),
            raw_content=item.get("raw_content"),
        )
        for item in data.get("results", [])
    ]


async def wikipedia_search(query: str, timeout: float = 15.0) -> SearchResult | None:
    """Top Wikipedia page's plain-text extract. Free, no key, not blocked."""
    headers = {"User-Agent": _USER_AGENT}
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=True, headers=headers) as client:
        s = await client.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "list": "search",
                "srsearch": query,
                "format": "json",
                "srlimit": 1,
            },
        )
        s.raise_for_status()
        hits = s.json().get("query", {}).get("search", [])
        if not hits:
            return None
        title = hits[0]["title"]

        e = await client.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "prop": "extracts",
                "explaintext": 1,
                "titles": title,
                "format": "json",
                "redirects": 1,
            },
        )
        e.raise_for_status()
        pages = e.json().get("query", {}).get("pages", {})
        page = next(iter(pages.values()), {})
        text = page.get("extract", "")
        if not text:
            return None

    url = f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"
    return SearchResult(url=url, title=title, snippet=text[:500], raw_content=text)


# Question words and fillers that only add noise to a keyword search.
_STOPWORDS = frozenset(
    """a an and are as at be between by can compare compared do does for from how in is it
    its of on or the their there these this to used using vs was what when where which
    who why with""".split()
)
_MAX_KEYWORDS = 6  # ANDing more terms than this usually matches nothing


def keywords(query: str) -> list[str]:
    """The query's distinctive words, in order: no question words or duplicates."""
    words: list[str] = []
    for word in re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]*", query):
        if word.lower() not in _STOPWORDS and word.lower() not in (w.lower() for w in words):
            words.append(word)
    return words[:_MAX_KEYWORDS]


def _parse_arxiv(xml: str) -> list[SearchResult]:
    ns = {"a": "http://www.w3.org/2005/Atom"}
    out: list[SearchResult] = []
    for entry in ET.fromstring(xml).findall("a:entry", ns):
        title = " ".join((entry.findtext("a:title", default="", namespaces=ns) or "").split())
        summary = (entry.findtext("a:summary", default="", namespaces=ns) or "").strip()
        url = (entry.findtext("a:id", default="", namespaces=ns) or "").strip()
        if not summary:
            continue
        out.append(
            SearchResult(
                url=url, title=title, snippet=summary[:500], raw_content=f"{title}\n\n{summary}"
            )
        )
    return out


async def arxiv_search(
    query: str, max_results: int = 2, timeout: float = 20.0
) -> list[SearchResult]:
    """Top arXiv papers (title + abstract). Free, no key, not blocked. Primary
    sources for ML/retrieval topics.

    arXiv's search matches ANY word of a plain query, so a whole question
    ("What is Reciprocal Rank Fusion?") returns papers about anything
    "reciprocal". It's searched first with all the question's keywords
    required (AND), then, if that finds too few, with the plain query.
    """
    terms = keywords(query)
    queries = []
    if terms:
        queries.append(" AND ".join(f"all:{t}" for t in terms))
    queries.append("all:" + (" ".join(terms) if terms else query))

    results: list[SearchResult] = []
    seen: set[str] = set()
    # https + follow_redirects: arXiv 301-redirects http -> https.
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
        for search_query in queries:
            params = {
                "search_query": search_query,
                "start": 0,
                "max_results": max_results,
                "sortBy": "relevance",
            }
            r = await _arxiv_get(client, params)
            for paper in _parse_arxiv(r.text):
                if paper.url not in seen and len(results) < max_results:
                    seen.add(paper.url)
                    results.append(paper)
            if len(results) >= max_results:
                break
    return results


async def _arxiv_get(client: httpx.AsyncClient, params: dict) -> httpx.Response:
    """One arXiv API call: throttled, and retried while arXiv says it's busy."""
    for delay in (*ARXIV_RETRY_DELAYS_SEC, None):
        await _arxiv_throttle.wait()
        r = await client.get("https://export.arxiv.org/api/query", params=params)
        if r.status_code not in _ARXIV_BUSY or delay is None:
            r.raise_for_status()
            return r
        retry_after = r.headers.get("Retry-After", "")
        await _sleep(min(float(retry_after), 60.0) if retry_after.isdigit() else delay)
    raise AssertionError("unreachable")


def arxiv_html_url(abs_url: str) -> str | None:
    """The full-text HTML page of an arXiv abstract URL, or None for other URLs."""
    match = re.search(r"arxiv\.org/abs/([^?#]+)$", abs_url)
    return f"https://arxiv.org/html/{match.group(1)}" if match else None


# Parts of an arXiv HTML paper that aren't its text.
_ARXIV_SKIP = ".ltx_bibliography, .ltx_authors, .ltx_TOC, .ltx_page_footer, nav, script, style"
_ARXIV_BLOCKS = ("h1", "h2", "h3", "h4", "h5", "h6", "p", "figcaption")


def parse_arxiv_html(html: str) -> str | None:
    """The paper's text, one paragraph per block, without references; None if
    the page isn't a paper. Formulas are kept as their LaTeX source."""
    soup = BeautifulSoup(html, "html.parser")
    article = soup.find("article", class_="ltx_document")
    if article is None:
        return None
    for tag in article.select(_ARXIV_SKIP):
        tag.decompose()
    for math in article.find_all("math"):
        math.replace_with(math.get("alttext", ""))
    blocks = []
    for tag in article.find_all(_ARXIV_BLOCKS):
        text = " ".join(tag.get_text(" ", strip=True).split())
        if text:
            blocks.append(text)
    return "\n\n".join(blocks) or None


async def arxiv_full_text(abs_url: str, timeout: float = 30.0) -> str | None:
    """A paper's full text from its HTML page on arxiv.org, or None if it has
    none (older papers, failed conversions) or the fetch fails."""
    url = arxiv_html_url(abs_url)
    if url is None:
        return None
    headers = {"User-Agent": _USER_AGENT}
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=True, headers=headers) as client:
        await _arxiv_page_throttle.wait()
        r = await client.get(url)
    # A paper without an HTML version redirects to its abstract page.
    if r.status_code != 200 or "/html/" not in str(r.url):
        return None
    return parse_arxiv_html(r.text)
