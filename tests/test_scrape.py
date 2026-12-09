"""Scraping many pages: a concurrency limit, one shared client, results in order."""

from __future__ import annotations

import asyncio

from src.tools import scrape
from src.tools.scrape import ScrapedPage


async def test_scrape_many_limits_concurrency_and_keeps_order(monkeypatch):
    running, most, clients = 0, 0, set()

    async def fake_scrape_url(url, client=None):
        nonlocal running, most
        clients.add(id(client))
        running += 1
        most = max(most, running)
        await asyncio.sleep(0.01)
        running -= 1
        return None if "bad" in url else ScrapedPage(url, "", f"text of {url}")

    monkeypatch.setattr(scrape, "scrape_url", fake_scrape_url)
    urls = [f"https://{i}.example" for i in range(9)] + ["https://bad.example"]
    pages = await scrape.scrape_many(urls, limit=3)
    assert most == 3
    assert len(clients) == 1 and None not in clients  # one shared client
    assert [p.url if p else None for p in pages] == urls[:9] + [None]
