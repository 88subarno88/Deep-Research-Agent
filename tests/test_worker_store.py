"""What the worker writes to memory for the pages it fetched."""

from __future__ import annotations

import pytest

from src.agents.worker import Worker
from src.config import settings
from src.memory.retrieval import Retriever
from src.observability import CostTracker
from tests.fakes import FakeLLM, subword_tokens


@pytest.fixture
def worker(fake_store, fake_embedder):
    return Worker(
        fake_store,
        Retriever(fake_store, fake_embedder),
        fake_embedder,
        FakeLLM({"sufficient": True}),
        CostTracker(),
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
