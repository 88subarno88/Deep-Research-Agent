"""The fakes are only useful if they behave like the real components; check that they do."""

from __future__ import annotations

import socket

import pytest
from pydantic import BaseModel

from src.memory.chunker import Chunk
from tests.fakes import FakeLLM


class Grade(BaseModel):
    sufficient: bool


async def test_fake_llm_replays_script_and_records_calls():
    llm = FakeLLM({"sufficient": True}, "plain text")

    first = await llm.generate_structured("grade this", Grade, system="grader")
    second = await llm.generate("write")
    third = await llm.generate("write again")  # script exhausted: last reply repeats

    assert first == Grade(sufficient=True)
    assert (second.text, third.text) == ("plain text", "plain text")
    assert [c["schema"] is not None for c in llm.calls] == [True, False, False]
    assert llm.calls[0]["system"] == "grader"
    assert second.input_tokens > 0 and second.provider == "ollama"


async def test_fake_llm_raises_scripted_exceptions():
    llm = FakeLLM(TimeoutError("slow"), "ok")
    with pytest.raises(TimeoutError):
        await llm.generate("first")
    assert (await llm.generate("second")).text == "ok"


async def test_fake_llm_reply_can_depend_on_prompt():
    llm = FakeLLM(lambda prompt: prompt.upper())
    assert (await llm.generate("hello")).text == "HELLO"


def test_fake_embedder_is_deterministic_and_normalised(fake_embedder):
    a, b = fake_embedder.embed(["vector search", "vector search"])
    assert a == b
    assert sum(v * v for v in a) == pytest.approx(1.0)


def test_fake_embedder_ranks_shared_words_higher(fake_embedder):
    query = fake_embedder.embed_query("hybrid search fusion")
    close = fake_embedder.embed_query("hybrid search with rank fusion")
    far = fake_embedder.embed_query("baking sourdough bread")
    sim = lambda u, v: sum(x * y for x, y in zip(u, v, strict=True))  # noqa: E731
    assert sim(query, close) > sim(query, far)


async def test_fake_store_dense_and_keyword_search(fake_store, fake_embedder):
    texts = ["reciprocal rank fusion merges rankings", "pgvector stores embeddings"]
    chunks = [Chunk(content=t, token_count=4) for t in texts]
    await fake_store.upsert_document(
        "https://example.org/rrf", "RRF", " ".join(texts), chunks, fake_embedder.embed(texts)
    )

    dense = await fake_store.dense_search(fake_embedder.embed_query("rank fusion"), k=1)
    sparse = await fake_store.keyword_search("pgvector embeddings", k=5)

    assert await fake_store.count_chunks() == 2
    assert dense[0].content == texts[0]
    assert [r.content for r in sparse] == [texts[1]]


@pytest.mark.filterwarnings("ignore:A test tried to use socket")
def test_network_is_blocked():
    with pytest.raises(Exception, match="(?i)socket"):
        socket.create_connection(("example.org", 80), timeout=1)
