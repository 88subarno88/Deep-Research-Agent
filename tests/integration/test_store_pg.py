"""MemoryStore and the worker's write path against real Postgres + pgvector."""

from __future__ import annotations

import asyncio

import asyncpg
import pytest

from src.agents.planner import Plan
from src.agents.worker import Worker
from src.memory.chunker import Chunk
from src.memory.documents import add_document
from src.memory.retrieval import Retriever
from src.memory.store import EmbeddingModelMismatch
from src.observability import CostTracker
from tests.fakes import GRADE_SUFFICIENT, FakeEmbedder, FakeLLM
from tests.integration.conftest import INTEGRATION
from tests.pdfs import make_pdf

pytestmark = INTEGRATION

embedder = FakeEmbedder()


def _chunks(*texts: str) -> tuple[list[Chunk], list[list[float]]]:
    return [Chunk(t, len(t.split())) for t in texts], embedder.embed(list(texts))


async def _upsert(store, url: str, *texts: str) -> str:
    chunks, vectors = _chunks(*texts)
    return await store.upsert_document(url, f"Title {url}", " ".join(texts), chunks, vectors)


async def _fetchval(store, sql: str, *args):
    async with (await store.connect()).acquire() as conn:
        return await conn.fetchval(sql, *args)


@pytest.fixture
def worker(pg_store):
    return Worker(
        pg_store,
        Retriever(pg_store, embedder),
        embedder,
        FakeLLM(GRADE_SUFFICIENT),
        CostTracker(),
    )


# ---- duplicates ----


async def test_fetching_the_same_url_twice_leaves_the_chunk_count_unchanged(worker, pg_store):
    page = "\n\n".join(f"Paragraph {i} is about vector search and rank fusion." for i in range(200))
    await worker._store_documents([("https://a.example", "A", page)])
    first = await pg_store.count_chunks()
    assert first > 1

    await worker._store_documents([("https://a.example", "A", page)])

    assert await pg_store.count_chunks() == first
    assert await _fetchval(pg_store, "SELECT count(*) FROM documents") == 1


async def test_upsert_reports_what_it_did(pg_store):
    assert await _upsert(pg_store, "https://a.example", "one", "two") == "inserted"
    assert await _upsert(pg_store, "https://a.example", "one", "two") == "unchanged"
    assert await _upsert(pg_store, "https://a.example", "three") == "replaced"


async def test_a_changed_page_replaces_its_chunks(pg_store):
    await _upsert(pg_store, "https://a.example", "llamas graze", "llamas spit")
    await _upsert(pg_store, "https://a.example", "alpacas hum")

    async with (await pg_store.connect()).acquire() as conn:
        rows = await conn.fetch("SELECT content FROM chunks ORDER BY id")
    assert [r["content"] for r in rows] == ["alpacas hum"]


async def test_concurrent_upserts_of_one_url_store_one_copy(pg_store):
    results = await asyncio.gather(
        *(_upsert(pg_store, "https://a.example", "same", "text") for _ in range(4))
    )
    assert sorted(results) == ["inserted", "unchanged", "unchanged", "unchanged"]
    assert await pg_store.count_chunks() == 2


async def test_one_document_per_source_is_enforced(pg_store):
    await _upsert(pg_store, "https://a.example", "x")
    with pytest.raises(asyncpg.UniqueViolationError):
        await _fetchval(
            pg_store,
            "INSERT INTO documents (source_id, content, content_hash) VALUES (1, 'y', 'y')",
        )


# ---- freshness ----


async def test_fresh_urls_and_document_hash(pg_store):
    await _upsert(pg_store, "https://new.example", "n")
    await _upsert(pg_store, "https://old.example", "o")
    await _fetchval(
        pg_store,
        "UPDATE sources SET fetched_at = now() - interval '10 days' WHERE url = $1",
        "https://old.example",
    )

    fresh = await pg_store.fresh_urls(
        ["https://new.example", "https://old.example", "https://unknown.example"], 7
    )
    assert fresh == {"https://new.example"}
    assert await pg_store.fresh_urls([], 7) == set()

    assert await pg_store.document_hash("https://unknown.example") is None
    assert len(await pg_store.document_hash("https://new.example")) == 64

    await pg_store.touch_source("https://old.example")
    assert "https://old.example" in await pg_store.fresh_urls(["https://old.example"], 7)


# ---- search ----


async def test_dense_and_keyword_search(pg_store):
    await _upsert(
        pg_store,
        "https://a.example",
        "reciprocal rank fusion merges rankings",
        "pgvector stores embeddings in postgres",
    )
    dense = await pg_store.dense_search(embedder.embed_query("rank fusion rankings"), k=1)
    assert dense[0].content == "reciprocal rank fusion merges rankings"
    assert 0 < dense[0].score <= 1

    sparse = await pg_store.keyword_search("postgres embeddings", k=5)
    assert [r.content for r in sparse] == ["pgvector stores embeddings in postgres"]
    assert sparse[0].source_url == "https://a.example"


async def test_hybrid_retrieval_over_the_real_store(pg_store):
    await _upsert(pg_store, "https://a.example", "bm25 ranks by term frequency")
    await _upsert(pg_store, "https://b.example", "hnsw is a graph index for vectors")
    result = await Retriever(pg_store, embedder).retrieve("hnsw graph index", strategy="hybrid")
    assert result.chunks[0].source_url == "https://b.example"


# ---- embedding model guard ----


async def test_embedding_model_guard(pg_store):
    await pg_store.check_embedding_model("model-a")
    await pg_store.check_embedding_model("model-a")
    await pg_store.check_embedding_model("model-b")  # memory is empty: switching is fine

    await _upsert(pg_store, "https://a.example", "some chunk")
    with pytest.raises(EmbeddingModelMismatch, match="memory holds vectors from model-b"):
        await pg_store.check_embedding_model("model-a")


# ---- frozen mode ----


async def test_frozen_mode_answers_from_pgvector_without_the_web(pg_store, monkeypatch):
    from src.agents import worker as worker_module
    from src.orchestrator import Orchestrator

    def forbidden(name):
        async def call(*args, **kwargs):
            raise AssertionError(f"{name} called in frozen mode")

        return call

    for name in ("tavily_search", "wikipedia_search", "arxiv_search", "scrape_many"):
        monkeypatch.setattr(worker_module, name, forbidden(name))
    await _upsert(pg_store, "https://rrf.example", "RRF sums reciprocal ranks of each list.")
    await _upsert(pg_store, "https://bm25.example", "BM25 scores term frequency.")
    plan = {"subquestions": [{"id": "q1", "question": "How does RRF fuse ranks?"}]}
    orch = Orchestrator(
        pg_store,
        retrieval_strategy="hybrid",
        embedder=embedder,
        llm=FakeLLM("RRF adds reciprocal ranks [1]."),
        mode="frozen",
        plans={"What is RRF?": Plan.model_validate(plan)},
    )

    first = await orch.run("What is RRF?")
    second = await orch.run("What is RRF?")

    ids = [c.chunk_id for c in first.worker_results[0].chunks]
    assert ids and ids == [c.chunk_id for c in second.worker_results[0].chunks]
    assert first.worker_results[0].chunks[0].source_url == "https://rrf.example"
    assert first.cost["tool_calls"] == 0 and first.error is None


# ---- the user's documents ----


async def test_documents_and_web_pages_are_searched_apart(pg_store):
    await _upsert(pg_store, "https://a.example", "The launch is public.")
    stored = await add_document(
        pg_store, embedder, "plan.pdf", make_pdf("The launch is secret.", "Ship in May.")
    )
    assert (stored.status, stored.chunks) == ("inserted", 2)
    vector = embedder.embed_query("the launch")
    for search in (
        lambda ns: pg_store.dense_search(vector, 5, ns),
        lambda ns: pg_store.keyword_search("launch", 5, ns),
    ):
        assert {c.source_url for c in await search("web")} == {"https://a.example"}
        docs = await search("docs")
        assert docs[0].source_url == "upload://plan.pdf#page=1" and docs[0].namespace == "docs"
    assert [c.namespace for c in await pg_store.dense_search(vector, 5)] == ["web"]  # the default

    [listed] = await pg_store.list_documents()
    assert (listed["name"], listed["chunks"]) == ("plan.pdf", 2)
    assert not await pg_store.delete_document("https://a.example")  # not a document
    assert await pg_store.delete_document(stored.url)
    assert await pg_store.count_chunks() == 1


async def test_a_url_stays_in_its_namespace(pg_store):
    await add_document(pg_store, embedder, "a.md", b"mine")
    with pytest.raises(ValueError, match="another namespace"):
        await _upsert(pg_store, "upload://a.md", "a web page posing as it")
    with pytest.raises(ValueError, match="unknown namespace"):
        await pg_store.dense_search(embedder.embed_query("x"), 5, "docs' OR true --")


async def test_a_few_documents_are_found_among_many_web_chunks(pg_store):
    # One HNSW index for both would find the nearest web chunks and filter
    # them all out. Every web chunk here is nearer to the query than the
    # document is, and there are more of them than the index looks at.
    texts = [f"launch plan {i}" for i in range(400)]
    await _upsert(pg_store, "https://a.example", *texts)
    await add_document(pg_store, embedder, "a.md", b"launch budget of the whole northern team")
    async with (await pg_store.connect()).acquire() as conn:
        await conn.execute("ANALYZE chunks")
    for _ in range(8):  # past the point where Postgres may switch to a cached plan
        found = await pg_store.dense_search(embedder.embed_query("launch plan"), 5, "docs")
        assert [c.source_url for c in found] == ["upload://a.md"]
