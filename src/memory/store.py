"""
Memory store (pgvector on Postgres).

Owns the connection pool and all SQL. Exposes:
  - init_schema()                 apply pending migrations (see migrate.py) at startup
  - check_embedding_model(name)   refuse to mix vectors from two embedding models
  - upsert_document(...)          write a scraped doc + its chunks (with embeddings)
  - dense_search(vec, k)          vector cosine nearest neighbours  -> the 'dense' arm
  - keyword_search(query, k)      full-text ranking (~BM25)         -> the 'sparse' arm

We register pgvector's asyncpg codec so we can pass/receive Python lists directly.
"""

from __future__ import annotations

from dataclasses import dataclass

import asyncpg
from pgvector.asyncpg import register_vector

from src.config import settings
from src.memory.migrate import apply_migrations


class EmbeddingModelMismatch(RuntimeError):
    """The database holds vectors from a different embedding model."""

    def __init__(self, stored: str, configured: str):
        super().__init__(
            f"memory holds vectors from {stored}, but EMBEDDING_MODEL is {configured}. "
            "Vectors from different models can't be compared. Use the old model, or "
            "start with empty memory: docker compose down -v && docker compose up -d"
        )
        self.stored = stored
        self.configured = configured


@dataclass
class Retrieved:
    chunk_id: int
    content: str
    source_url: str | None
    source_title: str | None
    score: float  # dense: cosine similarity; keyword: ts_rank


class MemoryStore:
    def __init__(self, dsn: str | None = None):
        self.dsn = dsn or settings.database_url
        self._pool: asyncpg.Pool | None = None

    async def connect(self):
        if self._pool is None:
            self._pool = await asyncpg.create_pool(
                self.dsn, min_size=1, max_size=5, init=self._init_conn
            )
        return self._pool

    @staticmethod
    async def _init_conn(conn):
        # Ensure the pgvector extension exists BEFORE registering the codec,
        # otherwise register_vector() fails with "unknown type: public.vector"
        # on a fresh database (the type doesn't exist until the extension is made).
        await conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        await register_vector(conn)

    async def close(self):
        if self._pool:
            await self._pool.close()
            self._pool = None

    async def init_schema(self) -> list[int]:
        """Bring the database up to the latest schema; return the versions applied."""
        pool = await self.connect()
        async with pool.acquire() as conn:
            return await apply_migrations(conn)

    async def check_embedding_model(self, model_name: str) -> None:
        """Record the embedding model, or raise if memory holds another model's vectors.

        Switching models is allowed while memory has no chunks.
        """
        pool = await self.connect()
        async with pool.acquire() as conn:
            async with conn.transaction():
                stored = await conn.fetchval(
                    "SELECT value FROM memory_meta WHERE key = 'embedding_model' FOR UPDATE"
                )
                if stored == model_name:
                    return
                if stored is not None and await conn.fetchval(
                    "SELECT EXISTS (SELECT 1 FROM chunks)"
                ):
                    raise EmbeddingModelMismatch(stored, model_name)
                await conn.execute(
                    """INSERT INTO memory_meta (key, value) VALUES ('embedding_model', $1)
                       ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value""",
                    model_name,
                )

    # ---- writes ----
    async def upsert_document(
        self,
        url: str,
        title: str | None,
        content: str,
        chunks: list,  # list[Chunk]
        embeddings: list[list[float]],
    ) -> int:
        pool = await self.connect()
        async with pool.acquire() as conn:
            async with conn.transaction():
                source_id = await conn.fetchval(
                    """INSERT INTO sources (url, title) VALUES ($1, $2)
                       ON CONFLICT (url) DO UPDATE SET title = EXCLUDED.title
                       RETURNING id""",
                    url,
                    title,
                )
                doc_id = await conn.fetchval(
                    "INSERT INTO documents (source_id, content) VALUES ($1, $2) RETURNING id",
                    source_id,
                    content,
                )
                rows = [
                    (doc_id, url, title, c.content, emb, c.token_count)
                    for c, emb in zip(chunks, embeddings, strict=True)
                ]
                await conn.executemany(
                    """INSERT INTO chunks
                       (document_id, source_url, source_title, content, embedding, token_count)
                       VALUES ($1, $2, $3, $4, $5, $6)""",
                    rows,
                )
        return doc_id

    # ---- reads ----
    async def dense_search(self, query_embedding: list[float], k: int) -> list[Retrieved]:
        pool = await self.connect()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """SELECT id, content, source_url, source_title,
                          1 - (embedding <=> $1) AS score
                   FROM chunks
                   ORDER BY embedding <=> $1
                   LIMIT $2""",
                query_embedding,
                k,
            )
        return [
            Retrieved(r["id"], r["content"], r["source_url"], r["source_title"], float(r["score"]))
            for r in rows
        ]

    async def keyword_search(self, query: str, k: int) -> list[Retrieved]:
        pool = await self.connect()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """SELECT id, content, source_url, source_title,
                          ts_rank_cd(content_tsv, websearch_to_tsquery('english', $1)) AS score
                   FROM chunks
                   WHERE content_tsv @@ websearch_to_tsquery('english', $1)
                   ORDER BY score DESC
                   LIMIT $2""",
                query,
                k,
            )
        return [
            Retrieved(r["id"], r["content"], r["source_url"], r["source_title"], float(r["score"]))
            for r in rows
        ]

    async def count_chunks(self) -> int:
        pool = await self.connect()
        async with pool.acquire() as conn:
            return await conn.fetchval("SELECT count(*) FROM chunks")


# A module-level singleton is convenient for the orchestrator + streamlit app.
store = MemoryStore()
