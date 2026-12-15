"""
Memory store (pgvector on Postgres).

Owns the connection pool and all SQL. Exposes:
  - init_schema()                 apply pending migrations (see migrate.py) at startup
  - check_embedding_model(name)   refuse to mix vectors from two embedding models
  - upsert_document(...)          store a page as its source's one document:
                                  skip it if unchanged, replace it if changed
  - document_hash / fresh_urls    let the worker skip unchanged or recent pages
  - dense_search(vec, k)          vector cosine nearest neighbours  -> the 'dense' arm
  - keyword_search(query, k)      full-text ranking (~BM25)         -> the 'sparse' arm
  - list_documents, delete_document  the user's own documents (src/memory/documents.py)

Every source and chunk is in one namespace: "web" for pages the agent fetched,
"docs" for the user's own documents. A search reads exactly one, "web" unless
told otherwise, so a private document can't turn up in a web answer.

We register pgvector's asyncpg codec so we can pass/receive Python lists directly.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import asyncpg
from pgvector.asyncpg import register_vector

from src.config import settings
from src.memory.migrate import apply_migrations

NAMESPACES = ("web", "docs")


def _literal(namespace: str) -> str:
    """The namespace as an SQL literal. Not a query parameter: Postgres uses a
    partial index only when it sees the value while planning (migration 006)."""
    if namespace not in NAMESPACES:
        raise ValueError(f"unknown namespace {namespace!r}; expected one of {NAMESPACES}")
    return f"'{namespace}'"


def content_hash(text: str) -> str:
    """SHA-256 of the UTF-8 text, in hex. Migration 004 computes the same in SQL."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class EmbeddingModelMismatch(RuntimeError):
    """The database holds vectors from a different embedding model."""

    def __init__(self, stored: str, configured: str):
        super().__init__(
            f"memory holds vectors from {stored}, but EMBEDDING_MODEL is {configured}. "
            "Vectors from different models can't be compared. Use the old model, or "
            "start with empty memory: docker compose down -v && docker compose up -d db"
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
    namespace: str = "web"


class MemoryStore:
    def __init__(self, dsn: str | None = None):
        self.dsn = dsn or settings.database_url
        self._pool: asyncpg.Pool | None = None

    async def connect(self):
        if self._pool is None:
            # Idle connections close after a minute: a serverless Postgres
            # (Neon) suspends after 5 idle minutes and drops them, and a pool
            # would hand out the dead connection.
            self._pool = await asyncpg.create_pool(
                self.dsn,
                min_size=1,
                max_size=5,
                init=self._init_conn,
                max_inactive_connection_lifetime=60,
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
        namespace: str = "web",
    ) -> str:
        """Store a page as the one document of its source.

        Returns "inserted" for a new source, "unchanged" if the stored copy has
        the same content (nothing is written but the fetch time), or "replaced"
        if the content changed (the old document and its chunks are deleted).

        A chunk whose metadata has its own url and title (a PDF's page) keeps
        them. A URL stays in the namespace it was first stored in.

        Upserting the source row locks it, so two workers storing the same URL
        at once take turns, and the second sees the first one's document.
        """
        _literal(namespace)  # validates it
        digest = content_hash(content)
        pool = await self.connect()
        async with pool.acquire() as conn:
            async with conn.transaction():
                source_id = await conn.fetchval(
                    """INSERT INTO sources (url, title, namespace) VALUES ($1, $2, $3)
                       ON CONFLICT (url)
                       DO UPDATE SET title = EXCLUDED.title, fetched_at = now()
                       WHERE sources.namespace = EXCLUDED.namespace
                       RETURNING id""",
                    url,
                    title,
                    namespace,
                )
                if source_id is None:
                    raise ValueError(f"{url} is already stored in another namespace")
                old = await conn.fetchrow(
                    "SELECT id, content_hash FROM documents WHERE source_id = $1", source_id
                )
                if old is not None and old["content_hash"] == digest:
                    return "unchanged"
                if old is not None:
                    await conn.execute("DELETE FROM documents WHERE id = $1", old["id"])

                doc_id = await conn.fetchval(
                    """INSERT INTO documents (source_id, content, content_hash)
                       VALUES ($1, $2, $3) RETURNING id""",
                    source_id,
                    content,
                    digest,
                )
                rows = [
                    (
                        doc_id,
                        c.metadata.get("url") or url,
                        c.metadata.get("title") or title,
                        c.content,
                        emb,
                        c.token_count,
                        namespace,
                    )
                    for c, emb in zip(chunks, embeddings, strict=True)
                ]
                await conn.executemany(
                    """INSERT INTO chunks
                       (document_id, source_url, source_title, content, embedding, token_count,
                        namespace)
                       VALUES ($1, $2, $3, $4, $5, $6, $7)""",
                    rows,
                )
        return "inserted" if old is None else "replaced"

    async def touch_source(self, url: str) -> None:
        """Mark a source as just fetched, after finding its content unchanged."""
        pool = await self.connect()
        async with pool.acquire() as conn:
            await conn.execute("UPDATE sources SET fetched_at = now() WHERE url = $1", url)

    async def document_hash(self, url: str) -> str | None:
        """Content hash of the stored copy of `url`, or None if there isn't one."""
        pool = await self.connect()
        async with pool.acquire() as conn:
            return await conn.fetchval(
                """SELECT d.content_hash FROM documents d
                   JOIN sources s ON s.id = d.source_id
                   WHERE s.url = $1""",
                url,
            )

    async def fresh_urls(self, urls: list[str], max_age_days: float) -> set[str]:
        """The URLs among `urls` that are stored and were fetched within max_age_days."""
        if not urls:
            return set()
        pool = await self.connect()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """SELECT s.url FROM sources s
                   JOIN documents d ON d.source_id = s.id
                   WHERE s.url = ANY($1::text[])
                     AND s.fetched_at > now() - $2 * interval '1 day'""",
                list(urls),
                float(max_age_days),
            )
        return {r["url"] for r in rows}

    # ---- reads ----
    async def dense_search(
        self, query_embedding: list[float], k: int, namespace: str = "web"
    ) -> list[Retrieved]:
        pool = await self.connect()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                f"""SELECT id, content, source_url, source_title, namespace,
                          1 - (embedding <=> $1) AS score
                   FROM chunks
                   WHERE namespace = {_literal(namespace)}
                   ORDER BY embedding <=> $1
                   LIMIT $2""",
                query_embedding,
                k,
            )
        return [_retrieved(r) for r in rows]

    async def keyword_search(self, query: str, k: int, namespace: str = "web") -> list[Retrieved]:
        pool = await self.connect()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                f"""SELECT id, content, source_url, source_title, namespace,
                          ts_rank_cd(content_tsv, websearch_to_tsquery('english', $1)) AS score
                   FROM chunks
                   WHERE namespace = {_literal(namespace)}
                     AND content_tsv @@ websearch_to_tsquery('english', $1)
                   ORDER BY score DESC
                   LIMIT $2""",
                query,
                k,
            )
        return [_retrieved(r) for r in rows]

    async def list_documents(self) -> list[dict]:
        """The user's documents, newest first: name, url, when added, chunks."""
        pool = await self.connect()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """SELECT s.title AS name, s.url, s.fetched_at AS added_at,
                          (SELECT count(*) FROM chunks c
                           JOIN documents d ON d.id = c.document_id
                           WHERE d.source_id = s.id) AS chunks
                   FROM sources s WHERE s.namespace = 'docs'
                   ORDER BY s.fetched_at DESC, s.id DESC"""
            )
        return [dict(r) for r in rows]

    async def delete_document(self, url: str) -> bool:
        """Delete one of the user's documents and its chunks; False if there's none."""
        pool = await self.connect()
        async with pool.acquire() as conn:
            deleted = await conn.fetchval(
                "DELETE FROM sources WHERE url = $1 AND namespace = 'docs' RETURNING id", url
            )
        return deleted is not None

    async def count_chunks(self) -> int:
        pool = await self.connect()
        async with pool.acquire() as conn:
            return await conn.fetchval("SELECT count(*) FROM chunks")

    async def corpus_stats(self) -> dict:
        """Row counts and a fingerprint of every chunk's id and text.

        Two databases with the same fingerprint return the same chunks, with
        the same ids, for any query. pg_dump keeps ids, so a restored corpus
        must match the one it was dumped from.
        """
        pool = await self.connect()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                """SELECT (SELECT count(*) FROM sources) AS sources,
                          (SELECT count(*) FROM documents) AS documents,
                          count(*) AS chunks,
                          md5(coalesce(string_agg(id::text || ':' || md5(content), ','
                                                  ORDER BY id), '')) AS chunk_fingerprint
                   FROM chunks"""
            )
        return dict(row)


def _retrieved(row) -> Retrieved:
    return Retrieved(
        row["id"],
        row["content"],
        row["source_url"],
        row["source_title"],
        float(row["score"]),
        row["namespace"],
    )


# A module-level singleton is convenient for the orchestrator + streamlit app.
store = MemoryStore()
