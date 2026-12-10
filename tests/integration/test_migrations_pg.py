"""Migrations applied to real, empty Postgres databases."""

from __future__ import annotations

import asyncio

import asyncpg
from pgvector.asyncpg import register_vector

from src.memory.migrate import MIGRATIONS_DIR, apply_migrations, load_migrations
from src.memory.store import content_hash
from tests.integration.conftest import INTEGRATION

pytestmark = INTEGRATION

ALL = load_migrations()


def _upto(version: int):
    return [m for m in ALL if m.version <= version]


async def _connect(dsn: str) -> asyncpg.Connection:
    return await asyncpg.connect(dsn)


async def test_fresh_database_gets_every_migration_once(make_database):
    conn = await _connect(await make_database())
    try:
        assert await apply_migrations(conn) == [m.version for m in ALL]
        assert await apply_migrations(conn) == []
        rows = await conn.fetch("SELECT version, name FROM schema_version ORDER BY version")
        assert [(r["version"], r["name"]) for r in rows] == [(m.version, m.name) for m in ALL]
        tables = {
            r["tablename"]
            for r in await conn.fetch("SELECT tablename FROM pg_tables WHERE schemaname='public'")
        }
        assert {"sources", "documents", "chunks", "memory_meta", "jobs", "job_events"} <= tables
        assert "query_cache" not in tables
    finally:
        await conn.close()


async def test_database_created_by_the_old_schema_sql_upgrades(make_database):
    # Before migrations existed, schema.sql (now 001_init.sql) was run directly
    # on every startup, so old databases have the tables but no schema_version.
    conn = await _connect(await make_database())
    try:
        await conn.execute((MIGRATIONS_DIR / "001_init.sql").read_text())
        assert await apply_migrations(conn) == [m.version for m in ALL]
    finally:
        await conn.close()


async def test_004_removes_duplicate_documents_and_backfills_hashes(make_database):
    conn = await _connect(await make_database())
    try:
        await apply_migrations(conn, _upto(3))
        await register_vector(conn)
        source = await conn.fetchval(
            "INSERT INTO sources (url) VALUES ('https://a.example') RETURNING id"
        )
        for text in ["first fetch", "second fetch: Ünïcödé 東京"]:
            doc = await conn.fetchval(
                "INSERT INTO documents (source_id, content) VALUES ($1, $2) RETURNING id",
                source,
                text,
            )
            await conn.execute(
                "INSERT INTO chunks (document_id, content, embedding) VALUES ($1, $2, $3)",
                doc,
                text,
                [0.1] * 384,
            )

        await apply_migrations(conn)

        docs = await conn.fetch("SELECT content, content_hash FROM documents")
        assert [d["content"] for d in docs] == ["second fetch: Ünïcödé 東京"]  # newest kept
        # The SQL hash matches the one Python computes for new documents.
        assert docs[0]["content_hash"] == content_hash(docs[0]["content"])
        assert await conn.fetchval("SELECT count(*) FROM chunks") == 1
    finally:
        await conn.close()


async def test_003_records_minilm_for_chunks_stored_before_it(make_database):
    conn = await _connect(await make_database())
    try:
        await apply_migrations(conn, _upto(2))
        await register_vector(conn)
        source = await conn.fetchval("INSERT INTO sources (url) VALUES ('u') RETURNING id")
        doc = await conn.fetchval(
            "INSERT INTO documents (source_id, content) VALUES ($1, 'x') RETURNING id", source
        )
        await conn.execute(
            "INSERT INTO chunks (document_id, content, embedding) VALUES ($1, 'x', $2)",
            doc,
            [0.1] * 384,
        )
        await apply_migrations(conn)
        assert (
            await conn.fetchval("SELECT value FROM memory_meta WHERE key = 'embedding_model'")
            == "all-MiniLM-L6-v2"
        )
    finally:
        await conn.close()


async def test_concurrent_runners_apply_each_migration_once(make_database):
    dsn = await make_database()
    a, b = await _connect(dsn), await _connect(dsn)
    try:
        first, second = await asyncio.gather(apply_migrations(a), apply_migrations(b))
        assert sorted(first + second) == [m.version for m in ALL]
    finally:
        await a.close()
        await b.close()
