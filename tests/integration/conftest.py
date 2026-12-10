"""Fixtures for tests against a real Postgres with pgvector.

Each test module here sets `pytestmark = INTEGRATION`: the `integration`
marker keeps it out of `make check`, and `enable_socket` lets it open the TCP
connection that the rest of the suite is denied.

Run them with `make test-integration` after `docker compose up -d`. They
connect to TEST_DATABASE_URL (default: the compose database) only to create
throwaway databases, so the data in your dev database is never touched.
"""

from __future__ import annotations

import asyncio
import os
import uuid

import asyncpg
import pytest

from src.memory.migrate import apply_migrations
from src.memory.store import MemoryStore

INTEGRATION = [pytest.mark.integration, pytest.mark.enable_socket]

ADMIN_DSN = os.environ.get(
    "TEST_DATABASE_URL", "postgresql://research:research@localhost:5433/research"
)


def _dsn_for(name: str) -> str:
    return ADMIN_DSN.rsplit("/", 1)[0] + "/" + name


async def _admin(sql: str) -> None:
    try:
        conn = await asyncpg.connect(ADMIN_DSN, timeout=5)
    except (OSError, asyncpg.PostgresError) as exc:
        pytest.fail(
            f"can't reach Postgres at TEST_DATABASE_URL ({exc}). "
            "Start it with `docker compose up -d`.",
            pytrace=False,
        )
    try:
        await conn.execute(sql)
    finally:
        await conn.close()


@pytest.fixture
async def make_database():
    """`await make_database()` creates an empty database; all are dropped after the test."""
    created: list[str] = []

    async def make() -> str:
        name = f"dra_test_{uuid.uuid4().hex[:12]}"
        await _admin(f'CREATE DATABASE "{name}"')
        created.append(name)
        return _dsn_for(name)

    yield make
    for name in created:
        await _admin(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


@pytest.fixture(scope="session")
def migrated_dsn():
    """One fully migrated database shared by the session's store tests."""
    name = f"dra_test_{uuid.uuid4().hex[:12]}"
    asyncio.run(_admin(f'CREATE DATABASE "{name}"'))
    dsn = _dsn_for(name)

    async def migrate():
        conn = await asyncpg.connect(dsn)
        try:
            await apply_migrations(conn)
        finally:
            await conn.close()

    asyncio.run(migrate())
    yield dsn
    asyncio.run(_admin(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))


@pytest.fixture
async def pg_store(migrated_dsn):
    """A MemoryStore on the shared database, emptied before each test."""
    store = MemoryStore(migrated_dsn)
    pool = await store.connect()
    async with pool.acquire() as conn:
        await conn.execute(
            "TRUNCATE sources, documents, chunks, memory_meta, jobs, job_events"
            " RESTART IDENTITY CASCADE"
        )
    yield store
    await store.close()
