"""Migration file loading and the apply loop, checked without a database.

Applying real SQL to Postgres is covered by tests/integration/.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

import pytest

from src.memory.migrate import MIGRATIONS_DIR, Migration, apply_migrations, load_migrations


def _write(directory, *names):
    for name in names:
        (directory / name).write_text(f"-- {name}\n")


def test_shipped_migrations_load_in_order():
    migrations = load_migrations(MIGRATIONS_DIR)
    assert migrations[0].name == "001_init.sql"
    assert [m.version for m in migrations] == list(range(1, len(migrations) + 1))


def test_loads_sorted_by_version(tmp_path):
    _write(tmp_path, "002_b.sql", "001_a.sql", "003_c.sql")
    assert [m.name for m in load_migrations(tmp_path)] == ["001_a.sql", "002_b.sql", "003_c.sql"]


def test_ignores_non_sql_files(tmp_path):
    _write(tmp_path, "001_a.sql", "README.md")
    assert [m.name for m in load_migrations(tmp_path)] == ["001_a.sql"]


@pytest.mark.parametrize("bad", ["1_init.sql", "001-init.sql", "001_Init.sql", "init.sql"])
def test_rejects_bad_names(tmp_path, bad):
    _write(tmp_path, bad)
    with pytest.raises(ValueError, match="bad migration file name"):
        load_migrations(tmp_path)


def test_rejects_duplicate_versions(tmp_path):
    _write(tmp_path, "001_a.sql", "001_b.sql")
    with pytest.raises(ValueError, match="duplicate"):
        load_migrations(tmp_path)


def test_rejects_gaps(tmp_path):
    _write(tmp_path, "001_a.sql", "003_c.sql")
    with pytest.raises(ValueError, match="without gaps"):
        load_migrations(tmp_path)


class FakeConn:
    """Records SQL; `schema_version` starts with the given versions."""

    def __init__(self, applied=()):
        self.applied = set(applied)
        self.executed: list[str] = []

    @asynccontextmanager
    async def transaction(self):
        yield

    async def execute(self, sql, *args):
        self.executed.append(sql)
        if sql.startswith("INSERT INTO schema_version"):
            self.applied.add(args[0])

    async def fetch(self, sql, *args):
        return [{"version": v} for v in sorted(self.applied)]


MIGRATIONS = [Migration(1, "001_a.sql", "-- a"), Migration(2, "002_b.sql", "-- b")]


async def test_applies_all_on_a_fresh_database():
    conn = FakeConn()
    assert await apply_migrations(conn, MIGRATIONS) == [1, 2]
    assert "-- a" in conn.executed and "-- b" in conn.executed
    assert conn.applied == {1, 2}


async def test_skips_applied_migrations():
    conn = FakeConn(applied={1})
    assert await apply_migrations(conn, MIGRATIONS) == [2]
    assert "-- a" not in conn.executed


async def test_second_run_is_a_no_op():
    conn = FakeConn()
    await apply_migrations(conn, MIGRATIONS)
    assert await apply_migrations(conn, MIGRATIONS) == []


async def test_takes_the_lock_first():
    conn = FakeConn()
    await apply_migrations(conn, MIGRATIONS)
    assert "pg_advisory_xact_lock" in conn.executed[0]


async def test_refuses_a_database_from_newer_code():
    conn = FakeConn(applied={1, 2, 3})
    with pytest.raises(RuntimeError, match="newer version"):
        await apply_migrations(conn, MIGRATIONS)
