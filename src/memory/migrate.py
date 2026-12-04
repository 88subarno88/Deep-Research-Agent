"""
Numbered SQL migrations for the memory store.

Each file in migrations/ is named NNN_short_name.sql. Versions start at 001 and
have no gaps. The `schema_version` table records which ones a database has
applied; `apply_migrations` runs the rest in order.

Why not one schema.sql with CREATE TABLE IF NOT EXISTS: that can create a table
but never change one, so adding a column to an existing database needs a
real migration.

All pending migrations run in one transaction, behind an advisory lock, so a
failed migration leaves the database unchanged and two processes starting at
once don't both apply the same file.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

MIGRATIONS_DIR = Path(__file__).parent / "migrations"

_FILENAME = re.compile(r"^(\d{3})_[a-z0-9_]+\.sql$")

# Arbitrary constant that identifies this app's migration lock
# (pg_advisory_xact_lock takes a bigint key).
_LOCK_KEY = 0x44524100

_CREATE_VERSION_TABLE = """
CREATE TABLE IF NOT EXISTS schema_version (
    version    INTEGER PRIMARY KEY,
    name       TEXT NOT NULL,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
)
"""


@dataclass(frozen=True)
class Migration:
    version: int
    name: str  # file name, e.g. "001_init.sql"
    sql: str


def load_migrations(directory: Path = MIGRATIONS_DIR) -> list[Migration]:
    """Read every migration file, sorted by version.

    Raises ValueError for a .sql file with a bad name, a duplicate version, or a
    gap in the numbering: each would make "which migrations has this database
    applied" ambiguous.
    """
    migrations: list[Migration] = []
    for path in sorted(directory.glob("*.sql")):
        match = _FILENAME.match(path.name)
        if not match:
            raise ValueError(f"bad migration file name {path.name!r}: expected NNN_name.sql")
        migrations.append(Migration(int(match.group(1)), path.name, path.read_text()))

    versions = [m.version for m in migrations]
    if len(set(versions)) != len(versions):
        raise ValueError(f"duplicate migration versions in {directory}")
    if versions != list(range(1, len(versions) + 1)):
        raise ValueError(f"migration versions must run 1, 2, 3... without gaps; got {versions}")
    return migrations


async def apply_migrations(conn, migrations: list[Migration] | None = None) -> list[int]:
    """Apply pending migrations on an asyncpg connection; return the versions applied."""
    if migrations is None:
        migrations = load_migrations()

    async with conn.transaction():
        await conn.execute("SELECT pg_advisory_xact_lock($1)", _LOCK_KEY)
        await conn.execute(_CREATE_VERSION_TABLE)
        applied = {row["version"] for row in await conn.fetch("SELECT version FROM schema_version")}

        latest_known = migrations[-1].version if migrations else 0
        if applied and max(applied) > latest_known:
            raise RuntimeError(
                f"database is at schema version {max(applied)}, but this code only knows "
                f"migrations up to {latest_known}: it was migrated by a newer version"
            )

        done: list[int] = []
        for m in migrations:
            if m.version in applied:
                continue
            log.info("applying migration %s", m.name)
            await conn.execute(m.sql)
            await conn.execute(
                "INSERT INTO schema_version (version, name) VALUES ($1, $2)", m.version, m.name
            )
            done.append(m.version)
    return done
