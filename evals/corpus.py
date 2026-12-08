"""
Frozen corpora: one snapshot of memory that every benchmark run reads.

    python -m evals.corpus restore --version v1 [--replace]
    python -m evals.corpus verify  --version v1

A corpus version lives in three files under corpus/:

  corpus_<v>.dump           pg_dump of the memory database (not in git and
                            not published; see ADR 0002)
  corpus_<v>.manifest.json  how it was built, its row counts, a fingerprint
                            of every chunk, and the dump's sha256
  plans_<v>.jsonl           each question's saved plan, so every strategy
                            researches the same sub-questions

and in its own database, dra_corpus_<v>, on the same server as DATABASE_URL.
evals/build_corpus.py makes a version; `restore` loads the dump into a fresh
database and checks it against the manifest; `verify` repeats the check.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import asyncpg

from src.agents.planner import Plan
from src.config import settings
from src.memory.store import MemoryStore

CORPUS_DIR = Path(__file__).resolve().parent.parent / "corpus"
_VERSION = re.compile(r"^v[0-9]+[a-z0-9_]*$")


class CorpusError(ValueError):
    """A corpus is missing, incomplete, or doesn't match its manifest."""


@dataclass(frozen=True)
class CorpusFiles:
    dump: Path
    manifest: Path
    plans: Path


def check_version(version: str) -> str:
    if not _VERSION.match(version):
        raise CorpusError(f"corpus version {version!r} should look like v1 or v2")
    return version


def files(version: str, corpus_dir: Path = CORPUS_DIR) -> CorpusFiles:
    check_version(version)
    return CorpusFiles(
        dump=corpus_dir / f"corpus_{version}.dump",
        manifest=corpus_dir / f"corpus_{version}.manifest.json",
        plans=corpus_dir / f"plans_{version}.jsonl",
    )


def database_name(version: str) -> str:
    return f"dra_corpus_{check_version(version)}"


def database_url(version: str, base: str | None = None) -> str:
    """DATABASE_URL with its database swapped for the corpus's own."""
    parts = urlsplit(base or settings.database_url)
    return urlunsplit(parts._replace(path="/" + database_name(version)))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# ---- the saved files ----


def load_manifest(version: str, corpus_dir: Path = CORPUS_DIR) -> dict:
    path = files(version, corpus_dir).manifest
    if not path.exists():
        raise CorpusError(f"no manifest for corpus {version} ({path})")
    manifest = json.loads(path.read_text())
    if not manifest.get("finished_at"):
        raise CorpusError(f"corpus {version} was never finished; resume its build first")
    return manifest


def read_plan_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_plans(version: str, corpus_dir: Path = CORPUS_DIR) -> dict[str, Plan]:
    """Question text -> the plan saved when the corpus was built."""
    rows = read_plan_rows(files(version, corpus_dir).plans)
    if not rows:
        raise CorpusError(f"no saved plans for corpus {version}")
    return {row["question"]: Plan(subquestions=row["subquestions"]) for row in rows}


# ---- the database ----


async def verify(store: MemoryStore, manifest: dict) -> dict:
    """Raise CorpusError unless the database holds exactly the manifest's corpus."""
    stats = await store.corpus_stats()
    expected = {**manifest["counts"], "chunk_fingerprint": manifest["chunk_fingerprint"]}
    wrong = {k: (stats.get(k), v) for k, v in expected.items() if stats.get(k) != v}
    if wrong:
        detail = ", ".join(
            f"{k}: database {got}, manifest {want}" for k, (got, want) in wrong.items()
        )
        raise CorpusError(
            f"the database doesn't match corpus {manifest['version']} ({detail}). "
            f"Restore it: make corpus-restore CORPUS={manifest['version']}"
        )
    return stats


async def _admin(sql: str, base: str | None = None) -> None:
    conn = await asyncpg.connect(base or settings.database_url)
    try:
        await conn.execute(sql)
    finally:
        await conn.close()


async def database_exists(version: str, base: str | None = None) -> bool:
    conn = await asyncpg.connect(base or settings.database_url)
    try:
        return bool(
            await conn.fetchval(
                "SELECT EXISTS (SELECT 1 FROM pg_database WHERE datname = $1)",
                database_name(version),
            )
        )
    finally:
        await conn.close()


async def create_database(version: str, base: str | None = None, *, replace: bool = False):
    name = database_name(version)  # checked by the version pattern: safe to quote
    if replace:
        await _admin(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)', base)
    elif await database_exists(version, base):
        raise CorpusError(f"database {name} already exists; pass --replace to rebuild it")
    await _admin(f'CREATE DATABASE "{name}"', base)


# Debian and Ubuntu install each PostgreSQL major version's tools here.
PG_VERSIONED_BIN = "/usr/lib/postgresql/{major}/bin"


def _tool_major(path: str) -> int | None:
    """16 for "pg_dump (PostgreSQL) 16.15 (Ubuntu ...)"."""
    out = subprocess.run([path, "--version"], capture_output=True, text=True).stdout
    match = re.search(r"\)\s+(\d+)", out)
    return int(match.group(1)) if match else None


def pg_tool(name: str, server_major: int) -> str:
    """The pg_dump or pg_restore whose major version matches the server's.

    A newer pg_dump writes settings an older server rejects: pg_dump 17's
    dumps set transaction_timeout, and restoring one into PostgreSQL 16 fails.
    So the versioned install is tried first, then the one on PATH.
    """
    found = []
    for path in (str(Path(PG_VERSIONED_BIN.format(major=server_major)) / name), shutil.which(name)):
        if path and Path(path).is_file():
            major = _tool_major(path)
            if major == server_major:
                return path
            found.append(f"{path} is version {major}")
    raise CorpusError(
        f"{name} must be PostgreSQL {server_major} to match the server"
        + (f" ({'; '.join(found)})" if found else "")
        + f". On Ubuntu: apt install postgresql-client-{server_major}"
    )


async def server_major(dsn: str) -> int:
    conn = await asyncpg.connect(dsn)
    try:
        return int(await conn.fetchval("SHOW server_version_num")) // 10_000
    finally:
        await conn.close()


async def dump(dsn: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tool = pg_tool("pg_dump", await server_major(dsn))
    args = [tool, "--format=custom", "--no-owner", "--no-privileges"]
    await asyncio.to_thread(
        subprocess.run, [*args, f"--dbname={dsn}", f"--file={path}"], check=True
    )


async def pg_restore(dsn: str, path: Path) -> None:
    tool = pg_tool("pg_restore", await server_major(dsn))
    args = [tool, "--no-owner", "--no-privileges", "--exit-on-error"]
    await asyncio.to_thread(subprocess.run, [*args, f"--dbname={dsn}", str(path)], check=True)


async def restore(
    version: str,
    *,
    replace: bool = False,
    corpus_dir: Path = CORPUS_DIR,
    base: str | None = None,
) -> dict:
    """Load the dump into a fresh database and check it; return its stats."""
    manifest = load_manifest(version, corpus_dir)
    dump_file = files(version, corpus_dir).dump
    if not dump_file.exists():
        raise CorpusError(
            f"{dump_file} is missing. Dumps hold third-party page text and aren't "
            "published: ask the maintainer for it, or build a new corpus (make corpus)."
        )
    if file_sha256(dump_file) != manifest["dump"]["sha256"]:
        raise CorpusError(f"{dump_file} doesn't match the sha256 in the manifest")
    await create_database(version, base, replace=replace)
    await pg_restore(database_url(version, base), dump_file)
    return await verify_database(version, manifest, base)


async def verify_database(version: str, manifest: dict, base: str | None = None) -> dict:
    store = MemoryStore(database_url(version, base))
    try:
        return await verify(store, manifest)
    finally:
        await store.close()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=["restore", "verify"])
    ap.add_argument("--version", required=True, help="corpus version, e.g. v1")
    ap.add_argument("--replace", action="store_true", help="drop the database first if it exists")
    args = ap.parse_args(argv)
    try:
        if args.command == "restore":
            stats = asyncio.run(restore(args.version, replace=args.replace))
        else:
            stats = asyncio.run(verify_database(args.version, load_manifest(args.version)))
    except CorpusError as exc:
        sys.exit(f"error: {exc}")
    print(f"corpus {args.version} OK: {stats['chunks']} chunks from {stats['documents']} documents")


if __name__ == "__main__":
    main()
