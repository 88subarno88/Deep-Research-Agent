"""A frozen corpus survives pg_dump and pg_restore with the same chunks and ids."""

from __future__ import annotations

import asyncio
import json
import shutil
import uuid

import pytest

from evals import corpus as corpora
from evals.corpus import CorpusError
from src.memory.chunker import Chunk
from src.memory.store import MemoryStore
from tests.fakes import FakeEmbedder
from tests.integration.conftest import ADMIN_DSN, INTEGRATION, _admin

pytestmark = [
    *INTEGRATION,
    pytest.mark.skipif(not shutil.which("pg_restore"), reason="needs the PostgreSQL client"),
]

PAGES = {
    "https://rrf.example": ["RRF sums reciprocal ranks.", "k is usually 60."],
    "https://bm25.example": ["BM25 weighs term frequency.", "It saturates with k1."],
}


@pytest.fixture
def version():
    name = f"v0test{uuid.uuid4().hex[:10]}"
    yield name
    for db in (corpora.database_name(name), f"{corpora.database_name(name)}_src"):
        asyncio.run(_admin(f'DROP DATABASE IF EXISTS "{db}" WITH (FORCE)'))


async def _fill(dsn: str) -> dict:
    store = MemoryStore(dsn)
    embedder = FakeEmbedder()
    try:
        await store.init_schema()
        await store.check_embedding_model(embedder.model_name)
        for url, texts in PAGES.items():
            chunks = [Chunk(t, len(t.split())) for t in texts]
            await store.upsert_document(url, url, " ".join(texts), chunks, embedder.embed(texts))
        return await store.corpus_stats()
    finally:
        await store.close()


async def test_dump_and_restore_keep_the_corpus_identical(version, tmp_path):
    # Build in a source database, dump it, then restore into the corpus database.
    source = corpora.database_url(version, ADMIN_DSN).replace(
        corpora.database_name(version), f"{corpora.database_name(version)}_src"
    )
    await _admin(f'CREATE DATABASE "{corpora.database_name(version)}_src"')
    stats = await _fill(source)
    files = corpora.files(version, tmp_path)
    await corpora.dump(source, files.dump)
    manifest = {
        "version": version,
        "finished_at": "2026-12-07T00:00:00+00:00",
        "counts": {k: stats[k] for k in ("sources", "documents", "chunks")},
        "chunk_fingerprint": stats["chunk_fingerprint"],
        "dump": {"sha256": corpora.file_sha256(files.dump)},
    }
    files.manifest.write_text(json.dumps(manifest))

    restored = await corpora.restore(version, corpus_dir=tmp_path, base=ADMIN_DSN)

    assert restored == stats and stats["chunks"] == 4
    store = MemoryStore(corpora.database_url(version, ADMIN_DSN))
    try:
        hits = await store.keyword_search("reciprocal ranks", 5)
        assert [h.source_url for h in hits] == ["https://rrf.example"]
    finally:
        await store.close()

    with pytest.raises(CorpusError, match="already exists"):
        await corpora.restore(version, corpus_dir=tmp_path, base=ADMIN_DSN)
    files.dump.write_bytes(files.dump.read_bytes() + b"x")
    with pytest.raises(CorpusError, match="doesn't match the sha256"):
        await corpora.restore(version, replace=True, corpus_dir=tmp_path, base=ADMIN_DSN)
