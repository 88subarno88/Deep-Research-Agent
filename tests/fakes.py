"""
Offline stand-ins for the LLM, the embedder, the memory store and the API's
job store.

Unit tests use these instead of Ollama/Gemini, sentence-transformers and
Postgres, so they run in milliseconds with no network, GPU or database.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from itertools import count

from src.api.jobs import Job, JobEvent, new_job_id
from src.memory.store import EmbeddingModelMismatch, Retrieved, content_hash
from src.models.llm import LLMClient, LLMResponse

# A grader reply that accepts the passages (src/agents/worker.py GraderVerdict).
GRADE_SUFFICIENT = {"sufficient": True, "reasoning": "on topic", "rewritten_query": ""}


class FakeLLM(LLMClient):
    """Returns scripted replies, in order, and records every call.

    generate_structured is the real LLMClient one, so validation and cost
    recording behave exactly as in production.

    A reply can be a string, a dict (serialised to JSON), an exception
    instance (raised, to simulate a failed call), or a callable that receives
    the prompt and returns any of those. When the script runs out the last
    reply is repeated, so a single reply serves any number of calls.
    """

    def __init__(
        self,
        *replies: str | dict | BaseException | Callable[[str], str | dict | BaseException],
        provider: str = "ollama",
        model: str = "fake-model",
    ):
        if not replies:
            raise ValueError("FakeLLM needs at least one scripted reply")
        super().__init__(provider, model)
        self.replies = list(replies)
        self.calls: list[dict] = []
        self.preloads = 0

    async def preload(self) -> None:
        self.preloads += 1

    async def generate(
        self,
        prompt: str,
        system: str | None = None,
        schema: dict | None = None,
        temperature: float = 0.2,
        timeout: float = 600.0,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        index = min(len(self.calls), len(self.replies) - 1)
        self.calls.append(
            {
                "prompt": prompt,
                "system": system,
                "schema": schema,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        reply = self.replies[index]
        if callable(reply) and not isinstance(reply, BaseException):
            reply = reply(prompt)
        if isinstance(reply, BaseException):
            raise reply
        text = json.dumps(reply) if isinstance(reply, dict) else reply
        return LLMResponse(
            text=text,
            input_tokens=len(prompt.split()),
            output_tokens=len(text.split()),
            model=self.model,
            provider=self.provider,
        )


class FakeEmbedder:
    """Deterministic bag-of-words embeddings.

    Each word is hashed to a fixed position, so texts that share words get a
    higher cosine similarity. Vectors are L2-normalised like the real client.
    """

    def __init__(self, dim: int = 384):
        self.dim = dim
        self.model_name = "fake-embedder"
        self.max_tokens = 512
        self.embedded: list[str] = []  # every passage embedded, in order
        self.placed = False

    def place(self) -> None:
        self.placed = True

    def count_tokens(self, text: str) -> int:
        return subword_tokens(text)

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.embedded.extend(texts)
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)

    async def embed_async(self, texts: list[str]) -> list[list[float]]:
        return self.embed(texts)

    async def embed_query_async(self, text: str) -> list[float]:
        return self._vector(text)

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for word in _words(text):
            digest = hashlib.sha256(word.encode()).digest()
            vec[int.from_bytes(digest[:4], "big") % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


class FakeStore:
    """In-memory MemoryStore with the same read/write methods and semantics.

    Like the real store, a source has at most one document: storing unchanged
    content is a no-op and changed content replaces the old document and its
    chunks. dense_search ranks by cosine similarity; keyword_search ranks by
    how many query words a chunk contains (a crude stand-in for full-text).
    `now` can be replaced to test fetch-age logic.
    """

    def __init__(self):
        self.sources: dict[str, dict] = {}  # url -> {"title", "fetched_at"}
        self.chunks: list[dict] = []
        self.documents: list[dict] = []
        self.embedding_model: str | None = None
        self.now = lambda: datetime.now(UTC)
        self._ids = count(1)
        self._doc_ids = count(1)

    async def init_schema(self):
        return []

    async def close(self):
        return None

    async def check_embedding_model(self, model_name: str) -> None:
        if self.embedding_model not in (None, model_name) and self.chunks:
            raise EmbeddingModelMismatch(self.embedding_model, model_name)
        self.embedding_model = model_name

    async def upsert_document(
        self, url, title, content, chunks, embeddings, namespace="web"
    ) -> str:
        if self.sources.get(url, {}).get("namespace", namespace) != namespace:
            raise ValueError(f"{url} is already stored in another namespace")
        self.sources[url] = {"title": title, "fetched_at": self.now(), "namespace": namespace}
        digest = content_hash(content)
        old = next((d for d in self.documents if d["url"] == url), None)
        if old is not None and old["content_hash"] == digest:
            return "unchanged"
        if old is not None:
            self.documents.remove(old)
            self.chunks = [c for c in self.chunks if c["document_id"] != old["id"]]

        doc_id = next(self._doc_ids)
        self.documents.append(
            {"id": doc_id, "url": url, "title": title, "content": content, "content_hash": digest}
        )
        for chunk, emb in zip(chunks, embeddings, strict=True):
            self.chunks.append(
                {
                    "id": next(self._ids),
                    "document_id": doc_id,
                    "url": chunk.metadata.get("url") or url,
                    "title": chunk.metadata.get("title") or title,
                    "content": chunk.content,
                    "embedding": emb,
                    "namespace": namespace,
                }
            )
        return "inserted" if old is None else "replaced"

    async def touch_source(self, url: str) -> None:
        if url in self.sources:
            self.sources[url]["fetched_at"] = self.now()

    async def document_hash(self, url: str) -> str | None:
        return next((d["content_hash"] for d in self.documents if d["url"] == url), None)

    async def fresh_urls(self, urls: list[str], max_age_days: float) -> set[str]:
        cutoff = self.now() - timedelta(days=max_age_days)
        stored = {d["url"] for d in self.documents}
        return {u for u in urls if u in stored and self.sources[u]["fetched_at"] > cutoff}

    async def dense_search(
        self, query_embedding: list[float], k: int, namespace: str = "web"
    ) -> list[Retrieved]:
        scored = [
            (sum(a * b for a, b in zip(query_embedding, c["embedding"], strict=True)), c)
            for c in self.chunks
            if c["namespace"] == namespace
        ]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [_retrieved(c, score) for score, c in scored[:k]]

    async def keyword_search(self, query: str, k: int, namespace: str = "web") -> list[Retrieved]:
        terms = set(_words(query))
        chunks = [c for c in self.chunks if c["namespace"] == namespace]
        scored = [(len(terms & set(_words(c["content"]))), c) for c in chunks]
        scored = [pair for pair in scored if pair[0] > 0]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [_retrieved(c, float(score)) for score, c in scored[:k]]

    async def list_documents(self) -> list[dict]:
        ids = {d["url"]: d["id"] for d in self.documents}
        rows = [
            {
                "name": s["title"],
                "url": url,
                "added_at": s["fetched_at"],
                "chunks": sum(c["document_id"] == ids[url] for c in self.chunks),
            }
            for url, s in self.sources.items()
            if s["namespace"] == "docs"
        ]
        return sorted(rows, key=lambda r: r["added_at"], reverse=True)

    async def delete_document(self, url: str) -> bool:
        if self.sources.get(url, {}).get("namespace") != "docs":
            return False
        del self.sources[url]
        doc = next(d for d in self.documents if d["url"] == url)
        self.documents.remove(doc)
        self.chunks = [c for c in self.chunks if c["document_id"] != doc["id"]]
        return True

    async def count_chunks(self) -> int:
        return len(self.chunks)

    async def corpus_stats(self) -> dict:
        """Same counts and fingerprint formula as MemoryStore.corpus_stats."""
        md5 = lambda s: hashlib.md5(s.encode()).hexdigest()  # noqa: E731
        parts = [
            f"{c['id']}:{md5(c['content'])}" for c in sorted(self.chunks, key=lambda c: c["id"])
        ]
        return {
            "sources": len(self.sources),
            "documents": len(self.documents),
            "chunks": len(self.chunks),
            "chunk_fingerprint": md5(",".join(parts)),
        }


def subword_tokens(text: str) -> int:
    """A stand-in tokenizer count: every 1-4 letter/digit run and every
    punctuation mark is a token, so long words cost several tokens, as they do
    in WordPiece or BPE. Deliberately not proportional to the word count."""
    return len(re.findall(r"[^\W_]{1,4}|[^\w\s]|_", text))


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _retrieved(chunk: dict, score: float) -> Retrieved:
    return Retrieved(
        chunk["id"],
        chunk["content"],
        chunk["url"],
        chunk["title"],
        float(score),
        chunk["namespace"],
    )


class InMemoryJobStore:
    """src.api.jobs.JobStore without Postgres. `fail` makes every call raise,
    as an unreachable database would."""

    def __init__(self):
        self.jobs: dict[str, Job] = {}
        self.log: dict[str, list[JobEvent]] = {}
        self.fail = False

    def _check(self) -> None:
        if self.fail:
            raise ConnectionError("database unreachable")

    async def create(self, question: str, strategy: str, scope: str = "web") -> Job:
        self._check()
        job = Job(new_job_id(), question, strategy, "queued", datetime.now(UTC), scope=scope)
        self.jobs[job.id] = job
        self.log[job.id] = []
        return job

    async def get(self, job_id: str) -> Job | None:
        self._check()
        return self.jobs.get(job_id)

    async def start(self, job_id: str) -> None:
        job = self.jobs[job_id]
        job.status, job.started_at = "running", datetime.now(UTC)

    async def finish(self, job_id: str, result: dict | None, error: str | None) -> None:
        job = self.jobs[job_id]
        job.status = "failed" if error else "done"
        if result is not None:
            result = json.loads(json.dumps(result))  # as JSONB would
        job.finished_at, job.result, job.error = datetime.now(UTC), result, error

    async def add_event(self, job_id: str, type_: str, data: dict, t: float) -> int:
        events = self.log[job_id]
        # Round-trip through JSON, as Postgres would, so unserialisable data fails here.
        events.append(JobEvent(len(events) + 1, type_, json.loads(json.dumps(data)), t))
        return len(events)

    async def events(self, job_id: str, after: int = 0) -> list[JobEvent]:
        self._check()
        return [e for e in self.log.get(job_id, []) if e.seq > after]

    async def fail_unfinished(self, reason: str) -> int:
        stale = [j for j in self.jobs.values() if j.status in ("queued", "running")]
        for job in stale:
            await self.finish(job.id, None, reason)
            await self.add_event(job.id, "error", {"message": reason}, 0)
        return len(stale)

    async def counts(self) -> dict[str, int]:
        self._check()
        statuses = [j.status for j in self.jobs.values()]
        return {s: statuses.count(s) for s in ("queued", "running")}
