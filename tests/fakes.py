"""
Offline stand-ins for the LLM, the embedder and the memory store.

Unit tests use these instead of Ollama/Gemini, sentence-transformers and
Postgres, so they run in milliseconds with no network, GPU or database.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable
from itertools import count

from src.memory.store import EmbeddingModelMismatch, Retrieved
from src.models.llm import LLMResponse


class FakeLLM:
    """Returns scripted replies, in order, and records every call.

    A reply can be a string, a dict (serialised to JSON), or a callable that
    receives the prompt and returns either. When the script runs out the last
    reply is repeated, so a single reply serves any number of calls.
    """

    def __init__(self, *replies: str | dict | Callable[[str], str | dict], provider: str = "fake"):
        if not replies:
            raise ValueError("FakeLLM needs at least one scripted reply")
        self.replies = list(replies)
        self.provider = provider
        self.calls: list[dict] = []

    async def generate(
        self,
        prompt: str,
        system: str | None = None,
        json_mode: bool = False,
        temperature: float = 0.2,
        timeout: float = 600.0,
    ) -> LLMResponse:
        index = min(len(self.calls), len(self.replies) - 1)
        self.calls.append(
            {"prompt": prompt, "system": system, "json_mode": json_mode, "temperature": temperature}
        )
        reply = self.replies[index]
        if callable(reply):
            reply = reply(prompt)
        text = json.dumps(reply) if isinstance(reply, dict) else reply
        return LLMResponse(
            text=text,
            input_tokens=len(prompt.split()),
            output_tokens=len(text.split()),
            model="fake-model",
            provider=self.provider,
        )

    async def generate_json(self, prompt: str, system: str | None = None, **kw) -> dict:
        resp = await self.generate(prompt, system=system, json_mode=True, **kw)
        return json.loads(resp.text)


class FakeEmbedder:
    """Deterministic bag-of-words embeddings.

    Each word is hashed to a fixed position, so texts that share words get a
    higher cosine similarity. Vectors are L2-normalised like the real client.
    """

    def __init__(self, dim: int = 384):
        self.dim = dim
        self.model_name = "fake-embedder"
        self.max_tokens = 512

    def count_tokens(self, text: str) -> int:
        return subword_tokens(text)

    def embed(self, texts: list[str]) -> list[list[float]]:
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
    """In-memory MemoryStore with the same read/write methods.

    dense_search ranks by cosine similarity; keyword_search ranks by how many
    query words a chunk contains (a crude stand-in for Postgres full-text).
    """

    def __init__(self):
        self.chunks: list[dict] = []
        self.documents: list[dict] = []
        self.embedding_model: str | None = None
        self._ids = count(1)

    async def init_schema(self):
        return None

    async def close(self):
        return None

    async def check_embedding_model(self, model_name: str) -> None:
        if self.embedding_model not in (None, model_name) and self.chunks:
            raise EmbeddingModelMismatch(self.embedding_model, model_name)
        self.embedding_model = model_name

    async def upsert_document(self, url, title, content, chunks, embeddings) -> int:
        doc_id = len(self.documents) + 1
        self.documents.append({"id": doc_id, "url": url, "title": title, "content": content})
        for chunk, emb in zip(chunks, embeddings, strict=True):
            self.chunks.append(
                {
                    "id": next(self._ids),
                    "document_id": doc_id,
                    "url": url,
                    "title": title,
                    "content": chunk.content,
                    "embedding": emb,
                }
            )
        return doc_id

    async def dense_search(self, query_embedding: list[float], k: int) -> list[Retrieved]:
        scored = [
            (sum(a * b for a, b in zip(query_embedding, c["embedding"], strict=True)), c)
            for c in self.chunks
        ]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [_retrieved(c, score) for score, c in scored[:k]]

    async def keyword_search(self, query: str, k: int) -> list[Retrieved]:
        terms = set(_words(query))
        scored = [(len(terms & set(_words(c["content"]))), c) for c in self.chunks]
        scored = [pair for pair in scored if pair[0] > 0]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [_retrieved(c, float(score)) for score, c in scored[:k]]

    async def count_chunks(self) -> int:
        return len(self.chunks)


def subword_tokens(text: str) -> int:
    """A stand-in tokenizer count: every 1-4 letter/digit run and every
    punctuation mark is a token, so long words cost several tokens, as they do
    in WordPiece or BPE. Deliberately not proportional to the word count."""
    return len(re.findall(r"[^\W_]{1,4}|[^\w\s]|_", text))


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _retrieved(chunk: dict, score: float) -> Retrieved:
    return Retrieved(chunk["id"], chunk["content"], chunk["url"], chunk["title"], float(score))
