"""
Embedding client.

A local sentence-transformers model: no cost, no rate limits, and
deterministic. Embeddings are L2-normalised, so cosine similarity equals the dot
product. Encoding is CPU/GPU-bound, so the async methods run it in a thread. On
a GPU it runs in half precision and shares the GPU with the reranker (see
src/models/gpu.py).

Passages and queries are embedded differently. BGE models are trained with an
instruction in front of short retrieval queries (`embedding_query_prefix`);
passages get no prefix.

The model reads at most `max_seq_length` tokens and silently drops the rest,
so the client refuses to start if a chunk could be longer than that (see
check_chunk_size), and the chunker measures chunks with this model's own
tokenizer (count_tokens). all-MiniLM-L6-v2, the previous default, read only
256 of each 500-token chunk.
"""

from __future__ import annotations

import asyncio
import threading
from functools import lru_cache

from src.config import settings
from src.models.gpu import EMBED_BATCH, on_gpu, resolve_device, run_on


@lru_cache(maxsize=1)
def _load_model(model_name: str):
    # Imported lazily so the rest of the app imports fast and you only pay the
    # torch/transformers import cost when you actually embed something.
    from sentence_transformers import SentenceTransformer

    # On the CPU first; EmbeddingClient.place moves it to its device.
    return SentenceTransformer(model_name, device="cpu")


_place_lock = threading.Lock()


def _token_counter(hf_tokenizer):
    """An independent `tokenizers.Tokenizer` with truncation and padding off."""
    from tokenizers import Tokenizer

    counter = Tokenizer.from_str(hf_tokenizer.backend_tokenizer.to_str())
    counter.no_truncation()
    counter.no_padding()
    return counter


def check_chunk_size(chunk_size: int, max_tokens: int, model_name: str) -> None:
    """Fail if a chunk of `chunk_size` tokens would be cut off by the model."""
    if chunk_size > max_tokens:
        raise ValueError(
            f"CHUNK_SIZE_TOKENS={chunk_size} is larger than the {max_tokens} tokens "
            f"{model_name} reads; the rest of each chunk would be ignored. "
            f"Lower CHUNK_SIZE_TOKENS or use a model with a longer window."
        )


class EmbeddingClient:
    def __init__(self, model_name: str | None = None, query_prefix: str | None = None):
        self.model_name = model_name or settings.embedding_model
        self.query_prefix = (
            settings.embedding_query_prefix if query_prefix is None else query_prefix
        )
        self.device = resolve_device(settings.embedding_device)
        self._model = _load_model(self.model_name)
        self.dim = self._model.get_embedding_dimension()

        # The model's window includes special tokens ([CLS], [SEP]) that the
        # tokenizer adds around the text; chunk text only gets what's left.
        self.max_tokens = (
            self._model.max_seq_length - self._model.tokenizer.num_special_tokens_to_add()
        )

        # A private copy of the tokenizer for counting. The model's own copy has
        # truncation switched on by encode(), after which it would report at
        # most 512 tokens for any text and every chunk would look small enough.
        self._counter = _token_counter(self._model.tokenizer)

        if self.dim != settings.embedding_dim:
            raise ValueError(
                f"{self.model_name} makes {self.dim}-dim vectors but EMBEDDING_DIM is "
                f"{settings.embedding_dim}, the size of the vector column"
            )
        check_chunk_size(settings.chunk_size_tokens, self.max_tokens, self.model_name)

    def place(self) -> None:
        """Move the model to its device, in half precision on a GPU; once.

        Not done at construction: the orchestrator first lets a local LLM
        load, so it gets the GPU memory it needs (src/models/gpu.py).
        """
        if not on_gpu(self.device):
            return
        with _place_lock:  # the model is shared; move it only once
            if self._model.device.type != "cuda":
                self._model.to(self.device)
                self._model.half()

    def count_tokens(self, text: str) -> int:
        """Tokens the model sees for `text`, excluding special tokens."""
        return len(self._counter.encode(text, add_special_tokens=False).ids)

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed passages (chunks); no prefix."""
        self.place()  # a no-op once placed; callers without setup() get it here
        vecs = run_on(
            self.device,
            self._model.encode,
            texts,
            batch_size=EMBED_BATCH,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [v.tolist() for v in vecs]

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query, with the model's query instruction in front."""
        return self.embed([self.query_prefix + text])[0]

    async def embed_async(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self.embed, texts)

    async def embed_query_async(self, text: str) -> list[float]:
        return await asyncio.to_thread(self.embed_query, text)
