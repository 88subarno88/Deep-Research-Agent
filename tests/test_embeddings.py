"""EmbeddingClient's startup checks and query prefix, with a stub in place of the model."""

from __future__ import annotations

import types

import pytest

from src.config import settings
from src.memory.store import EmbeddingModelMismatch
from src.models import embeddings
from src.models.embeddings import EmbeddingClient, check_chunk_size


class StubTokenizer:
    def num_special_tokens_to_add(self) -> int:
        return 2  # [CLS] and [SEP]


class StubModel:
    """Looks like a SentenceTransformer; 'embeds' each text as [len(text)]."""

    def __init__(self, dim=384, max_seq_length=512):
        self.dim = dim
        self.max_seq_length = max_seq_length
        self.tokenizer = StubTokenizer()
        self.encoded: list[str] = []
        self.device = types.SimpleNamespace(type="cpu")
        self.halved = False

    def to(self, device):
        self.device = types.SimpleNamespace(type=device.split(":")[0])
        return self

    def half(self):
        self.halved = True
        return self

    def get_embedding_dimension(self) -> int:
        return self.dim

    def encode(self, texts, batch_size, normalize_embeddings, show_progress_bar):
        assert normalize_embeddings
        self.encoded.extend(texts)
        return [_Vec([float(len(t))]) for t in texts]


class _Vec(list):
    def tolist(self):
        return list(self)


class StubCounter:
    """Looks like a tokenizers.Tokenizer: one token per word."""

    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        return _Encoding(text.split())


class _Encoding:
    def __init__(self, ids):
        self.ids = ids


@pytest.fixture(autouse=True)
def stub_counter(monkeypatch):
    monkeypatch.setattr(embeddings, "_token_counter", lambda tokenizer: StubCounter())


@pytest.fixture
def stub_model(monkeypatch):
    model = StubModel()
    monkeypatch.setattr(embeddings, "_load_model", lambda name: model)
    return model


def test_check_chunk_size_accepts_a_chunk_that_fits():
    check_chunk_size(510, 510, "m")


def test_check_chunk_size_rejects_a_chunk_the_model_would_cut():
    with pytest.raises(ValueError, match="CHUNK_SIZE_TOKENS=511"):
        check_chunk_size(511, 510, "m")


def test_window_excludes_special_tokens(stub_model):
    assert EmbeddingClient("m").max_tokens == 510


def test_refuses_chunks_longer_than_the_window(stub_model, monkeypatch):
    monkeypatch.setattr(settings, "chunk_size_tokens", 511)
    with pytest.raises(ValueError, match="CHUNK_SIZE_TOKENS"):
        EmbeddingClient("m")


def test_the_old_model_and_chunk_size_are_refused(monkeypatch):
    # all-MiniLM-L6-v2 read 256 tokens of each 500-token chunk.
    monkeypatch.setattr(embeddings, "_load_model", lambda name: StubModel(max_seq_length=256))
    monkeypatch.setattr(settings, "chunk_size_tokens", 500)
    with pytest.raises(ValueError, match="would be ignored"):
        EmbeddingClient("all-MiniLM-L6-v2")


def test_refuses_a_dim_that_does_not_match_the_column(monkeypatch):
    monkeypatch.setattr(embeddings, "_load_model", lambda name: StubModel(dim=768))
    with pytest.raises(ValueError, match="768-dim"):
        EmbeddingClient("m")


async def test_queries_get_the_prefix_and_passages_do_not(stub_model):
    client = EmbeddingClient("m", query_prefix="Q: ")
    await client.embed_query_async("what is rrf")
    await client.embed_async(["a passage"])
    assert stub_model.encoded == ["Q: what is rrf", "a passage"]


def test_count_tokens_uses_the_private_counter(stub_model):
    assert EmbeddingClient("m").count_tokens("three short words") == 3


def test_empty_prefix_is_respected(stub_model):
    client = EmbeddingClient("m", query_prefix="")
    client.embed_query("x")
    assert stub_model.encoded == ["x"]


async def test_fake_store_refuses_a_second_model_once_it_has_chunks(fake_store):
    await fake_store.check_embedding_model("a")
    await fake_store.check_embedding_model("b")  # empty memory: switching is fine
    fake_store.chunks.append({"id": 1})
    with pytest.raises(EmbeddingModelMismatch, match="memory holds vectors from b"):
        await fake_store.check_embedding_model("a")


def test_the_model_waits_on_the_cpu_until_placed(stub_model, monkeypatch):
    # Loaded before a local LLM, it would squeeze the LLM out of the GPU.
    monkeypatch.setattr(settings, "embedding_device", "cuda")
    client = EmbeddingClient("m")
    assert stub_model.device.type == "cpu"
    client.place()
    assert stub_model.device.type == "cuda" and stub_model.halved


def test_embedding_places_the_model_if_setup_did_not(stub_model, monkeypatch):
    monkeypatch.setattr(settings, "embedding_device", "cuda")
    EmbeddingClient("m").embed(["text"])
    assert stub_model.device.type == "cuda"


def test_a_cpu_model_stays_in_full_precision(stub_model, monkeypatch):
    monkeypatch.setattr(settings, "embedding_device", "cpu")
    EmbeddingClient("m").place()
    assert stub_model.device.type == "cpu" and not stub_model.halved
