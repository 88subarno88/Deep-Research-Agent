"""The chunk size bound, checked with the embedding model's real tokenizer.

Needs the model's tokenizer.json in the local Hugging Face cache (it's there
once the app has run). Skipped otherwise, for example in CI, which doesn't
install the ML stack.
"""

from __future__ import annotations

import pytest

pytest.importorskip("tokenizers")
pytest.importorskip("transformers")
huggingface_hub = pytest.importorskip("huggingface_hub")

from tokenizers import Tokenizer  # noqa: E402
from transformers import PreTrainedTokenizerFast  # noqa: E402

from src.config import Settings  # noqa: E402
from src.memory.chunker import chunk_text  # noqa: E402
from src.models.embeddings import _token_counter  # noqa: E402

MODEL = "BAAI/bge-small-en-v1.5"
WINDOW = 512  # max_seq_length, including [CLS] and [SEP]

_path = huggingface_hub.try_to_load_from_cache(MODEL, "tokenizer.json")
if not isinstance(_path, str):
    pytest.skip(f"{MODEL} tokenizer not in the local cache", allow_module_level=True)


@pytest.fixture(scope="module")
def hf_tokenizer():
    return PreTrainedTokenizerFast(tokenizer_file=_path)


@pytest.fixture(scope="module")
def count(hf_tokenizer):
    counter = _token_counter(hf_tokenizer)
    return lambda text: len(counter.encode(text, add_special_tokens=False).ids)


HARD_TEXT = "\n\n".join(
    [
        "Reciprocal Rank Fusion combines ranked lists. " * 60,
        "https://arxiv.org/abs/2401.12345v2?utm_source=x&ref=y " * 80,
        "Ünïcödé façade naïveté — 東京 データベース 検索 " * 80,
        "def rrf(ranks, k=60): return sum(1 / (k + r) for r in ranks)  " * 60,
        "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo" * 200,  # one 7,000-character word
    ]
)


def test_no_chunk_exceeds_the_models_window(count, hf_tokenizer):
    chunk_size = WINDOW - 2
    chunks = chunk_text(HARD_TEXT, count_tokens=count, chunk_size=chunk_size, overlap=50)
    assert len(chunks) > 5
    for c in chunks:
        assert c.token_count == count(c.content) <= chunk_size
        # What the model actually receives, special tokens included.
        assert len(hf_tokenizer(c.content)["input_ids"]) <= WINDOW


def test_default_chunk_size_fits_the_default_model():
    # The code defaults, not `settings`, which a local .env can override.
    defaults = {name: f.default for name, f in Settings.model_fields.items()}
    assert defaults["embedding_model"] == MODEL
    assert defaults["chunk_size_tokens"] <= WINDOW - 2


def test_counting_ignores_truncation_set_on_the_models_tokenizer(hf_tokenizer):
    # Regression: SentenceTransformer.encode() turns truncation on in the
    # tokenizer it shares, after which it reports at most 512 tokens for any
    # text. The counter must be unaffected.
    hf_tokenizer.backend_tokenizer.enable_truncation(max_length=WINDOW)
    try:
        counter: Tokenizer = _token_counter(hf_tokenizer)
        long_text = "word " * 2000
        assert len(counter.encode(long_text, add_special_tokens=False).ids) == 2000
    finally:
        hf_tokenizer.backend_tokenizer.no_truncation()
