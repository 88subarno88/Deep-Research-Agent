"""A token estimate for checking that a prompt fits a context window."""

from __future__ import annotations

import math

# Characters per token used to estimate prompt sizes without the model's
# tokenizer (Ollama has no tokenize endpoint). Measured with qwen2.5 on
# Wikipedia articles: 3.6 (math-heavy, Okapi BM25) to 5.1 chars/token. 3.2
# overestimates every one of them, so an estimated fit is a real fit.
CHARS_PER_TOKEN = 3.2


def estimate_tokens(text: str) -> int:
    """A deliberately high estimate of the tokens `text` takes."""
    return math.ceil(len(text) / CHARS_PER_TOKEN)
