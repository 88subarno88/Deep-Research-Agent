"""
Per-model prices for cost accounting, in USD per million tokens.

Local models (anything served by Ollama) cost nothing. Before, every run was
priced at Gemini's rates, so the "$0.18 per 50 questions" reported for an
all-local run was made up.

Claude Code ("claude-code") calls are priced at the same API list rates: what
the tokens would cost through the API. On a Claude subscription they aren't
billed per token.

A cloud model missing from the table is counted as unpriced (see
CostTracker.unpriced_calls) instead of being guessed at.
"""

from __future__ import annotations

import logging

log = logging.getLogger(__name__)

FREE_PROVIDERS = frozenset({"ollama"})

# (input, output) in USD per 1M tokens, from the provider's pricing page.
# Check them when adding a model; prices change.
CLOUD_PRICES: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash": (0.30, 2.50),
    # Haiku 5.5's price for prompts up to 100K tokens ($0.50 / $2.50 above);
    # judge prompts are far below that.
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
}

_warned: set[str] = set()


def price_per_mtok(provider: str, model: str) -> tuple[float, float] | None:
    """(input, output) price per million tokens, or None if unknown."""
    if provider in FREE_PROVIDERS:
        return (0.0, 0.0)
    price = CLOUD_PRICES.get(model)
    if price is None and model not in _warned:
        _warned.add(model)
        log.warning("no price for %s model %r; its calls are reported as unpriced", provider, model)
    return price


def call_cost_usd(provider: str, model: str, input_tokens: int, output_tokens: int) -> float | None:
    price = price_per_mtok(provider, model)
    if price is None:
        return None
    return (input_tokens * price[0] + output_tokens * price[1]) / 1_000_000
