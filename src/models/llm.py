"""
The LLM client the agents and the judge use, whatever the provider.

LLMClient names a model ("ollama/qwen2.5:7b") and sends each call to that
provider's adapter (src/models/providers/), which owns the API details, the
HTTP client and retries. Every call returns an LLMResponse with token counts.
"""

from __future__ import annotations

import json
import re

from src.config import settings
from src.models.providers import (
    ClaudeCodeError,
    LLMResponse,
    Provider,
    Request,
    default_model,
    make_provider,
    parse_spec,
)
from src.models.providers.anthropic import (
    ANTHROPIC_CONTEXT_TOKENS,
    ANTHROPIC_DEFAULT_MAX_TOKENS,
)
from src.models.tokens import CHARS_PER_TOKEN, estimate_tokens

__all__ = [
    "ANTHROPIC_CONTEXT_TOKENS",
    "ANTHROPIC_DEFAULT_MAX_TOKENS",
    "CHARS_PER_TOKEN",
    "ClaudeCodeError",
    "JSONParseError",
    "LLMClient",
    "LLMResponse",
    "estimate_tokens",
    "parse_json",
]


class JSONParseError(ValueError):
    """An LLM reply in JSON mode that isn't valid JSON."""

    def __init__(self, text: str):
        super().__init__(f"reply is not valid JSON: {text[:200]!r}")
        self.text = text
        self.response: LLMResponse | None = None


_FENCE = re.compile(r"^```[a-zA-Z]*\s*\n?(.*?)\n?```\s*$", re.DOTALL)


def parse_json(text: str) -> dict:
    """Parse a JSON object from an LLM reply.

    Accepts a bare object, one wrapped in a ```json code fence, or one
    surrounded by prose (the outermost {...} is tried). Raises JSONParseError
    otherwise, and also if the JSON isn't an object.
    """
    text = text.strip()
    fenced = _FENCE.match(text)
    if fenced:
        text = fenced.group(1).strip()
    candidates = [text]
    i, j = text.find("{"), text.rfind("}")
    if i != -1 and j > i:
        candidates.append(text[i : j + 1])
    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            return data
    raise JSONParseError(text)


class LLMClient:
    """One model. The adapter is made on first use and keeps its connections."""

    def __init__(self, provider: str | None = None, model: str | None = None):
        self.provider = provider or settings.primary_provider
        self.model = model or default_model(self.provider)
        self._backend: Provider | None = None

    @classmethod
    def from_spec(cls, spec: str) -> LLMClient:
        """LLMClient.from_spec("claude-code/claude-haiku-5-5")"""
        return cls(*parse_spec(spec))

    @property
    def spec(self) -> str:
        return f"{self.provider}/{self.model}"

    @property
    def backend(self) -> Provider:
        if self._backend is None:
            self._backend = make_provider(self.provider, self.model)
        return self._backend

    @property
    def context_window(self) -> int:
        """Tokens of prompt plus reply the model can see in one call."""
        return self.backend.context_window

    async def aclose(self) -> None:
        if self._backend is not None:
            await self._backend.aclose()
            self._backend = None

    async def generate(
        self,
        prompt: str,
        system: str | None = None,
        json_mode: bool = False,
        temperature: float = 0.2,
        timeout: float = 600.0,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """One completion. `max_tokens` caps the reply's length.

        Claude models take no temperature (the API rejects it), so
        `temperature` is ignored for "anthropic" and "claude-code".
        """
        return await self.backend.complete(
            Request(prompt, system, json_mode, temperature, timeout, max_tokens)
        )

    async def generate_json(
        self, prompt: str, system: str | None = None, *, cost=None, **kw
    ) -> dict:
        """Call generate in JSON mode and parse the reply leniently.

        Pass the run's CostTracker as `cost`: the call's tokens are recorded
        even when the reply can't be parsed, and parse failures are counted in
        cost.json_failures. Raises JSONParseError (carrying the response) if
        no JSON object can be recovered.
        """
        resp = await self.generate(prompt, system=system, json_mode=True, **kw)
        if cost is not None:
            cost.record_llm(resp)
        try:
            return parse_json(resp.text)
        except JSONParseError as exc:
            exc.response = resp
            if cost is not None:
                cost.json_failures += 1
            raise
