"""
The LLM client the agents and the judge use, whatever the provider.

LLMClient names a model ("ollama/qwen2.5:7b") and sends each call to that
provider's adapter (src/models/providers/), which owns the API details, the
HTTP client and retries. Every call returns an LLMResponse with token counts.

A call that needs data asks for a Pydantic model (generate_structured): its
schema goes to the provider's structured output, so the model can only write
JSON of that shape, and the reply is validated into the model.
"""

from __future__ import annotations

from typing import TypeVar

from pydantic import BaseModel, ValidationError

from src.config import settings
from src.models.providers import (
    ClaudeCodeError,
    ClaudeCodeLimitReached,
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
from src.models.schema import strict_schema
from src.models.tokens import CHARS_PER_TOKEN, estimate_tokens

__all__ = [
    "ANTHROPIC_CONTEXT_TOKENS",
    "ANTHROPIC_DEFAULT_MAX_TOKENS",
    "CHARS_PER_TOKEN",
    "ClaudeCodeError",
    "ClaudeCodeLimitReached",
    "LLMClient",
    "LLMResponse",
    "StructuredOutputError",
    "estimate_tokens",
]

T = TypeVar("T", bound=BaseModel)


class StructuredOutputError(ValueError):
    """A reply that doesn't validate into the requested model.

    `invalid_json` tells "not JSON at all" (a refusal, a reply cut off by
    max_tokens) from "JSON of the wrong shape".
    """

    def __init__(self, response: LLMResponse, output: type[BaseModel], error: ValidationError):
        self.response = response
        self.text = response.text
        self.invalid_json = any(e["type"] == "json_invalid" for e in error.errors())
        what = "not valid JSON" if self.invalid_json else f"not a valid {output.__name__}"
        super().__init__(f"reply is {what}: {response.text[:200]!r}")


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

    async def preload(self) -> None:
        """Load the model now if it runs locally; nothing for an API."""
        await self.backend.preload()

    async def aclose(self) -> None:
        if self._backend is not None:
            await self._backend.aclose()
            self._backend = None

    async def generate(
        self,
        prompt: str,
        system: str | None = None,
        schema: dict | None = None,
        temperature: float = 0.2,
        timeout: float = 600.0,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """One completion. `max_tokens` caps the reply's length; `schema`
        constrains it (use generate_structured rather than passing one).

        Claude models take no temperature (the API rejects it), so
        `temperature` is ignored for "anthropic" and "claude-code".
        """
        return await self.backend.complete(
            Request(
                prompt,
                system=system,
                schema=schema,
                temperature=temperature,
                timeout=timeout,
                max_tokens=max_tokens,
            )
        )

    async def generate_structured(
        self,
        prompt: str,
        output: type[T],
        system: str | None = None,
        *,
        cost=None,
        **kw,
    ) -> T:
        """One reply as an instance of `output`, a Pydantic model.

        Pass the run's CostTracker as `cost`: the call's tokens are recorded
        even when the reply doesn't validate, and such replies are counted in
        cost.json_failures. Raises StructuredOutputError (carrying the
        response) for them.
        """
        resp = await self.generate(prompt, system=system, schema=strict_schema(output), **kw)
        if cost is not None:
            cost.record_llm(resp)
        try:
            return output.model_validate_json(resp.text)
        except ValidationError as exc:
            if cost is not None:
                cost.json_failures += 1
            raise StructuredOutputError(resp, output, exc) from exc
