"""
Claude through the Anthropic API, with the official SDK.

The SDK keeps one HTTP client per adapter and retries 429 and 5xx itself
(max_retries), with backoff, so this adapter doesn't use HTTPProvider.
"""

from __future__ import annotations

import logging

import anthropic

from src.config import settings
from src.models.providers.base import LLMResponse, Provider, Request

log = logging.getLogger(__name__)

# Claude Haiku 5.5 and Sonnet 5.5 both read 1M tokens.
ANTHROPIC_CONTEXT_TOKENS = 1_000_000
# Room for adaptive thinking plus the reply when no max_tokens is given.
ANTHROPIC_DEFAULT_MAX_TOKENS = 16_000


class AnthropicProvider(Provider):
    name = "anthropic"
    context_window = ANTHROPIC_CONTEXT_TOKENS

    def __init__(self, model: str):
        super().__init__(model)
        self._sdk: anthropic.AsyncAnthropic | None = None

    @property
    def sdk(self) -> anthropic.AsyncAnthropic:
        if self._sdk is None:
            # No key in settings: the SDK falls back to ANTHROPIC_API_KEY or an
            # `ant auth login` profile.
            self._sdk = anthropic.AsyncAnthropic(
                api_key=settings.anthropic_api_key or None, max_retries=4
            )
        return self._sdk

    async def aclose(self) -> None:
        if self._sdk is not None:
            await self._sdk.close()
            self._sdk = None

    async def complete(self, request: Request) -> LLMResponse:
        """Claude models take no temperature (the API rejects it), so none is sent."""
        kwargs: dict = {}
        if request.system:
            kwargs["system"] = request.system
        # Adaptive thinking is on by default; effort is set explicitly because
        # the default differs between models (medium on Haiku 5.5).
        output_config: dict = {"effort": settings.anthropic_effort}
        if request.schema:
            output_config["format"] = {"type": "json_schema", "schema": request.schema}
        message = await self.sdk.messages.create(
            model=self.model,
            max_tokens=request.max_tokens or ANTHROPIC_DEFAULT_MAX_TOKENS,
            messages=[{"role": "user", "content": request.prompt}],
            output_config=output_config,
            timeout=request.timeout,
            **kwargs,
        )
        if message.stop_reason == "refusal":
            details = message.stop_details
            log.warning(
                "%s declined the request (%s)",
                self.model,
                getattr(details, "category", None) if details else None,
            )
        elif message.stop_reason == "max_tokens":
            log.warning("%s hit max_tokens; the reply is cut off", self.model)
        text = "".join(block.text for block in message.content if block.type == "text")
        usage = message.usage
        return LLMResponse(
            text=text,
            # Cache reads and writes are input tokens too (none are used here).
            input_tokens=usage.input_tokens
            + (usage.cache_read_input_tokens or 0)
            + (usage.cache_creation_input_tokens or 0),
            # Includes thinking tokens, which are billed as output.
            output_tokens=usage.output_tokens,
            model=self.model,
            provider=self.name,
        )
