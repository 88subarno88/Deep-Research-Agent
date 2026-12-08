"""Google's Gemini API (generateContent), rotating over several API keys."""

from __future__ import annotations

import itertools

from src.config import settings
from src.models.providers.base import HTTPProvider, LLMResponse, Request

GEMINI_CONTEXT_TOKENS = 1_048_576
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

# Shared by every Gemini adapter, so successive calls spread over the keys.
_key_cycles: dict[tuple[str, ...], itertools.cycle] = {}


def _next_key() -> str:
    keys = tuple(settings.gemini_key_list)
    if not keys:
        raise RuntimeError("No Gemini API keys configured (set GEMINI_API_KEY or GEMINI_API_KEYS).")
    return next(_key_cycles.setdefault(keys, itertools.cycle(keys)))


class GeminiProvider(HTTPProvider):
    name = "gemini"
    context_window = GEMINI_CONTEXT_TOKENS

    async def complete(self, request: Request) -> LLMResponse:
        config: dict = {"temperature": request.temperature}
        if request.schema:
            config["responseMimeType"] = "application/json"
            config["responseJsonSchema"] = request.schema
        if request.max_tokens:
            config["maxOutputTokens"] = request.max_tokens
        body: dict = {
            "contents": [{"role": "user", "parts": [{"text": request.prompt}]}],
            "generationConfig": config,
        }
        if request.system:
            body["systemInstruction"] = {"parts": [{"text": request.system}]}

        # A new key for every attempt: a 429 on one key is retried on the next.
        data = await self.post_json(
            GEMINI_URL.format(model=self.model),
            body,
            timeout=request.timeout,
            headers=lambda: {"x-goog-api-key": _next_key()},
        )
        try:
            text = data["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError):
            text = ""
        usage = data.get("usageMetadata", {})
        return LLMResponse(
            text=text,
            input_tokens=usage.get("promptTokenCount", 0),
            # Gemini 2.5 thinks by default; thinking is billed as output but
            # reported apart from the reply.
            output_tokens=usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0),
            model=self.model,
            provider=self.name,
        )
