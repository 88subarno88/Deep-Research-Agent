"""
Any OpenAI-compatible chat completions API.

OpenAI itself, and also vLLM, the llama.cpp server, Ollama's /v1 endpoint and
most hosted open-model APIs: set OPENAI_BASE_URL (and OPENAI_API_KEY if the
server needs one) and use the provider "openai".
"""

from __future__ import annotations

from src.config import settings
from src.models.providers.base import HTTPProvider, LLMResponse, Request


class OpenAICompatProvider(HTTPProvider):
    name = "openai"

    @property
    def context_window(self) -> int:
        return settings.openai_context_tokens

    def _headers(self) -> dict:
        return (
            {"Authorization": f"Bearer {settings.openai_api_key}"}
            if settings.openai_api_key
            else {}
        )

    async def complete(self, request: Request) -> LLMResponse:
        messages = []
        if request.system:
            messages.append({"role": "system", "content": request.system})
        messages.append({"role": "user", "content": request.prompt})
        body: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": request.temperature,
        }
        if request.max_tokens:
            body["max_tokens"] = request.max_tokens
        if request.schema:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "reply", "schema": request.schema, "strict": True},
            }

        data = await self.post_json(
            f"{settings.openai_base_url.rstrip('/')}/chat/completions",
            body,
            timeout=request.timeout,
            headers=self._headers,
        )
        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError):
            text = ""
        usage = data.get("usage") or {}
        return LLMResponse(
            text=text,
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
            model=self.model,
            provider=self.name,
        )
