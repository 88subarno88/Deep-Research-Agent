"""Ollama's native chat API: a local model, free, with a fixed context window."""

from __future__ import annotations

import logging

from src.config import settings
from src.models.providers.base import HTTPProvider, LLMResponse, Request
from src.models.tokens import estimate_tokens

log = logging.getLogger(__name__)


class OllamaProvider(HTTPProvider):
    name = "ollama"

    @property
    def context_window(self) -> int:
        return settings.ollama_num_ctx

    async def complete(self, request: Request) -> LLMResponse:
        messages = []
        if request.system:
            messages.append({"role": "system", "content": request.system})
        messages.append({"role": "user", "content": request.prompt})
        # num_ctx goes with every call: without it Ollama uses 4,096 tokens, and
        # changing it between calls reloads the model.
        options: dict = {"temperature": request.temperature, "num_ctx": settings.ollama_num_ctx}
        if request.max_tokens:
            options["num_predict"] = request.max_tokens
        body: dict = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": options,
        }
        if request.json_mode:
            body["format"] = "json"
            messages[-1]["content"] += "\n\nRespond with valid JSON only."

        # Ollama doesn't fail on an oversized prompt: it silently drops the
        # start. Say so, since that's where the instructions usually are.
        estimate = sum(estimate_tokens(m["content"]) for m in messages) + (request.max_tokens or 0)
        if estimate > settings.ollama_num_ctx:
            log.warning(
                "prompt (~%d tokens with the reply) may exceed num_ctx=%d; "
                "Ollama will drop its start",
                estimate,
                settings.ollama_num_ctx,
            )

        data = await self.post_json(
            f"{settings.ollama_base_url}/api/chat", body, timeout=request.timeout
        )
        return LLMResponse(
            text=data.get("message", {}).get("content", ""),
            input_tokens=data.get("prompt_eval_count", 0),
            output_tokens=data.get("eval_count", 0),
            model=self.model,
            provider=self.name,
        )
