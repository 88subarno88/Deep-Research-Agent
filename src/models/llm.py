"""
Provider-agnostic LLM client.

Raw httpx against Gemini's and Ollama's REST APIs; the official SDK for
Anthropic (used as an eval judge). Gemini rotates across multiple API keys on
429 and backs off when all are limited. Ollama runs a local model. Returns a
uniform LLMResponse with token counts.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import math
import re
from dataclasses import dataclass

import anthropic
import httpx

from src.config import settings

log = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""
    provider: str = ""


_key_cycle = itertools.cycle(settings.gemini_key_list) if settings.gemini_key_list else None


async def _gemini_post(url: str, body: dict, timeout: float, max_rounds: int = 5) -> dict:
    """POST to Gemini, rotating keys on 429 and backing off when all are limited."""
    keys = settings.gemini_key_list
    if not keys:
        raise RuntimeError("No Gemini API keys configured (set GEMINI_API_KEY or GEMINI_API_KEYS).")

    async with httpx.AsyncClient(timeout=timeout) as client:
        for round_ in range(max_rounds):
            for _ in range(len(keys)):
                key = next(_key_cycle)
                r = await client.post(url, headers={"x-goog-api-key": key}, json=body)
                if r.status_code == 429:
                    continue
                r.raise_for_status()
                return r.json()
            await asyncio.sleep(2**round_)
        r = await client.post(url, headers={"x-goog-api-key": next(_key_cycle)}, json=body)
        r.raise_for_status()
        return r.json()


# Characters per token used to estimate prompt sizes without the model's
# tokenizer (Ollama has no tokenize endpoint). Measured with qwen2.5 on
# Wikipedia articles: 3.6 (math-heavy, Okapi BM25) to 5.1 chars/token. 3.2
# overestimates every one of them, so an estimated fit is a real fit.
CHARS_PER_TOKEN = 3.2

GEMINI_CONTEXT_TOKENS = 1_048_576
# Claude Haiku 5.5 and Sonnet 5.5 both read 1M tokens.
ANTHROPIC_CONTEXT_TOKENS = 1_000_000
# Room for adaptive thinking plus the reply when no max_tokens is given.
ANTHROPIC_DEFAULT_MAX_TOKENS = 16_000


def estimate_tokens(text: str) -> int:
    """A deliberately high estimate of the tokens `text` takes."""
    return math.ceil(len(text) / CHARS_PER_TOKEN)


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
    def __init__(self, provider: str | None = None, model: str | None = None):
        self.provider = provider or settings.primary_provider
        # The provider's configured model unless one is given (the eval judge
        # picks its own).
        self.model = model or {
            "ollama": settings.ollama_model,
            "anthropic": settings.anthropic_model,
        }.get(self.provider, settings.gemini_model)
        self._anthropic: anthropic.AsyncAnthropic | None = None

    @property
    def context_window(self) -> int:
        """Tokens of prompt plus reply the model can see in one call."""
        if self.provider == "ollama":
            return settings.ollama_num_ctx
        if self.provider == "anthropic":
            return ANTHROPIC_CONTEXT_TOKENS
        return GEMINI_CONTEXT_TOKENS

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

        Anthropic models take no temperature (the API rejects it), so
        `temperature` is ignored there.
        """
        if self.provider == "anthropic":
            return await self._claude(prompt, system, json_mode, timeout, max_tokens)
        if self.provider == "gemini":
            return await self._gemini(prompt, system, json_mode, temperature, timeout, max_tokens)
        if self.provider == "ollama":
            return await self._ollama(prompt, system, json_mode, temperature, timeout, max_tokens)
        raise ValueError(f"Unknown provider: {self.provider}")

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

    async def _gemini(
        self, prompt, system, json_mode, temperature, timeout, max_tokens
    ) -> LLMResponse:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        )
        body: dict = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": temperature},
        }
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        if json_mode:
            body["generationConfig"]["responseMimeType"] = "application/json"
        if max_tokens:
            body["generationConfig"]["maxOutputTokens"] = max_tokens

        data = await _gemini_post(url, body, timeout)

        try:
            text = data["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError):
            text = ""
        usage = data.get("usageMetadata", {})
        return LLMResponse(
            text=text,
            input_tokens=usage.get("promptTokenCount", 0),
            output_tokens=usage.get("candidatesTokenCount", 0),
            model=self.model,
            provider="gemini",
        )

    async def _ollama(
        self, prompt, system, json_mode, temperature, timeout, max_tokens
    ) -> LLMResponse:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        options: dict = {"temperature": temperature, "num_ctx": settings.ollama_num_ctx}
        if max_tokens:
            options["num_predict"] = max_tokens
        body = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": options,
        }
        if json_mode:
            body["format"] = "json"
            messages[-1]["content"] += "\n\nRespond with valid JSON only."

        # Ollama doesn't fail on an oversized prompt: it silently drops the
        # start. Say so, since that's where the instructions usually are.
        estimate = sum(estimate_tokens(m["content"]) for m in messages) + (max_tokens or 0)
        if estimate > settings.ollama_num_ctx:
            log.warning(
                "prompt (~%d tokens with the reply) may exceed num_ctx=%d; "
                "Ollama will drop its start",
                estimate,
                settings.ollama_num_ctx,
            )

        async with httpx.AsyncClient(timeout=timeout) as client:
            r = await client.post(f"{settings.ollama_base_url}/api/chat", json=body)
            r.raise_for_status()
            data = r.json()

        return LLMResponse(
            text=data.get("message", {}).get("content", ""),
            input_tokens=data.get("prompt_eval_count", 0),
            output_tokens=data.get("eval_count", 0),
            model=self.model,
            provider="ollama",
        )

    def _anthropic_client(self) -> anthropic.AsyncAnthropic:
        if self._anthropic is None:
            # No key in settings: the SDK falls back to ANTHROPIC_API_KEY or an
            # `ant auth login` profile.
            self._anthropic = anthropic.AsyncAnthropic(
                api_key=settings.anthropic_api_key or None, max_retries=4
            )
        return self._anthropic

    async def _claude(self, prompt, system, json_mode, timeout, max_tokens) -> LLMResponse:
        if json_mode:
            prompt += "\n\nRespond with valid JSON only."
        kwargs: dict = {}
        if system:
            kwargs["system"] = system
        # Adaptive thinking is on by default; effort is set explicitly because
        # the default differs between models (medium on Haiku 5.5).
        message = await self._anthropic_client().messages.create(
            model=self.model,
            max_tokens=max_tokens or ANTHROPIC_DEFAULT_MAX_TOKENS,
            messages=[{"role": "user", "content": prompt}],
            output_config={"effort": settings.anthropic_effort},
            timeout=timeout,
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
            provider="anthropic",
        )
