"""
Provider adapters: one module per API, all behind base.Provider.

    ollama       Ollama's native API (local)
    gemini       Google's Gemini API
    anthropic    Claude through the Anthropic API (official SDK)
    claude-code  Claude through a headless `claude -p`, on a Claude Code sign-in
    openai       any OpenAI-compatible API: OpenAI, vLLM, llama.cpp, Ollama's /v1

Models are named "<provider>/<model>", e.g. "ollama/qwen2.5:7b".
"""

from __future__ import annotations

from src.config import settings
from src.models.providers.anthropic import AnthropicProvider
from src.models.providers.base import LLMResponse, Provider, Request
from src.models.providers.claude_code import (
    ClaudeCodeError,
    ClaudeCodeLimitReached,
    ClaudeCodeProvider,
)
from src.models.providers.gemini import GeminiProvider
from src.models.providers.ollama import OllamaProvider
from src.models.providers.openai_compat import OpenAICompatProvider

PROVIDERS: dict[str, type[Provider]] = {
    p.name: p
    for p in (
        OllamaProvider,
        GeminiProvider,
        AnthropicProvider,
        ClaudeCodeProvider,
        OpenAICompatProvider,
    )
}


def default_model(provider: str) -> str:
    """The model a provider uses when none is named."""
    model = {
        "ollama": settings.ollama_model,
        "gemini": settings.gemini_model,
        "anthropic": settings.anthropic_model,
        "claude-code": settings.anthropic_model,
        "openai": settings.openai_model,
    }[provider]
    if not model:
        raise ValueError(f"no default model for {provider}; name one: {provider}/<model>")
    return model


def parse_spec(spec: str, what: str = "a model") -> tuple[str, str]:
    """'ollama/qwen2.5:7b' -> ('ollama', 'qwen2.5:7b'). The model may contain '/'."""
    provider, sep, model = spec.partition("/")
    if not sep or provider not in PROVIDERS or not model:
        raise ValueError(
            f"{what} must look like '<provider>/<model>' with provider one of "
            f"{', '.join(PROVIDERS)}: {spec!r}"
        )
    return provider, model


def make_provider(provider: str, model: str) -> Provider:
    if provider not in PROVIDERS:
        raise ValueError(f"unknown provider {provider!r}; expected one of {', '.join(PROVIDERS)}")
    return PROVIDERS[provider](model)


__all__ = [
    "PROVIDERS",
    "ClaudeCodeError",
    "ClaudeCodeLimitReached",
    "LLMResponse",
    "Provider",
    "Request",
    "default_model",
    "make_provider",
    "parse_spec",
]
