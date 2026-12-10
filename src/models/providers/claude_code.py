"""Claude through a headless `claude -p` call, on the user's Claude Code sign-in."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile

from src.config import settings
from src.models.providers.anthropic import ANTHROPIC_CONTEXT_TOKENS
from src.models.providers.base import LLMResponse, Provider, Request

log = logging.getLogger(__name__)


class ClaudeCodeError(RuntimeError):
    """A headless `claude -p` call that failed."""


class ClaudeCodeLimitReached(ClaudeCodeError):
    """The account's usage limit (429). Retrying won't help until it resets."""


# Set inside a Claude Code session; a nested `claude -p` refuses to start with them.
_CLAUDE_CODE_SESSION_VARS = frozenset({"CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT"})

_empty_cwd: str | None = None


def _empty_dir() -> str:
    global _empty_cwd
    if _empty_cwd is None:
        _empty_cwd = tempfile.mkdtemp(prefix="dra-judge-")
    return _empty_cwd


class ClaudeCodeProvider(Provider):
    """Each call is its own process; there is no client to share or retry.

    Nothing but the prompt reaches the model: no tools, MCP servers, settings
    or hooks, no saved session, and an empty working directory so no project
    instructions or memory are picked up. Claude takes no temperature.
    """

    name = "claude-code"
    context_window = ANTHROPIC_CONTEXT_TOKENS

    async def complete(self, request: Request) -> LLMResponse:
        args = [
            "claude", "-p",
            "--model", self.model,
            "--output-format", "json",
            "--effort", settings.anthropic_effort,
            "--tools", "",
            "--strict-mcp-config",
            "--setting-sources", "",
            "--no-session-persistence",
        ]  # fmt: skip
        if request.system:
            args += ["--system-prompt", request.system]
        if request.schema:
            args += ["--json-schema", json.dumps(request.schema)]
        # Lets the judge run from inside a Claude Code session too.
        env = {k: v for k, v in os.environ.items() if k not in _CLAUDE_CODE_SESSION_VARS}
        proc = await asyncio.create_subprocess_exec(
            *args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=_empty_dir(),
            env=env,
        )
        try:
            out, err = await asyncio.wait_for(
                proc.communicate(request.prompt.encode()), request.timeout
            )
        except BaseException:
            # Timed out, or the caller gave up: don't leave claude running.
            if proc.returncode is None:
                proc.kill()
            raise
        try:
            data = json.loads(out)
        except json.JSONDecodeError:
            raise ClaudeCodeError(
                f"claude exited {proc.returncode}: {(err or out).decode()[:300]}"
            ) from None
        if data.get("api_error_status") == 429:
            raise ClaudeCodeLimitReached(
                f"claude hit a usage limit (429): {str(data.get('result'))[:300]}"
            )
        if data.get("is_error") or proc.returncode:
            raise ClaudeCodeError(
                f"claude failed ({data.get('subtype')}, {data.get('api_error_status')}): "
                f"{str(data.get('result'))[:300]}"
            )
        if data.get("stop_reason") == "refusal":
            log.warning("%s declined the request", self.model)

        # The requested model's own call, from `usage`. `modelUsage` adds Claude
        # Code's helper calls: in -p mode it also sends the whole prompt to
        # Haiku, which roughly doubled a call's input tokens and was then priced
        # as the requested model. Through the API that call wouldn't happen.
        usage = data.get("modelUsage") or {}
        main = data.get("usage")
        if main:
            input_tokens = (
                main.get("input_tokens", 0)
                + main.get("cache_read_input_tokens", 0)
                + main.get("cache_creation_input_tokens", 0)
            )
            output_tokens = main.get("output_tokens", 0)
        else:  # an older claude without `usage`: every model's tokens
            input_tokens = sum(
                u.get("inputTokens", 0)
                + u.get("cacheReadInputTokens", 0)
                + u.get("cacheCreationInputTokens", 0)
                for u in usage.values()
            )
            output_tokens = sum(u.get("outputTokens", 0) for u in usage.values())
        # The model that actually ran, so its tokens are priced at API list
        # rates. (On a subscription they aren't billed per token.)
        ran = max(usage, key=lambda m: usage[m].get("outputTokens", 0)) if usage else self.model
        # With --json-schema the validated object comes back as structured_output.
        structured = data.get("structured_output")
        text = json.dumps(structured) if structured is not None else data.get("result") or ""
        return LLMResponse(
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model=usage.get(ran, {}).get("canonicalModel", ran),
            provider=self.name,
        )
