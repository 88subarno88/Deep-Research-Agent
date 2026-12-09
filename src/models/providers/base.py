"""
What every provider adapter shares: the request, the reply, the interface,
and one HTTP client per adapter with the same retry policy.

An adapter turns a Request into one call to its API and the reply into an
LLMResponse. Nothing else in the code knows which API it talks to.
"""

from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass

import httpx

log = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""
    provider: str = ""


@dataclass
class Request:
    prompt: str
    system: str | None = None
    # A JSON schema (src/models/schema.py) the reply must follow. Each adapter
    # passes it to its API's structured output, which constrains decoding.
    schema: dict | None = None
    temperature: float = 0.2  # ignored by providers whose API takes none (Claude)
    timeout: float = 600.0
    max_tokens: int | None = None  # caps the reply


class Provider(ABC):
    """One model behind one API."""

    name: str

    def __init__(self, model: str):
        self.model = model

    @abstractmethod
    async def complete(self, request: Request) -> LLMResponse: ...

    async def aclose(self) -> None:  # noqa: B027 - an adapter may hold nothing to close
        """Release connections; the next call opens new ones."""

    async def preload(self) -> None:  # noqa: B027 - only a local model has anything to load
        """Load the model now, if it runs locally (see OllamaProvider)."""


# Rate limits and server errors are worth retrying; anything else (a bad
# request, a wrong key) fails the same way every time. A refused connection
# isn't retried either: the server is down, and the caller decides what that
# means (an eval run stops, see evals/generate.py).
RETRY_STATUS = frozenset({429, 500, 502, 503, 504})
RETRY_DELAYS_SEC = (1.0, 2.0, 4.0, 8.0)
MAX_RETRY_AFTER_SEC = 60.0

_sleep = asyncio.sleep  # replaced in tests


def _retry_after(response: httpx.Response) -> float | None:
    """The server's Retry-After in seconds, if it sent a number."""
    try:
        return min(float(response.headers["retry-after"]), MAX_RETRY_AFTER_SEC)
    except (KeyError, ValueError):
        return None


class HTTPProvider(Provider):
    """An adapter that speaks JSON over HTTP, with one shared client.

    The client is made on first use, so an adapter can be built without a
    running event loop, and it is reused by every call: connections are kept
    open instead of being set up again for each request.
    """

    def __init__(self, model: str):
        super().__init__(model)
        self._client: httpx.AsyncClient | None = None

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=None)  # each call sets its own
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def post_json(
        self,
        url: str,
        body: dict,
        *,
        timeout: float,
        headers: Callable[[], dict] | None = None,
    ) -> dict:
        """POST `body` and return the JSON reply, retrying 429 and 5xx.

        `headers` is called before every attempt, so an adapter can switch API
        keys between retries. Waits RETRY_DELAYS_SEC between attempts, or the
        server's Retry-After (at most a minute); after the last retry the error
        is raised.
        """
        for delay in (*RETRY_DELAYS_SEC, None):
            r = await self.client.post(
                url, json=body, headers=headers() if headers else None, timeout=timeout
            )
            if r.status_code in RETRY_STATUS and delay is not None:
                wait = _retry_after(r) or delay
                log.warning("%s returned %d; retrying in %.0f s", self.name, r.status_code, wait)
                await _sleep(wait)
                continue
            r.raise_for_status()
            return r.json()
        raise AssertionError("unreachable")
