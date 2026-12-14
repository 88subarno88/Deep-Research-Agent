"""
Small clients for the research API (src/api/): ResearchApi (synchronous, for
the Streamlit UI) and AsyncResearchApi (for the MCP server, app/mcp_server.py).

    api = ResearchApi("http://localhost:8000")
    job = api.submit("What is RRF?", "hybrid")
    for event in api.events(job["id"]):     # plan_ready ... report_ready / error
        ...
    job = api.job(job["id"])                 # the report, once done

`events` follows the server-sent event stream and, if the connection drops,
reconnects with Last-Event-ID so no event is lost or repeated. AsyncResearchApi
has the same methods, awaited (`events` is an async iterator).
"""

from __future__ import annotations

import ipaddress
import json
from collections.abc import AsyncIterator, Iterable, Iterator, Mapping
from dataclasses import dataclass
from urllib.parse import quote

import httpx

TERMINAL = ("report_ready", "error")


class ApiError(RuntimeError):
    """The API refused a request or couldn't be reached; the message says why."""


@dataclass(frozen=True)
class Event:
    id: int
    type: str
    data: dict


class SseParser:
    """Server-sent events, one line at a time: `feed` returns an event when a
    blank line ends one. Comments (keep-alives) are skipped."""

    def __init__(self) -> None:
        self.fields: dict[str, str] = {}

    def feed(self, line: str) -> Event | None:
        if not line:
            fields, self.fields = self.fields, {}
            if "data" in fields:
                data = json.loads(fields["data"])
                return Event(int(fields.get("id", 0)), fields.get("event", "message"), data)
        elif not line.startswith(":"):
            key, _, value = line.partition(":")
            self.fields[key] = value.removeprefix(" ")
        return None


def parse_sse(lines: Iterable[str]) -> Iterator[Event]:
    """Server-sent events from the stream's lines."""
    parser = SseParser()
    for line in lines:
        if (event := parser.feed(line)) is not None:
            yield event


def visitor_ip(headers: Mapping[str, str], peer: str | None) -> str | None:
    """The visitor's public address behind proxies, or None (e.g. on localhost).

    X-Forwarded-For lists the addresses a request passed through, each proxy
    appending the one it saw. A visitor can put anything at the start, but not
    after what the first trusted proxy appends, so the right answer is the
    rightmost public address (private ones are the platform's own proxies)."""
    chain = [p.strip() for p in headers.get("x-forwarded-for", "").split(",")]
    for candidate in reversed([*chain, peer or ""]):
        try:
            address = ipaddress.ip_address(candidate)
        except ValueError:
            continue
        if address.is_global:
            return str(address)
    return None


def passages_from(data: Mapping) -> str:
    """Where a `worker_done` event's passages came from, in words."""
    n, docs = data.get("n_chunks", 0), data.get("n_docs", 0)
    if docs and docs == n:
        return "your documents"
    web = "memory" if data.get("used_memory_only") else "the web"
    return f"{web} and your documents" if docs else web


def _detail(response: httpx.Response) -> str:
    """The reason a request was refused, in words for the UI."""
    try:
        detail = response.json().get("detail", response.text)
    except ValueError:
        detail = response.text
    if response.status_code == 429:
        wait = response.headers.get("retry-after")
        reason = detail if isinstance(detail, str) and detail else "Too many questions"
        return reason + (f"; try again in {wait} s." if wait else ".")
    if isinstance(detail, list):  # FastAPI's validation errors
        detail = "; ".join(str(e.get("msg", e)).removeprefix("Value error, ") for e in detail)
    return f"{detail} (HTTP {response.status_code})"


def _body(response: httpx.Response) -> dict:
    """A successful response's JSON. Anything else answering at the API's
    address (another server on the port, a proxy's error page) is an ApiError."""
    if response.status_code == 204:
        return {}
    try:
        return response.json()
    except ValueError:
        kind = response.headers.get("content-type", "no content type")
        raise ApiError(
            f"{response.request.url} answered with {kind}, not the API's JSON: is another "
            "server using that port? Set API_URL to where the API runs."
        ) from None


class ResearchApi:
    def __init__(self, base_url: str, *, transport: httpx.BaseTransport | None = None):
        # The read timeout outlasts the server's 15 s keep-alives on a quiet stream.
        self.client = httpx.Client(
            base_url=base_url.rstrip("/"),
            timeout=httpx.Timeout(10.0, read=60.0),
            transport=transport,
        )

    def _request(self, method: str, path: str, **kwargs) -> dict:
        try:
            response = self.client.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise ApiError(f"can't reach the API at {self.client.base_url}: {exc}") from exc
        if response.status_code >= 400:
            raise ApiError(_detail(response))
        return _body(response)

    def strategies(self) -> dict:
        return self._request("GET", "/strategies")

    def documents(self) -> list[dict]:
        return self._request("GET", "/documents")["documents"]

    def add_document(self, name: str, data: bytes) -> dict:
        """Upload a file, or replace the one with this name. Embedding a long
        document on a CPU takes minutes, hence the timeout."""
        path = f"/documents/{quote(name, safe='')}"
        return self._request("PUT", path, content=data, timeout=600.0)

    def delete_document(self, name: str) -> None:
        self._request("DELETE", f"/documents/{quote(name, safe='')}")

    def submit(
        self, question: str, strategy: str, client_ip: str | None = None, scope: str = "web"
    ) -> dict:
        """`client_ip` is the visitor's address, for the API's per-IP limit: an API
        that trusts this client (a proxy it knows) counts it instead of ours."""
        headers = {"X-Forwarded-For": client_ip} if client_ip else {}
        return self._request(
            "POST",
            "/research",
            json={"question": question, "strategy": strategy, "scope": scope},
            headers=headers,
        )

    def job(self, job_id: str) -> dict:
        return self._request("GET", f"/research/{job_id}")

    def events(self, job_id: str, *, reconnects: int = 3) -> Iterator[Event]:
        last = 0
        for attempt in range(reconnects + 1):
            headers = {"Last-Event-ID": str(last)} if last else {}
            try:
                with self.client.stream(
                    "GET", f"/research/{job_id}/stream", headers=headers
                ) as response:
                    if response.status_code >= 400:
                        response.read()
                        raise ApiError(_detail(response))
                    for event in parse_sse(response.iter_lines()):
                        last = event.id
                        yield event
                        if event.type in TERMINAL:
                            return
            except (httpx.TransportError, httpx.RemoteProtocolError) as exc:
                if attempt == reconnects:
                    raise ApiError(f"lost the progress stream: {exc}") from exc
                continue
            return  # the stream ended without a terminal event

    def close(self) -> None:
        self.client.close()


class AsyncResearchApi:
    """ResearchApi's methods, awaited; plus `search_memory`."""

    def __init__(self, base_url: str, *, transport: httpx.AsyncBaseTransport | None = None):
        self.client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            timeout=httpx.Timeout(10.0, read=60.0),
            transport=transport,
        )

    async def _request(self, method: str, path: str, **kwargs) -> dict:
        try:
            response = await self.client.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise ApiError(f"can't reach the API at {self.client.base_url}: {exc}") from exc
        if response.status_code >= 400:
            raise ApiError(_detail(response))
        return _body(response)

    async def strategies(self) -> dict:
        return await self._request("GET", "/strategies")

    async def submit(self, question: str, strategy: str | None = None, scope: str = "web") -> dict:
        """`strategy` None means the API's default."""
        body = {"question": question, "strategy": strategy, "scope": scope}
        return await self._request("POST", "/research", json=body)

    async def documents(self) -> list[dict]:
        return (await self._request("GET", "/documents"))["documents"]

    async def job(self, job_id: str) -> dict:
        return await self._request("GET", f"/research/{job_id}")

    async def search_memory(
        self, query: str, k: int = 5, strategy: str | None = None, scope: str = "web"
    ) -> dict:
        params: dict[str, str | int] = {"q": query, "k": k, "scope": scope}
        if strategy:
            params["strategy"] = strategy
        return await self._request("GET", "/memory/search", params=params)

    async def events(self, job_id: str, *, reconnects: int = 3) -> AsyncIterator[Event]:
        last = 0
        for attempt in range(reconnects + 1):
            headers = {"Last-Event-ID": str(last)} if last else {}
            parser = SseParser()
            try:
                async with self.client.stream(
                    "GET", f"/research/{job_id}/stream", headers=headers
                ) as response:
                    if response.status_code >= 400:
                        await response.aread()
                        raise ApiError(_detail(response))
                    async for line in response.aiter_lines():
                        if (event := parser.feed(line)) is None:
                            continue
                        last = event.id
                        yield event
                        if event.type in TERMINAL:
                            return
            except (httpx.TransportError, httpx.RemoteProtocolError) as exc:
                if attempt == reconnects:
                    raise ApiError(f"lost the progress stream: {exc}") from exc
                continue
            return  # the stream ended without a terminal event

    async def aclose(self) -> None:
        await self.client.aclose()
