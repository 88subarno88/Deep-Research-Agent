"""
A small synchronous client for the research API (src/api/), for the Streamlit UI.

    api = ResearchApi("http://localhost:8000")
    job = api.submit("What is RRF?", "hybrid")
    for event in api.events(job["id"]):     # plan_ready ... report_ready / error
        ...
    job = api.job(job["id"])                 # the report, once done

`events` follows the server-sent event stream and, if the connection drops,
reconnects with Last-Event-ID so no event is lost or repeated.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import httpx

TERMINAL = ("report_ready", "error")


class ApiError(RuntimeError):
    """The API refused a request or couldn't be reached; the message says why."""


@dataclass(frozen=True)
class Event:
    id: int
    type: str
    data: dict


def parse_sse(lines: Iterable[str]) -> Iterator[Event]:
    """Server-sent events from the stream's lines. Comments (keep-alives) are skipped."""
    fields: dict[str, str] = {}
    for line in lines:
        if not line:
            if "data" in fields:
                data = json.loads(fields["data"])
                yield Event(int(fields.get("id", 0)), fields.get("event", "message"), data)
            fields = {}
        elif not line.startswith(":"):
            key, _, value = line.partition(":")
            fields[key] = value.removeprefix(" ")


def _detail(response: httpx.Response) -> str:
    """The reason a request was refused, in words for the UI."""
    if response.status_code == 429:
        wait = response.headers.get("retry-after")
        later = f"; try again in {wait} s." if wait else "."
        return "Too many questions from this address" + later
    try:
        detail = response.json().get("detail", response.text)
    except ValueError:
        detail = response.text
    if isinstance(detail, list):  # FastAPI's validation errors
        detail = "; ".join(str(e.get("msg", e)).removeprefix("Value error, ") for e in detail)
    return f"{detail} (HTTP {response.status_code})"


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
        return response.json()

    def strategies(self) -> dict:
        return self._request("GET", "/strategies")

    def submit(self, question: str, strategy: str) -> dict:
        return self._request("POST", "/research", json={"question": question, "strategy": strategy})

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
