"""The UI's API client: SSE parsing, error messages, reconnecting with Last-Event-ID."""

from __future__ import annotations

import re

import httpx
import pytest

from app.api_client import ApiError, Event, ResearchApi, parse_sse

JOB = "11111111-1111-4111-8111-111111111111"


def sse(seq: int, type_: str, data: str = "{}") -> str:
    return f"id: {seq}\nevent: {type_}\ndata: {data}\n\n"


def test_parse_sse_skips_comments_and_reads_fields():
    lines = [
        ": keep-alive",
        "",
        "id: 3",
        "event: worker_done",
        'data: {"t": 1.5, "id": "q1"}',
        "",
        "data:{}",  # no space after the colon is valid too
        "",
    ]
    assert list(parse_sse(lines)) == [
        Event(3, "worker_done", {"t": 1.5, "id": "q1"}),
        Event(0, "message", {}),
    ]


def api_with(handler) -> ResearchApi:
    return ResearchApi("http://api.test", transport=httpx.MockTransport(handler))


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (
            httpx.Response(
                422,
                json={"detail": [{"msg": "Value error, the question is 600 characters"}]},
            ),
            "the question is 600 characters (HTTP 422)",
        ),
        (httpx.Response(429, headers={"retry-after": "12"}), "try again in 12 s"),
        (httpx.Response(503, json={"detail": "20 jobs already waiting"}), "20 jobs already"),
    ],
)
def test_refusals_carry_the_apis_reason(response, message):
    api = api_with(lambda request: response)
    with pytest.raises(ApiError, match=re.escape(message)):
        api.submit("q", "hybrid")


def test_an_unreachable_api_is_an_api_error():
    def down(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(ApiError, match="can't reach the API"):
        api_with(down).strategies()


class Dropping(httpx.SyncByteStream):
    """Sends some bytes, then the connection drops."""

    def __init__(self, body: str):
        self.body = body

    def __iter__(self):
        yield self.body.encode()
        raise httpx.ReadError("connection reset")


def test_a_dropped_stream_resumes_after_the_last_event():
    seen_headers = []

    def handler(request):
        seen_headers.append(request.headers.get("last-event-id"))
        if len(seen_headers) == 1:
            return httpx.Response(
                200, stream=Dropping(sse(1, "plan_ready") + sse(2, "worker_done"))
            )
        return httpx.Response(200, text=sse(3, "synthesis_started") + sse(4, "report_ready"))

    events = list(api_with(handler).events(JOB))
    assert [e.id for e in events] == [1, 2, 3, 4]  # nothing lost, nothing repeated
    assert seen_headers == [None, "2"]


def test_a_stream_that_keeps_dropping_gives_up():
    def handler(request):
        return httpx.Response(200, stream=Dropping(": keep-alive\n\n"))

    with pytest.raises(ApiError, match="lost the progress stream"):
        list(api_with(handler).events(JOB, reconnects=2))


def test_the_stream_stops_at_the_terminal_event():
    body = sse(1, "plan_ready") + sse(2, "error", '{"message": "boom"}') + sse(3, "late")
    events = list(api_with(lambda r: httpx.Response(200, text=body)).events(JOB))
    assert [e.type for e in events] == ["plan_ready", "error"]


def test_an_unknown_job_stream_is_an_api_error():
    api = api_with(lambda r: httpx.Response(404, json={"detail": f"no job {JOB}"}))
    with pytest.raises(ApiError, match="no job"):
        list(api.events(JOB))
