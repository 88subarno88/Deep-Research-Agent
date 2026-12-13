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


def test_another_server_on_the_port_is_an_api_error():
    page = httpx.Response(200, html="<html>Welcome to nginx</html>")
    with pytest.raises(ApiError, match=r"text/html.*not the API's JSON.*API_URL"):
        api_with(lambda request: page).strategies()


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


@pytest.mark.parametrize(
    ("forwarded", "peer", "expected"),
    # Public resolvers' addresses: the documentation ranges (203.0.113.0/24, ...)
    # aren't global addresses, so they'd be skipped like private ones.
    [
        ("", None, None),  # localhost
        ("", "8.8.8.8", "8.8.8.8"),
        ("8.8.8.8", "10.0.0.2", "8.8.8.8"),  # behind a private proxy
        ("9.9.9.9, 8.8.8.8", "10.0.0.2", "8.8.8.8"),  # spoofed first entry
        ("8.8.8.8, 10.1.2.3, 172.16.0.5", "10.0.0.2", "8.8.8.8"),  # several hops
        ("not-an-ip, 2001:db8::1, 2606:4700::1111", "10.0.0.2", "2606:4700::1111"),
        ("10.0.0.7", "127.0.0.1", None),
    ],
)
def test_visitor_ip_is_the_rightmost_public_address(forwarded, peer, expected):
    from app.api_client import visitor_ip

    headers = {"x-forwarded-for": forwarded} if forwarded else {}
    assert visitor_ip(headers, peer) == expected


def test_submit_forwards_the_visitors_address():
    seen = {}

    def handler(request):
        seen["xff"] = request.headers.get("x-forwarded-for")
        return httpx.Response(202, json={"id": JOB})

    api_with(handler).submit("q", "hybrid", client_ip="203.0.113.9")
    assert seen["xff"] == "203.0.113.9"
    api_with(handler).submit("q", "hybrid")
    assert seen["xff"] is None


def test_a_429_shows_the_apis_own_reason():
    response = httpx.Response(
        429, headers={"retry-after": "3600"}, json={"detail": "The demo has answered enough"}
    )
    with pytest.raises(ApiError, match=r"The demo has answered enough; try again in 3600 s\."):
        api_with(lambda request: response).submit("q", "hybrid")
