"""
Latency through the API, as a client sees it.

    python -m evals.api_latency --url http://localhost:8000 --n 10 --out <file.json>

Submits the first N dataset questions one at a time (or --concurrency at once)
and follows each job's event stream, timing from the POST: the first progress
event (time to first event: when the user first sees something happen) and the
terminal one (end-to-end latency). Also records the server's own split into
seconds queued and running. Prints p50/p95 and, with --out, saves the
per-question timings (no answers or passages).

The questions run live, so the numbers depend on the search services and on
what the API's memory already holds; start it on an empty database to measure
a cold memory.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from app.api_client import ApiError, ResearchApi
from evals.compare import _percentile
from evals.dataset import load_dataset


def measure(api: ResearchApi, row: dict, strategy: str) -> dict:
    """One question through the API, timed from the client's side."""
    start = time.perf_counter()
    out = {"id": row["id"], "type": row.get("type"), "strategy": strategy}
    try:
        job = api.submit(row["question"], strategy)
        first = last = None
        events = []
        for event in api.events(job["id"]):
            now = time.perf_counter() - start
            first = first if first is not None else now
            last = now
            events.append({"type": event.type, "client_s": round(now, 3), "t": event.data["t"]})
        job = api.job(job["id"])
    except ApiError as exc:
        return out | {"status": "error", "error": str(exc)}
    return out | {
        "job_id": job["id"],
        "status": job["status"],
        "error": job["error"],
        "first_event_s": round(first, 3) if first is not None else None,
        "latency_s": round(last, 3) if last is not None else None,
        "queued_s": job["queued_s"],
        "run_s": job["run_s"],
        "events": events,
    }


def summary(rows: list[dict]) -> dict:
    """p50 and p95 of each timing over the questions that finished."""
    done = [r for r in rows if r["status"] == "done"]
    out: dict = {"questions": len(rows), "done": len(done)}
    for key in ("first_event_s", "latency_s", "queued_s", "run_s"):
        values = sorted(r[key] for r in done if r.get(key) is not None)
        if values:
            out[key] = {
                "p50": round(_percentile(values, 0.5), 1),
                "p95": round(_percentile(values, 0.95), 1),
            }
    return out


def table(s: dict) -> str:
    names = {
        "first_event_s": "time to first event",
        "latency_s": "end-to-end latency",
        "queued_s": "server: queued",
        "run_s": "server: running",
    }
    lines = ["| Seconds | p50 | p95 |", "|---|---|---|"]
    for key, name in names.items():
        if key in s:
            lines.append(f"| {name} | {s[key]['p50']} | {s[key]['p95']} |")
    lines.append(f"\n{s['done']} of {s['questions']} questions finished.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--n", type=int, default=10, help="the first N dataset questions")
    ap.add_argument("--strategy", default="hybrid")
    ap.add_argument("--concurrency", type=int, default=1, help="questions in flight at once")
    ap.add_argument("--out", type=Path, help="save per-question timings as JSON")
    args = ap.parse_args(argv)

    rows = [r for r in load_dataset()][: args.n]
    api = ResearchApi(args.url)
    started = datetime.now(UTC).isoformat()
    with ThreadPoolExecutor(args.concurrency) as pool:
        results = list(pool.map(lambda row: measure(api, row, args.strategy), rows))
    for r in results:
        status = r["status"] if r["status"] == "done" else f"{r['status']}: {r.get('error')}"
        print(
            f"{r['id']}  first {r.get('first_event_s')} s  total {r.get('latency_s')} s  {status}"
        )
    s = summary(results)
    print()
    print(table(s))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "started": started,
            "url": args.url,
            "strategy": args.strategy,
            "concurrency": args.concurrency,
        }
        args.out.write_text(json.dumps(meta | {"summary": s, "rows": results}, indent=1) + "\n")
        print(f"\nsaved {args.out}")
    if s["done"] < s["questions"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
