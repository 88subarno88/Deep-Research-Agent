"""Loading the eval dataset, with stable question ids and a content hash."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.parse import urlparse

DATASET_PATH = Path(__file__).parent / "dataset.jsonl"


def load_dataset(path: Path = DATASET_PATH) -> list[dict]:
    """Rows of the JSONL dataset. Blank lines and `//` comments are skipped.

    Rows without an `id` get `q001`, `q002`, ... by position. The real
    dataset gives every row a permanent id (validate_dataset checks it), so
    retired rows leave gaps and results still join across versions.
    """
    rows: list[dict] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("//"):
            continue
        row = json.loads(line)
        row.setdefault("id", f"q{len(rows) + 1:03d}")
        rows.append(row)
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate question ids in {path}")
    return rows


def dataset_sha256(path: Path = DATASET_PATH) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


QUESTION_TYPES = ("definition", "comparison", "multi_hop", "unanswerable")


def _is_url(value) -> bool:
    if not isinstance(value, str):
        return False
    parsed = urlparse(value)
    return parsed.scheme in ("http", "https") and "." in parsed.netloc and " " not in value


def validate_dataset(rows: list[dict]) -> list[str]:
    """Problems that would quietly corrupt scores; an empty list means none."""
    problems = []
    seen: set[str] = set()
    for i, row in enumerate(rows, start=1):
        rid = row.get("id")
        where = f"row {i} ({rid})"
        if not isinstance(rid, str) or not rid:
            problems.append(f"{where}: no id")
        elif rid in seen:
            problems.append(f"{where}: duplicate id")
        seen.add(rid)
        if row.get("type") not in QUESTION_TYPES:
            problems.append(f"{where}: type {row.get('type')!r} is not one of {QUESTION_TYPES}")
        for field in ("question", "ground_truth"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                problems.append(f"{where}: empty {field}")
        if not isinstance(row.get("must_cite_sources", []), list):
            problems.append(f"{where}: must_cite_sources must be a list")
        for field in ("must_cite_sources", "references"):
            problems += [
                f"{where}: {field} has a bad URL {url!r}"
                for url in row.get(field) or []
                if not _is_url(url)
            ]
        if row.get("type") == "unanswerable" and row.get("must_cite_sources"):
            problems.append(f"{where}: an unanswerable question can't require sources")
    return problems
