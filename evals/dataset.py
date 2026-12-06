"""Loading the eval dataset, with stable question ids and a content hash."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

DATASET_PATH = Path(__file__).parent / "dataset.jsonl"


def load_dataset(path: Path = DATASET_PATH) -> list[dict]:
    """Rows of the JSONL dataset. Blank lines and `//` comments are skipped.

    Rows without an `id` get `q001`, `q002`, ... by position, so results can be
    joined across runs. (S6 gives every row a permanent id.)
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
