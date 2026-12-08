"""The retrieval regression gate: dense and hybrid search on the mini corpus.

Fails if recall@5, MRR or nDCG@5 falls below the value recorded in
tests/fixtures/retrieval_mini/expected.json. After an intended change, record
new values with DRA_RECORD_RETRIEVAL_GATE=1 and commit them with the change.
"""

from __future__ import annotations

import json
import os

import pytest

from evals import retrieval_gate as gate
from src.config import settings
from tests.integration.conftest import INTEGRATION

pytestmark = INTEGRATION


async def test_retrieval_has_not_got_worse(pg_store):
    chunks, fixture = gate.load_fixture()
    assert settings.embedding_model == fixture["embedding_model"], (
        "the fixture's vectors come from another embedding model; rebuild it "
        "with `python -m evals.retrieval_gate build`"
    )
    await gate.load_into(pg_store, chunks)
    measured = await gate.measure(pg_store, fixture["queries"])

    if os.environ.get("DRA_RECORD_RETRIEVAL_GATE"):
        gate.EXPECTED_PATH.write_text(json.dumps(measured, indent=2) + "\n")
        pytest.skip(f"recorded {measured}")

    expected = json.loads(gate.EXPECTED_PATH.read_text())
    worse = [
        f"{strategy} {metric}: {measured[strategy][metric]:.4f} < recorded {value:.4f}"
        for strategy, metrics in expected.items()
        for metric, value in metrics.items()
        if measured[strategy][metric] < value - gate.TOLERANCE
    ]
    assert not worse, "retrieval got worse:\n" + "\n".join(worse)
