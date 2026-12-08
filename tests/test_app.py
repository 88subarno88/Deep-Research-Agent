"""The Streamlit app's time-and-cost tab, rendered headless."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("reportlab")
AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

APP = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"


def test_time_and_cost_tab_shows_a_run(tmp_path, monkeypatch):
    from evals import generate

    run = tmp_path / "20261209-120000-rerank-ollama-abc1234"
    run.mkdir()
    rows = [
        {"id": f"q{i}", "latency_sec": 60.0 + i, "error": None,
         "cost": {"cost_usd": 0.0, "total_tokens": 9000},
         "timings": {"search": {"wall_s": 5.0, "busy_s": 9.0, "count": 6},
                     "synthesize": {"wall_s": 25.0, "busy_s": 25.0, "count": 1}}}
        for i in range(3)
    ]  # fmt: skip
    (run / "outputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(generate, "RUNS_DIR", tmp_path)

    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception
    metrics = {m.label: m.value for m in app.metric}
    assert metrics["Latency p50 / p90"] == "61 / 62 s"
    assert metrics["Questions"] == "3 (0 errors)"
    assert any("| synthesize | 25.0 / 25.0 |" in md.value for md in app.markdown)


def test_time_and_cost_tab_without_runs(tmp_path, monkeypatch):
    from evals import generate

    monkeypatch.setattr(generate, "RUNS_DIR", tmp_path / "none")
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception
    assert any("No runs with per-stage timings" in i.value for i in app.info)
