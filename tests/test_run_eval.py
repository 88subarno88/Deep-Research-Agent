"""The eval runner's command line and aggregation."""

from __future__ import annotations

import pytest

from evals import run_eval


def test_mean_skips_metrics_that_do_not_apply():
    assert run_eval._mean([0.5, None, 1.0]) == 0.75
    assert run_eval._mean([None, None]) is None
    assert run_eval._mean([]) is None


def test_cli_offers_exactly_the_real_strategies(monkeypatch):
    seen = {}

    async def fake_run(strategy, provider, out):
        seen.update(strategy=strategy, provider=provider, out=out)

    monkeypatch.setattr(run_eval, "run_eval", fake_run)
    monkeypatch.setattr(
        "sys.argv", ["run_eval", "--strategy", "closed_book", "--provider", "ollama"]
    )
    run_eval.main()
    assert seen == {
        "strategy": "closed_book",
        "provider": "ollama",
        "out": "closed_book_ollama.json",
    }


def test_cli_rejects_the_old_baseline_option(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["run_eval", "--strategy", "baseline"])
    with pytest.raises(SystemExit):
        run_eval.main()
    assert "invalid choice: 'baseline'" in capsys.readouterr().err
