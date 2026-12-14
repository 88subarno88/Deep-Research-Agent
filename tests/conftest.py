"""Shared pytest fixtures. Network access is blocked for every test (see pyproject.toml)."""

from __future__ import annotations

import os

# Before anything imports src.config: tests use the code defaults, never the
# developer's .env (which may set keys, models or chunk sizes CI doesn't have).
os.environ["DRA_ENV_FILE"] = ""

import pytest  # noqa: E402

from src.config import settings  # noqa: E402
from tests.fakes import FakeEmbedder, FakeStore  # noqa: E402


@pytest.fixture(autouse=True)
def _no_model_downloads(monkeypatch):
    """The claim check is on by default, and loads an NLI model that tests
    can't download. A test that wants it sets it."""
    monkeypatch.setattr(settings, "verify_claims", False)


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def fake_store() -> FakeStore:
    return FakeStore()
