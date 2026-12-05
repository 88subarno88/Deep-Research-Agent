"""Shared pytest fixtures. Network access is blocked for every test (see pyproject.toml)."""

from __future__ import annotations

import os

# Before anything imports src.config: tests use the code defaults, never the
# developer's .env (which may set keys, models or chunk sizes CI doesn't have).
os.environ["DRA_ENV_FILE"] = ""

import pytest  # noqa: E402

from tests.fakes import FakeEmbedder, FakeStore  # noqa: E402


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def fake_store() -> FakeStore:
    return FakeStore()
