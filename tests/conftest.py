"""Shared pytest fixtures. Network access is blocked for every test (see pyproject.toml)."""

from __future__ import annotations

import pytest

from tests.fakes import FakeEmbedder, FakeStore


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def fake_store() -> FakeStore:
    return FakeStore()
