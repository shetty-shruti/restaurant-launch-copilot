"""Shared test setup."""

import pytest


@pytest.fixture(autouse=True)
def no_langfuse(monkeypatch):
    """Tests never send traces, even when .env has Langfuse keys: the fake runs were
    showing up next to real questions in the Langfuse UI."""
    from rag import tracing

    monkeypatch.setattr(tracing, "langfuse_client", lambda: None)
