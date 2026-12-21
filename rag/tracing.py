"""Langfuse tracing, optional: if the keys are missing, every call here does nothing.

A trace is one question's journey: the parent "ask" observation with a child for each
step (vector search, LLM call). In the Langfuse UI (http://localhost:3000) you can open a
trace and see what was retrieved, the exact prompt, the answer, tokens and timing. When an
answer is wrong, the trace tells you whether retrieval or the LLM was at fault.
"""

from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
from typing import Any

from app.config import get_settings


class _NoOp:
    def update(self, **_: Any) -> None:
        pass


@lru_cache
def langfuse_client() -> Any | None:
    s = get_settings()
    if not (s.langfuse_public_key and s.langfuse_secret_key):
        return None
    from langfuse import Langfuse

    return Langfuse(
        public_key=s.langfuse_public_key, secret_key=s.langfuse_secret_key, host=s.langfuse_host
    )


@contextmanager
def observe(name: str, **kwargs: Any) -> Any:
    """`with observe("vector-search", as_type="retriever", input=q) as obs: obs.update(...)`"""
    client = langfuse_client()
    if client is None:
        yield _NoOp()
        return
    with client.start_as_current_observation(name=name, **kwargs) as obs:
        yield obs


def current_trace_url() -> str | None:
    client = langfuse_client()
    if client is None:
        return None
    trace_id = client.get_current_trace_id()
    return client.get_trace_url(trace_id=trace_id) if trace_id else None


def flush() -> None:
    """The SDK sends traces in the background; flush before a short script exits."""
    client = langfuse_client()
    if client is not None:
        client.flush()
