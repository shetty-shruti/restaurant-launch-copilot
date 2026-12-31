"""Plain notes for the answer page, kept apart from Streamlit so they can be tested."""

from __future__ import annotations


def trust_note(info: dict | None, confidence: str | None = None) -> str | None:
    """One sentence for the reader when the agent's answer is less certain than it looks:
    the check failed even after a rewrite, the check did not run, or a lookup failed.
    None when all went well, for plain RAG answers, and for questions out of scope."""
    if not info or confidence == "not_found":
        return None
    if info.get("checked") and info.get("passed") is False:
        return (
            "We couldn't confirm every part of this answer against its sources. "
            "Check the cited sections before relying on it."
        )
    if not info.get("checked"):
        return "We couldn't fully check this answer against its sources."
    if info.get("errors"):
        return "Some information couldn't be looked up, so this answer may be incomplete."
    return None
