"""Streamlit front end for the copilot.

Run the API first (make api), then:  make ui
(or: streamlit run ui/streamlit_app.py)

The page only talks to the API over HTTP (POST /ask). Set API_URL in .env or the
environment to point it somewhere other than http://localhost:8000.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import httpx
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
TIMEOUT_S = 120

JURISDICTIONS = {
    "New York City (+ NY State + federal)": "us-ny-nyc",
    "NY State (+ federal)": "us-ny",
    "Federal only": "federal",
    "Everything": None,
}


@dataclass
class UICitation:
    id: int | None
    source: str
    section: str | None
    heading: str | None
    jurisdiction: str | None
    page_start: int | None
    page_end: int | None
    url: str
    snippet: str


@dataclass
class UIChunk:
    """One chunk the search returned (cited or not), in rank order."""

    citation: UICitation  # source, section, pages and url, same shape as a citation
    score: float | None  # cosine similarity: higher = closer
    distance: float | None  # cosine distance: lower = closer
    text: str


@dataclass
class UIAnswer:
    answer: str
    confidence: str | None
    model: str | None
    trace_url: str | None
    citations: list[UICitation] = field(default_factory=list)
    chunks: list[UIChunk] = field(default_factory=list)


def _parse_citation(c: dict) -> UICitation:
    return UICitation(
        id=c.get("id"),
        source=c.get("source") or "Source",
        section=c.get("section"),
        heading=c.get("heading"),
        jurisdiction=c.get("jurisdiction"),
        page_start=c.get("page_start", c.get("page")),
        page_end=c.get("page_end"),
        url=c.get("url") or "",
        snippet=c.get("snippet") or "",
    )


def parse_ask_response(data: dict) -> UIAnswer:
    """Turn the /ask JSON into what the page shows. The only place that knows the schema.

    Matches app/schemas.py AskResponse: {answer, citations[], retrieved[], confidence, model,
    trace_url}. Each citation: {id, jurisdiction, source, section, heading, page_start,
    page_end, url, snippet}; each retrieved chunk adds {score, distance, content}.
    Missing fields are tolerated, so small schema changes don't break the page.
    """
    citations = [_parse_citation(c) for c in data.get("citations") or []]
    # retrieved: every chunk the search returned, cited or not (Citation fields + score,
    # distance, content).
    chunks = [
        UIChunk(
            citation=_parse_citation(h),
            score=h.get("score"),
            distance=h.get("distance"),
            text=h.get("content") or h.get("snippet") or "",
        )
        for h in data.get("retrieved") or []
    ]
    return UIAnswer(
        answer=data.get("answer", ""),
        confidence=data.get("confidence"),
        model=data.get("model"),
        trace_url=data.get("trace_url"),
        citations=citations,
        chunks=chunks,
    )


def ask(question: str, jurisdiction: str | None) -> UIAnswer:
    resp = httpx.post(
        f"{API_URL}/ask",
        json={"question": question, "jurisdiction": jurisdiction},
        timeout=TIMEOUT_S,
    )
    if resp.status_code != 200:
        try:
            detail = resp.json().get("detail", resp.text)
        except ValueError:
            detail = resp.text
        raise RuntimeError(f"API returned {resp.status_code}: {detail}")
    return parse_ask_response(resp.json())


def citation_label(c: UICitation) -> str:
    parts = [c.source]
    if c.section:
        parts.append(f"§{c.section}")
    label = " ".join(parts)
    if c.heading:
        label += f" ({c.heading})"
    if c.page_start:
        pages = f"p. {c.page_start}"
        if c.page_end and c.page_end != c.page_start:
            pages = f"pp. {c.page_start}-{c.page_end}"
        label += f", {pages}"
    return label


CONFIDENCE_BADGE = {
    "high": ":green-badge[high confidence]",
    "partial": ":orange-badge[partial answer]",
    "not_found": ":red-badge[not found in sources]",
}


# ---------------------------------------------------------------- page

st.set_page_config(page_title="Restaurant Launch Copilot", page_icon="🍽️")
st.title("Restaurant Launch Copilot")
st.caption("Cited answers from NYC, New York State and federal food rules.")

with st.sidebar:
    scope = st.selectbox("Search in", list(JURISDICTIONS), index=0)
    show_chunks = st.checkbox("Show retrieved chunks", value=False)
    st.caption(f"API: {API_URL}")

with st.form("ask"):
    question = st.text_area(
        "Your question",
        placeholder="At what temperature must cold food be held in NYC?",
        height=80,
    )
    submitted = st.form_submit_button("Ask", type="primary")

if submitted:
    if len(question.strip()) < 3:
        st.warning("Please type a question (at least 3 characters).")
    else:
        with st.spinner("Searching the rules and writing an answer..."):
            try:
                st.session_state["result"] = ask(question.strip(), JURISDICTIONS[scope])
            except httpx.ConnectError:
                st.error(f"Can't reach the API at {API_URL}. Is it running? Try: make api")
                st.session_state.pop("result", None)
            except (httpx.HTTPError, RuntimeError) as exc:
                st.error(str(exc))
                st.session_state.pop("result", None)

result: UIAnswer | None = st.session_state.get("result")
if result:
    st.subheader("Answer")
    if result.confidence in CONFIDENCE_BADGE:
        st.markdown(CONFIDENCE_BADGE[result.confidence])
    st.markdown(result.answer)

    if result.citations:
        # Smaller than the answer, so the answer stays the focus.
        st.markdown("##### Sources")
        for c in result.citations:
            num = f"[{c.id}] " if c.id is not None else ""
            link = f"[{citation_label(c)}]({c.url})" if c.url else citation_label(c)
            st.caption(f"{num}{link}" + (f" · {c.jurisdiction}" if c.jurisdiction else ""))
    else:
        st.info("No citations were returned for this answer.")

    if show_chunks:
        with st.expander("Retrieved chunks", expanded=True):
            if result.chunks:
                st.caption(
                    "Every chunk the search returned, in rank order. Score is cosine "
                    "similarity to the question (higher = closer)."
                )
                cited_ids = {c.id for c in result.citations}
                for ch in result.chunks:
                    c = ch.citation
                    title = f"[{c.id}] {citation_label(c)}"
                    if c.url:
                        title = f"[{title}]({c.url})"
                    score = f"score {ch.score:.3f}" if isinstance(ch.score, int | float) else ""
                    tag = " · :green-badge[cited]" if c.id in cited_ids else ""
                    st.markdown(f"**{title}**  \n:gray[{score}]{tag}")
                    st.text(ch.text[:1500])
            else:
                st.caption(
                    "The API didn't return the retrieved chunks, "
                    "so these are the snippets of the cited chunks only."
                )
                for c in result.citations:
                    st.markdown(f"**[{c.id}] {citation_label(c)}**")
                    st.text(c.snippet)

    meta = [f"model: {result.model}"] if result.model else []
    if result.trace_url:
        meta.append(f"[Langfuse trace]({result.trace_url})")
    if meta:
        st.caption(" · ".join(meta))
