"""Streamlit front end for the copilot.

Run the API first (make api), then:  make ui
(or: streamlit run ui/streamlit_app.py)

The page only talks to the API over HTTP (POST /ask). Set API_URL in .env or the
environment to point it somewhere other than http://localhost:8000.

The sidebar picks what answers: the agent (rules and NYC inspection data, checks its own
answer) or plain RAG (rules only). It starts on ANSWER_MODE from .env, as the API does.
"""

from __future__ import annotations

import dataclasses
import html
import os
import re
from dataclasses import dataclass, field

import httpx
import streamlit as st
from cities import COVERED, DEFAULT, by_name, uncovered_city
from dotenv import load_dotenv
from notes import trust_note

load_dotenv()
API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
# The agent can plan, search, query, answer, check and rewrite: up to about 2.5 minutes
# (agent/limits.py DEADLINE_S, plus the call in flight). Plain RAG takes 10 to 30 seconds.
TIMEOUT_S = {"agent": 240, "rag": 120}
MODES = {"agent": "Agent: rules and NYC inspection data", "rag": "Plain RAG: rules only"}
DEFAULT_MODE = os.getenv("ANSWER_MODE", "agent") if os.getenv("ANSWER_MODE") in MODES else "agent"
# "How the agent answered" (plan, check, tokens, cost) is for building and debugging, not
# for restaurant owners; the same details are on the Langfuse trace.
SHOW_AGENT_DETAILS = os.getenv("SHOW_AGENT_DETAILS", "false").strip().lower() in (
    "1",
    "true",
    "yes",
)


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


CITE_RE = re.compile(r"\[(\d+)\]")
BOLD_RE = re.compile(r"\*\*([^*\[\]]+)\*\*")


def render_answer(result: UIAnswer) -> str:
    """Answer markdown with each [n] shown as a small superscript link to its source.

    The answer text keeps its [n] markers (the judge and citation code rely on them); only
    the display changes. Everything else is HTML-escaped, so only our <sup>/<a> tags are raw.
    """
    by_id = {c.id: c for c in result.citations if c.id is not None}
    # Escape HTML, and $ so Streamlit does not read "$11.35 ... $5.65" as LaTeX.
    text = html.escape(result.answer, quote=False).replace("$", "\\$")

    def cite(m: re.Match[str]) -> str:
        n = int(m.group(1))
        c = by_id.get(n)
        style = "color: gray; text-decoration: none; font-size: 0.75em"
        if c is None or not c.url:
            return f'<sup style="color: gray; font-size: 0.75em; line-height: 0">[{n}]</sup>'
        title = html.escape(citation_label(c))
        url = html.escape(c.url)
        return (
            f'<sup><a href="{url}" target="_blank" title="{title}" style="{style}">[{n}]</a></sup>'
        )

    text = CITE_RE.sub(cite, text)
    # Colour the bolded direct answer with a theme-aware accent (light and dark mode).
    return BOLD_RE.sub(r":blue[**\1**]", text)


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
    mode: str | None = None  # "agent" or "rag": which one answered
    agent: dict | None = None  # what the agent did (app/schemas.py AgentInfo)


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
        mode=data.get("mode"),
        agent=data.get("agent"),
    )


def ask(question: str, jurisdiction: str | None, mode: str) -> UIAnswer:
    resp = httpx.post(
        f"{API_URL}/ask",
        json={"question": question, "jurisdiction": jurisdiction, "mode": mode},
        timeout=TIMEOUT_S[mode],
    )
    if resp.status_code != 200:
        try:
            detail = resp.json().get("detail", resp.text)
        except ValueError:
            detail = resp.text
        raise RuntimeError(f"API returned {resp.status_code}: {detail}")
    return parse_ask_response(resp.json())


def renumber(result: UIAnswer) -> UIAnswer:
    """Number the sources 1, 2, 3 in the order the answer first cites them.

    The API's [n] is a chunk's place in the prompt, so an answer can read [3] [4] [1]. This
    changes the page only: the trace, the eval and the judge keep the model's numbers.
    Chunks the answer never cites are numbered after the cited ones, in rank order.

    Sources lists only sources the text cites: the model's citation_ids can name sources it
    dropped from the text (seen 2026-12-29: one sentence citing [1], citation_ids [1, 3, 6]).
    """
    in_text = list(dict.fromkeys(int(m) for m in CITE_RE.findall(result.answer)))
    order = list(in_text)
    order += [c.id for c in result.citations if c.id is not None and c.id not in order]
    order += [
        ch.citation.id
        for ch in result.chunks
        if ch.citation.id is not None and ch.citation.id not in order
    ]
    new = {old: n for n, old in enumerate(order, start=1)}

    def cite(c: UICitation) -> UICitation:
        return dataclasses.replace(c, id=new.get(c.id, c.id) if c.id is not None else None)

    return dataclasses.replace(
        result,
        answer=CITE_RE.sub(lambda m: f"[{new.get(int(m[1]), int(m[1]))}]", result.answer),
        citations=sorted(
            (cite(c) for c in result.citations if not in_text or c.id in in_text),
            key=lambda c: c.id or 0,
        ),
        chunks=[dataclasses.replace(ch, citation=cite(ch.citation)) for ch in result.chunks],
    )


def citation_label(c: UICitation) -> str:
    label = c.source
    if c.section:
        # Section numbers get a §: "§81.09". Named parts don't: "Annex 5", "APPENDIX 23-C".
        # "Annex 3 8-501.20" reads as "Annex 3, 8-501.20".
        annex = re.match(r"(Annex \d+)\s+(.+)", c.section)
        if annex:
            label += f", {annex[1]}, {annex[2]}"
        elif c.section[0].isdigit():
            label += f" §{c.section}"
        else:
            label += f", {c.section}"
    if c.heading:
        label += f" ({c.heading})"
    if c.page_start:
        pages = f"p. {c.page_start}"
        if c.page_end and c.page_end != c.page_start:
            pages = f"pp. {c.page_start}-{c.page_end}"
        label += f", {pages}"
    return label


CONFIDENCE_BADGE = {
    "high": ":green-badge[:material/check_circle: High confidence]",
    "partial": ":orange-badge[:material/error: Partial answer]",
    "not_found": ":red-badge[:material/help: Not found in the sources]",
}

JURISDICTION_LABEL = {"us-ny-nyc": "New York City", "us-ny": "New York State", "federal": "Federal"}


def show_result(result: UIAnswer) -> None:
    result = renumber(result)
    with st.container(border=True):
        badge = CONFIDENCE_BADGE.get(result.confidence or "", "")
        st.markdown(f"#### Answer &nbsp; {badge}")
        st.markdown(render_answer(result), unsafe_allow_html=True)
        note = trust_note(result.agent, result.confidence)
        if note:  # only when the agent's answer is less certain than it looks
            st.warning(note, icon=":material/warning:")
        st.caption(
            ":material/info: General information, not legal advice. Confirm with the "
            "relevant agency before acting on this."
        )

    if result.citations:
        # One small block, so the sources stay quieter than the answer.
        lines = []
        for c in result.citations:
            num = f"[{c.id}] " if c.id is not None else ""
            link = f"[{citation_label(c)}]({c.url})" if c.url else citation_label(c)
            where = JURISDICTION_LABEL.get(c.jurisdiction or "", c.jurisdiction or "")
            lines.append(f"{num}{link}" + (f" · {where}" if where else ""))
        st.caption("**Sources**  \n" + "  \n".join(lines))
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

    if result.agent and SHOW_AGENT_DETAILS:
        show_agent(result.agent)

    meta = [f"model: {result.model}"] if result.model else []
    if result.trace_url:
        meta.append(f"[Langfuse trace]({result.trace_url})")
    if meta:
        st.caption(" · ".join(meta))


def show_agent(info: dict) -> None:
    """A quiet summary of what the agent did: its steps, the check, anything skipped."""

    def plain(text: str) -> str:  # no brackets: ":orange[...]" must not end early
        return text.replace("[", "(").replace("]", ")")

    lines = [f"{n}. {plain(s)}" for n, s in enumerate(info.get("steps") or [], 1)]
    if info.get("checked"):
        result = "passed" if info.get("passed") else "still found problems"
        if info.get("rewrites"):
            lines.append(
                f"The first answer failed the check and was rewritten; the new one {result}"
            )
        else:
            lines.append(f"Answer checked against its sources: {result}")
    elif info.get("passed") is not None:
        lines.append("Numbers checked against the sources (the full check did not run)")
    lines += [f":orange[{plain(x)}]" for x in info.get("skipped") or []]
    lines += [f":red[{plain(x)}]" for x in info.get("errors") or []]
    cost = info.get("cost_usd")
    lines.append(f"{info.get('tokens', 0):,} tokens" + (f", about ${cost:.3f}" if cost else ""))
    text = "**How the agent answered**  \n" + "  \n".join(lines)
    st.caption(text.replace("$", "\\$"))  # a $ would start LaTeX


# ---------------------------------------------------------------- page

st.set_page_config(page_title="Restaurant Launch Copilot", page_icon="🍽️")
# Fork, plate and knife drawn inline: it scales with the heading and uses the text colour,
# so it stays sharp in light and dark mode (the 🍽️ emoji rendered small and washed out on
# Windows).
PLATE_ICON = (
    '<svg viewBox="0 0 64 40" height="0.95em" aria-hidden="true" fill="none" '
    'stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" '
    'style="vertical-align: -0.12em; margin-right: 0.3em">'
    # fork: three tines, a curved neck, the handle
    '<path d="M5 3v10M9 3v10M13 3v10M5 13q4 5 8 0M9 16v21" stroke-width="2.6"/>'
    # plate: rim and inner well
    '<circle cx="32" cy="20" r="15.5" stroke-width="3"/>'
    '<circle cx="32" cy="20" r="9.5" stroke-width="1.6" opacity="0.6"/>'
    # knife: blade and handle
    '<path d="M55 3c5 4 5.5 13 1 17h-1z" fill="currentColor" stroke-width="1.6"/>'
    '<path d="M55.5 20v17" stroke-width="2.6"/>'
    "</svg>"
)
st.markdown(f"# {PLATE_ICON}Restaurant Launch Copilot", unsafe_allow_html=True)
# Answers bold their key phrase. Streamlit draws <strong> at weight 600, which barely shows
# against white-on-dark text, so use the font's full bold.
# Bullet lists: state the markers outright and keep them inside the list's own box, so a
# browser setting or dark-mode extension that resets list styles can't leave items with no
# bullet (seen on 2026-12-29 in a dark page; not reproduced in Chromium light or dark).
st.html(
    "<style>"
    "[data-testid='stMarkdownContainer'] strong { font-weight: 800; }"
    "[data-testid='stMarkdownContainer'] ul { list-style: disc outside; padding-left: 1.4em; }"
    "[data-testid='stMarkdownContainer'] ul ul { list-style-type: circle; }"
    "[data-testid='stMarkdownContainer'] li { display: list-item; margin-left: 0; }"
    "[data-testid='stMarkdownContainer'] li::marker { color: currentColor; }"
    "</style>"
)
with st.sidebar:
    mode = st.radio(
        "Answer with",
        list(MODES),
        index=list(MODES).index(DEFAULT_MODE),
        format_func=MODES.get,
        help="The agent also answers questions about NYC inspection results and checks its "
        "answer, but takes longer and costs more (about 1 to 8 cents a question, against "
        "about 4 for plain RAG).",
    )
    show_chunks = st.checkbox("Show retrieved chunks", value=False)
    st.caption(f"API: {API_URL}")

if mode == "agent":
    st.caption(
        "Cited answers from NYC, New York State and federal food rules, and NYC restaurant "
        "inspection results."
    )
else:
    st.caption("Cited answers from NYC, New York State and federal food rules.")

# One search covers the picked city's own rules plus its state's and federal rules.
city = by_name(
    st.selectbox(
        "City",
        [c.name for c in COVERED],
        index=COVERED.index(DEFAULT),
        help="Answers use this city's rules together with its state and federal rules. "
        "More cities appear here as their rules are loaded.",
    )
)

with st.form("ask"):
    question = st.text_area(
        "Your question",
        placeholder="At what temperature must cold food be held in NYC?",
        height=80,
        label_visibility="collapsed",
    )
    submitted = st.form_submit_button("Ask", type="primary", icon=":material/search:")

# A new question must clear the old answer at once, not leave it faded until the new one
# arrives. The answer lives in its own slot (`out`), which this run fills with an empty
# element straight away; the spinner sits in a separate slot (`status`) so the two updates
# are not merged into one.
status = st.empty()
out = st.empty()
if submitted:
    st.session_state.pop("result", None)
    missing = uncovered_city(question, city)
    if len(question.strip()) < 3:
        status.warning("Please type a question (at least 3 characters).")
    elif missing:
        loaded = ", ".join(c.name for c in COVERED)
        status.info(
            f"{missing} isn't covered yet. Only {loaded} rules are loaded so far.",
            icon=":material/location_off:",
        )
    else:
        st.session_state["city"] = city.name
        wait = (
            f"Planning, then checking {city.name} rules and inspection data. "
            "This can take up to a minute..."
            if mode == "agent"
            else f"Searching {city.name} rules..."
        )
        with status.container(), st.spinner(wait):
            try:
                st.session_state["result"] = ask(question.strip(), city.jurisdiction, mode)
            except httpx.ConnectError:
                st.error(f"Can't reach the API at {API_URL}. Is it running? Try: make api")
            except httpx.TimeoutException:
                st.error(
                    f"No answer after {TIMEOUT_S[mode]} seconds. The API may still be working "
                    "on it; try again, or switch to plain RAG in the sidebar."
                )
            except (httpx.HTTPError, RuntimeError) as exc:
                st.error(str(exc))

result: UIAnswer | None = st.session_state.get("result")
if result:
    with out.container():
        city_name = st.session_state.get("city", "New York City")
        st.caption(f":material/location_on: {city_name} · city, state and federal rules")
        show_result(result)
