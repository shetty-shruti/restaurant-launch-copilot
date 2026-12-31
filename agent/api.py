"""The agent behind POST /ask: runs the graph and returns the same AskResponse plain RAG does.

    ANSWER_MODE=agent in .env (the default), or {"mode": "agent"} in one request.

The screen needs no second format. Rule sections become citations as in rag/chain.py. An
inspection data table becomes a citation too: source "NYC inspection data", the template
and filter as its heading, the first rows as its snippet, and a link to the dataset on NYC
Open Data. What the agent did (its plan, the check, a rewrite, anything skipped) goes in
AskResponse.agent.

The agent is built once, with the real planner, writer and verifier: every question costs
money (about 1 cent with data only, about 4 cents with rules, about 8 with a rewrite).
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

from app.schemas import AgentInfo, AskRequest, AskResponse, Citation, RetrievedChunk

DATASET_URL = (
    "https://data.cityofnewyork.us/Health/"
    "DOHMH-New-York-City-Restaurant-Inspection-Results/43nn-pn8j"
)
# USD per million tokens, in and out (platform.claude.com pricing, 2026-12-30). A model not
# listed here leaves cost_usd empty rather than guessing.
PRICES = {"claude-sonnet-5-5": (2.00, 10.00), "claude-haiku-5-5": (0.10, 0.50)}
SEARCH_COST = 0.0003  # Haiku writing 3-4 searches for one rules step (estimate)


@lru_cache
def agent_graph() -> Any:
    from agent import tools
    from agent.answer import ModelWriter
    from agent.graph import build_graph
    from agent.planner import ModelPlanner
    from agent.verifier import ModelVerifier

    return build_graph(ModelPlanner(), ModelWriter(), tools.APP_RETRIEVER, ModelVerifier())


def answer(req: AskRequest, graph: Any = None) -> AskResponse:
    """Answer `req` with the agent. `graph` is for tests (a graph built with fakes)."""
    from rag import tracing

    graph = graph or agent_graph()
    with tracing.observe("ask-agent", input=req.model_dump()) as root:
        state = graph.invoke({"question": req.question, "jurisdiction": req.jurisdiction})
        response = to_response(state)
        response.trace_url = tracing.current_trace_url()  # inside the span, as rag/chain.py
        # The plan, check, tokens and cost on the trace itself; each step is a child of it.
        agent_info = response.agent.model_dump() if response.agent else None
        root.update(output=response.model_dump(), metadata=agent_info)
    return response


# ----------------------------------------------------------------------- state -> response


def records(tool_results: list[dict]) -> dict[str, dict]:
    """Each source's label -> what the screen needs about it, from the tools' results."""
    from agent.answer import data_content, data_label

    out: dict[str, dict] = {}
    for r in tool_results:
        if r["tool"] == "search_rules":
            for h in r["hits"]:
                label = f"{h['source']} {h['section'] or ''} ({h['jurisdiction']})"
                out.setdefault(label.replace("  ", " "), {"kind": "rules", **h})
        else:
            step = r["step"]
            label = data_label(r)
            heading = label.removeprefix("NYC inspection data: ")
            out[label] = {
                "kind": "data",
                "jurisdiction": "us-ny-nyc",
                "source": "NYC inspection data",
                "section": None,
                "heading": heading.replace(step["template"], step["template"].replace("_", " ")),
                "page_start": None,
                "page_end": None,
                "url": DATASET_URL,
                "content": data_content(r),
                "distance": None,
            }
    return out


def _citation(n: int, rec: dict) -> Citation:
    body = rec["content"] if rec["kind"] == "data" else rec["content"].split("\n", 1)[-1]
    return Citation(
        id=n,
        jurisdiction=rec["jurisdiction"],
        source=rec["source"],
        section=rec["section"],
        heading=rec["heading"],
        page_start=rec["page_start"],
        page_end=rec["page_end"],
        url=rec["url"] or "",
        snippet=re.sub(r"\s+", " ", body)[:300],
    )


def _retrieved(n: int, rec: dict) -> RetrievedChunk:
    distance = rec.get("distance")
    return RetrievedChunk(
        **_citation(n, rec).model_dump(),
        score=None if distance is None else round(1 - distance, 4),
        distance=None if distance is None else round(distance, 4),
        content=rec["content"],
    )


def step_text(step: dict) -> str:
    if step["kind"] == "rules":
        return f"rules: {step['search']}"
    parts = [step["template"].replace("_", " ")]
    parts += [str(step[k]) for k in ("violation_code", "borough", "since") if step.get(k)]
    return "inspection data: " + ", ".join(parts)


def cost(state: dict) -> float | None:
    """Estimated USD for every model call the agent made, at list prices."""
    calls = []
    info = state.get("plan_info") or {}
    if info.get("model"):
        calls.append((info["model"], info["input_tokens"], info["output_tokens"]))
    writer_model = (state.get("answer_info") or {}).get("model")
    calls += [(writer_model, i, o) for i, o in state.get("answer_tokens", [])]
    calls += [
        (v["model"], v["input_tokens"], v["output_tokens"])
        for v in state.get("verdicts", [])
        if v.get("model")
    ]
    total = 0.0
    for model, tokens_in, tokens_out in calls:
        if not (tokens_in or tokens_out):
            continue
        if model not in PRICES:
            return None
        price_in, price_out = PRICES[model]
        total += (tokens_in * price_in + tokens_out * price_out) / 1e6
    searches = sum(r["tool"] == "search_rules" for r in state.get("tool_results", []))
    return round(total + searches * SEARCH_COST, 4)


def to_response(state: dict) -> AskResponse:
    recs = records(state.get("tool_results", []))
    sources = state.get("sources", [])  # what the writer was given, numbered from 1
    numbered = [(n, recs[s["label"]]) for n, s in enumerate(sources, 1) if s["label"] in recs]
    by_n = dict(numbered)
    verdict = state.get("verdict") or {}
    info = state.get("answer_info") or {}
    errors = list(state.get("errors", []))
    if info.get("error"):
        errors.append(info["error"])  # the writer fell back, used the backup model, or trimmed
    confidence = state.get("confidence") or ("not_found" if state.get("out_of_scope") else None)
    return AskResponse(
        answer=state.get("answer", ""),
        citations=[
            _citation(c["n"], by_n[c["n"]]) for c in state.get("citations", []) if c["n"] in by_n
        ],  # fmt: skip
        retrieved=[_retrieved(n, rec) for n, rec in numbered],
        confidence=confidence or "unknown",
        model=info.get("model"),
        input_tokens=info.get("input_tokens"),
        mode="agent",
        agent=AgentInfo(
            steps=[step_text(s) for s in state.get("plan", [])],
            checked=bool(verdict.get("model")),
            passed=verdict.get("passed"),
            rewrites=state.get("rewrites", 0),
            skipped=state.get("skipped", []),
            errors=errors,
            tokens=state.get("tokens", 0),
            cost_usd=cost(state),
        ),
    )
