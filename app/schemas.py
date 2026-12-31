"""Request and response models for the API."""

from typing import Literal

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    # The city or layer the question is about, e.g. "us-ny-nyc". A city also searches its
    # state ("us-ny") and "federal". None searches everything.
    jurisdiction: str | None = "us-ny-nyc"
    # "agent" or "rag"; None uses ANSWER_MODE from .env (app/config.py answer_mode).
    mode: Literal["agent", "rag"] | None = None


class Citation(BaseModel):
    id: int  # the [n] number used in the answer
    jurisdiction: str  # "federal", "us-ny", "us-ny-nyc", ...
    source: str  # short document name, e.g. "NYC Health Code Article 81"
    section: str | None  # e.g. "81.09"; None for text outside numbered sections
    heading: str | None
    page_start: int | None  # PDF pages; None for eCFR sections
    page_end: int | None
    url: str  # opens the official document at the cited section or page
    snippet: str  # start of the chunk the claim came from


class RetrievedChunk(Citation):
    """One of the chunks the search returned, cited or not (for debugging retrieval)."""

    # None for an inspection data table (the agent), which no search ranked.
    score: float | None  # cosine similarity to the question, 1 - distance: higher = closer
    distance: float | None  # pgvector cosine distance (<=>): lower = closer
    content: str  # the full chunk text the model saw, header line included


class AgentInfo(BaseModel):
    """What the agent did for one question (agent/api.py). None when plain RAG answered."""

    steps: list[str] = []  # the plan in words: "rules: cold holding temperature", ...
    checked: bool = False  # the verifier's claim check ran (not only the free number check)
    passed: bool | None = None  # the last check passed
    rewrites: int = 0  # answers rewritten after a failed check (at most 1)
    skipped: list[str] = []  # optional steps not run, and why (token budget, deadline)
    errors: list[str] = []  # steps that failed; the answer was written without them
    tokens: int = 0  # every model call, in and out
    cost_usd: float | None = None  # estimate at list prices (agent/api.py PRICES)


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation] = []
    # Every chunk the search returned, in rank order; `id` is its [n] in the prompt.
    retrieved: list[RetrievedChunk] = []
    confidence: Literal["high", "partial", "not_found", "unknown"] = "unknown"
    model: str | None = None  # the model that answered
    input_tokens: int | None = None  # prompt size, to compare retrievers that send more text
    trace_url: str | None = None  # Langfuse trace for this question, if tracing is on
    mode: Literal["agent", "rag"] | None = None  # which one answered
    agent: AgentInfo | None = None
