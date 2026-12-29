"""Request and response models for the API."""

from typing import Literal

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    # The city or layer the question is about, e.g. "us-ny-nyc". A city also searches its
    # state ("us-ny") and "federal". None searches everything.
    jurisdiction: str | None = "us-ny-nyc"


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

    score: float  # cosine similarity to the question, 1 - distance: higher = closer
    distance: float  # pgvector cosine distance (<=>): lower = closer
    content: str  # the full chunk text the model saw, header line included


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation] = []
    # Every chunk the search returned, in rank order; `id` is its [n] in the prompt.
    retrieved: list[RetrievedChunk] = []
    confidence: Literal["high", "partial", "not_found", "unknown"] = "unknown"
    model: str | None = None  # the model that answered
    input_tokens: int | None = None  # prompt size, to compare retrievers that send more text
    trace_url: str | None = None  # Langfuse trace for this question, if tracing is on
