"""Week 1 baseline: retrieve top-k chunks, then answer with citations.

    python -m rag.chain "At what temperature must cold food be held in NYC?"

The chain, step by step:

1. Retrieve: search finds the 5 best chunks for the question, from the city, its state
   and federal layers (rag/retrieval.py), plus the best new section from a second search
   with the city named, so a stricter city or state rule is not missed (answer_search).
   Vector search by default; RETRIEVER=hybrid in .env adds keyword search.
2. Build the prompt: number the chunks [1]..[6] inside <sources> tags. The model may only
   use those, and must cite them by number. The delimiters also mark the chunks as data,
   so text inside a document cannot act as instructions (prompt-injection defence).
3. Generate: claude-sonnet-5-5 (LLM_MODEL_LARGE) answers through structured outputs, so
   the reply is guaranteed to match LLMAnswer (answer, citation_ids, confidence) and
   arrives as a validated Pydantic object.
4. Ground the citations: keep only ids that point at a retrieved chunk, and turn each into
   a Citation with the official URL (section page for eCFR, #page=N for PDFs).

Every step is traced in Langfuse when the keys are set (rag/tracing.py).
"""

from __future__ import annotations

import re
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

from app.config import get_settings
from app.schemas import AskRequest, AskResponse, Citation, RetrievedChunk
from rag import tracing
from rag.llm import get_llm_client
from rag.prompts import ANSWER_USER, SOURCE_BLOCK, answer_system
from rag.retrieval import SearchHit, answer_search

TOP_K = 5


class LLMAnswer(BaseModel):
    """The shape the model must reply in (enforced by structured outputs)."""

    answer: str = Field(
        description="The answer, citing sources as [n], with the direct answer in **bold**"
    )
    citation_ids: list[int] = Field(description="Every source number cited in the answer")
    confidence: Literal["high", "partial", "not_found"]


def _label(hit: SearchHit) -> str:
    pages = ""
    if hit.page_start:
        pages = f", page {hit.page_start}" + (
            f"-{hit.page_end}" if hit.page_end and hit.page_end != hit.page_start else ""
        )
    return f"{hit.source} {hit.section or ''} ({hit.jurisdiction}{pages})".replace("  ", " ")


def build_prompt(question: str, hits: list[SearchHit], today: date | None = None) -> str:
    sources = "\n\n".join(
        SOURCE_BLOCK.format(n=n, label=_label(hit), content=hit.content)
        for n, hit in enumerate(hits, start=1)
    )
    # Today's date lets the model pick the rate in force now from date-stamped tables.
    today = today or date.today()
    return ANSWER_USER.format(sources=sources, question=question, today=today.isoformat())


def _citation(n: int, hit: SearchHit) -> Citation:
    body = hit.content.split("\n", 1)[-1]  # drop the header line
    return Citation(
        id=n,
        jurisdiction=hit.jurisdiction,
        source=hit.source,
        section=hit.section,
        heading=hit.heading,
        page_start=hit.page_start,
        page_end=hit.page_end,
        url=hit.url,
        snippet=re.sub(r"\s+", " ", body)[:300],
    )


def _retrieved(n: int, hit: SearchHit) -> RetrievedChunk:
    return RetrievedChunk(
        **_citation(n, hit).model_dump(),
        score=round(1 - hit.distance, 4),
        distance=round(hit.distance, 4),
        content=hit.content,
    )


def answer(req: AskRequest, retriever: str | None = None) -> AskResponse:
    """`retriever` overrides settings.retriever (the eval uses it to compare searches)."""
    settings = get_settings()
    model = settings.llm_model_large
    retriever = retriever or settings.retriever
    with tracing.observe("ask", input=req.model_dump()) as root:
        # 1. Retrieve
        # The top 5 for the question as typed, plus one section found with the city named
        # (rag/retrieval.py answer_search).
        with tracing.observe(f"{retriever}-search", as_type="retriever", input=req.question) as obs:
            hits = answer_search(
                req.question, k=TOP_K, jurisdiction=req.jurisdiction, retriever=retriever
            )
            obs.update(
                output=[
                    {"n": n, "source": h.source, "section": h.section, "distance": h.distance}
                    for n, h in enumerate(hits, start=1)
                ]
            )
        if not hits:
            response = AskResponse(answer="No documents are indexed yet.", confidence="not_found")
            root.update(output=response.model_dump())
            return response

        # 2-3. Prompt and generate
        prompt = build_prompt(req.question, hits)
        system = answer_system()
        with tracing.observe(
            "llm-answer",
            as_type="generation",
            model=model,
            input={"system": system, "user": prompt},
        ) as obs:
            reply = get_llm_client().complete_json(system, prompt, LLMAnswer, model=model)
            obs.update(
                output=reply.parsed.model_dump(),
                model=reply.model,
                usage_details={"input": reply.input_tokens, "output": reply.output_tokens},
            )

        # 4. Ground the citations: ids must point at a retrieved chunk, in the order cited.
        cited = [n for n in dict.fromkeys(reply.parsed.citation_ids) if 1 <= n <= len(hits)]
        response = AskResponse(
            answer=reply.parsed.answer,
            citations=[_citation(n, hits[n - 1]) for n in cited],
            retrieved=[_retrieved(n, hit) for n, hit in enumerate(hits, start=1)],
            confidence=reply.parsed.confidence,
            model=reply.model,
            input_tokens=reply.input_tokens,
            trace_url=tracing.current_trace_url(),
        )
        root.update(output=response.model_dump())
    return response


if __name__ == "__main__":
    import sys

    question = " ".join(sys.argv[1:]) or "At what temperature must cold food be held in NYC?"
    result = answer(AskRequest(question=question))
    tracing.flush()
    print(f"\n{result.answer}\n\nconfidence: {result.confidence}   model: {result.model}")
    for c in result.citations:
        pages = f", p{c.page_start}" if c.page_start else ""
        print(f"[{c.id}] {c.source} {c.section or ''}{pages}  {c.url}")
    if result.trace_url:
        print(f"\ntrace: {result.trace_url}")
