"""Agent tools: plain Python functions. The graph's nodes call them; they know nothing about
LangGraph, so each one can be tested on its own."""

from dataclasses import asdict

from agent.inspections import DESCRIPTIONS, StatsResult, get_inspection_stats
from rag.retrieval import answer_search

__all__ = [
    "DESCRIPTIONS",
    "StatsResult",
    "get_inspection_stats",
    "search_rules",
    "is_long_commentary",
    "calculate",
]

# "several-section" is the app's search (RETRIEVER in .env): Haiku writes 3-4 searches, and
# whole sections come back (about $0.0001 per search). "vector-section" is the free one,
# used by the free demo and anywhere a test must not pay.
APP_RETRIEVER = "several-section"
FREE_RETRIEVER = "vector-section"


# Long FDA Food Code annexes are guidance about the rules (how to inspect, why a rule
# exists), not rules. The app's search adds them when a rule's text refers to them, and one
# can be 5,000 tokens: a quarter of a temperature answer's input. In the app's last full run
# (eval/runs/20261230-132157, 65 questions) 13 annex sections over this size were sent, one
# was cited (q049, already graded partial), and none was a gold source. Only federal FDA
# annexes are dropped, so no city or state section is ever lost here.
LONG_COMMENTARY_CHARS = 6000


def is_long_commentary(hit: dict) -> bool:
    return (
        hit["jurisdiction"] == "federal"
        and hit["source"] == "FDA Food Code"
        and (hit["section"] or "").startswith("Annex")
        and len(hit["content"]) > LONG_COMMENTARY_CHARS
    )


def search_rules(
    query: str,
    retriever: str = FREE_RETRIEVER,
    jurisdiction: str | None = "us-ny-nyc",  # None: every layer
    drop_long_commentary: bool = True,
) -> list[dict]:
    """Rule sections for `query` from city, state and federal layers, via the app's
    answer_search (the same search /ask uses, including the extra city-named search),
    without long FDA annex commentary unless drop_long_commentary is False."""
    hits = [asdict(h) for h in answer_search(query, jurisdiction=jurisdiction, retriever=retriever)]
    if drop_long_commentary:
        hits = [h for h in hits if not is_long_commentary(h)]
    return hits


def calculate(expression: str) -> float:
    """Safe arithmetic for counts, rates and percentages (no eval())."""
    raise NotImplementedError("later in week 4, if the planner needs it")
