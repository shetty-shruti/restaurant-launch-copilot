"""Retrieval: vector search (week 1), then hybrid + rerank experiments (weeks 2 to 3).

Retrieval = "find the chunks most likely to contain the answer". The week 1 baseline is
pure vector search:

1. Embed the question with bge-small (with bge's query prefix, see rag/embeddings.py).
2. Ask pgvector for the k chunks whose vectors are closest to it. `<=>` is cosine
   distance: 0 = same direction (same meaning), up to 2 = opposite. The HNSW index makes
   this fast without comparing against every row.
3. Filter by jurisdiction in the same query, so a NYC question never gets Chicago rules.

Jurisdictions are layered: a city question also needs its state's rules and federal
rules, because all three apply. "us-ny-nyc" therefore searches us-ny-nyc + us-ny + federal.

    python -m rag.retrieval "can my employer keep my tips?"
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.db import connect
from rag.embeddings import embed_query


@dataclass
class SearchHit:
    id: int  # chunks.id, logged in the audit trail later
    distance: float  # cosine distance to the question (lower = closer)
    jurisdiction: str
    source: str
    section: str | None
    heading: str | None
    page_start: int | None
    page_end: int | None
    url: str
    content: str  # header line + chunk text, exactly what was embedded


def jurisdictions_for(jurisdiction: str | None) -> list[str] | None:
    """The layers a question about `jurisdiction` must search. None = no filter.

    'us-ny-nyc' -> ['us-ny-nyc', 'us-ny', 'federal']   (city, its state, federal)
    'us-ny'     -> ['us-ny', 'federal']
    'federal'   -> ['federal']
    """
    if jurisdiction is None:
        return None
    layers = [jurisdiction]
    parts = jurisdiction.split("-")
    while len(parts) > 2:  # drop the last part: us-ny-nyc -> us-ny
        parts = parts[:-1]
        layers.append("-".join(parts))
    if "federal" not in layers:
        layers.append("federal")
    return layers


SEARCH_SQL = """
SELECT id, embedding <=> %(q)s AS distance, jurisdiction, source, section, heading,
       page_start, page_end, url, content
FROM chunks
WHERE %(layers)s::text[] IS NULL OR jurisdiction = ANY(%(layers)s::text[])
ORDER BY embedding <=> %(q)s
LIMIT %(k)s
"""


# HNSW is approximate: it explores only ef_search candidates per query. pgvector's default
# of 40 skipped ~4.5% of the true top-10 chunks in the eval (and which ones changed with each
# index rebuild). 200 matched exact search on all 53 eval questions and still takes ms.
HNSW_EF_SEARCH = 200


def vector_search(query: str, k: int = 5, jurisdiction: str | None = None) -> list[SearchHit]:
    """The k chunks closest in meaning to `query`, nearest first."""
    vector = np.array(embed_query(query))
    with connect(vectors=True) as conn:
        conn.execute(f"SET hnsw.ef_search = {HNSW_EF_SEARCH}")
        rows = conn.execute(
            SEARCH_SQL, {"q": vector, "layers": jurisdictions_for(jurisdiction), "k": k}
        ).fetchall()
    return [SearchHit(*row) for row in rows]


def hybrid_search(query: str, k: int = 5, jurisdiction: str | None = None) -> list[SearchHit]:
    """Postgres full-text + vector, merged with reciprocal rank fusion."""
    raise NotImplementedError("Weeks 2 to 3")


def rerank(query: str, hits: list[SearchHit], top_n: int = 5) -> list[SearchHit]:
    """Cross-encoder rerank, e.g. BAAI/bge-reranker-base."""
    raise NotImplementedError("Weeks 2 to 3")


if __name__ == "__main__":
    import sys

    question = " ".join(sys.argv[1:]) or "At what temperature must cold food be held?"
    for hit in vector_search(question, jurisdiction="us-ny-nyc"):
        pages = f" p{hit.page_start}" if hit.page_start else ""
        print(f"{hit.distance:.3f}  {hit.source} {hit.section or ''}{pages}  {hit.url}")
