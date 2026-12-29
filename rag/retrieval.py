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

import math
from dataclasses import dataclass
from functools import lru_cache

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


# --- Keyword search and hybrid search -----------------------------------------------------
#
# Keyword (full-text) search matches the words themselves. Postgres keeps a `tsv` column per
# chunk: its words, lower-cased, stemmed ("inspections" -> "inspect") and without stop words
# ("the", "of"). The question goes through the same steps, so "chickens" matches "chicken".
#
# Which words matter? A chunk that shares "chicken" with the question is far more telling than
# one that shares "food", which is in half of all chunks. So each question word gets a weight,
# its IDF (inverse document frequency): log(1 + (N - df + 0.5) / (df + 0.5)), where N is the
# number of chunks and df the number of chunks containing the word. "food" (df 1716 of 3274)
# weighs ~0.6, "chicken" (df 42) ~4.3. A chunk's score is the sum of the weights of the
# question words it contains. This is the core of BM25, the standard keyword ranking; BM25
# also rewards repeats of a word and penalises long documents, which matters little here
# because all chunks are about the same length (~450 tokens). Postgres's own ts_rank has no
# IDF, which is why a first version that used it scored worse than vector search alone.
# Strong where vectors are weak: codes and rare terms ("04L", "81.23", "trans fat"); weak on
# paraphrase ("chicken" vs "poultry", "How cold" vs "cold holding").
#
# Hybrid search runs both and merges the two rankings with reciprocal rank fusion (RRF): a
# chunk scores 1 / (RRF_K + rank) in each list it appears in, and the sums decide the order.
# RRF uses ranks, not scores, because a cosine distance and an IDF sum are on different
# scales. RRF_K = 60 (from the original RRF paper) damps the top ranks: rank 1 earns 1/61 and
# rank 10 earns 1/70, so a chunk that is fairly high in BOTH lists beats one that tops only one.

RRF_K = 60
CANDIDATES = 50  # how deep each list goes before fusing
KEYWORD_WEIGHT = 0.3  # keyword list's share in the fusion (vector = 1.0); see eval/RESULTS.md

_LAYERS = "(%(layers)s::text[] IS NULL OR jurisdiction = ANY(%(layers)s::text[]))"
_COLUMNS = "jurisdiction, source, section, heading, page_start, page_end, url, content"

# One row per question word with its weight; a chunk's score sums the words it contains.
_KEYWORD_SCORES = f"""
    SELECT c.id, sum(t.weight) AS score
    FROM chunks c
    JOIN unnest(%(terms)s::text[], %(weights)s::float8[]) AS t(term, weight)
      ON c.tsv @@ quote_literal(t.term)::tsquery
    WHERE {_LAYERS.replace("jurisdiction", "c.jurisdiction")}
    GROUP BY c.id
    ORDER BY score DESC, c.id
    LIMIT %(n)s
"""

KEYWORD_SQL = f"""
SELECT c.id, c.embedding <=> %(q)s AS distance, {_COLUMNS}
FROM ({_KEYWORD_SCORES}) kw JOIN chunks c USING (id)
ORDER BY kw.score DESC, c.id
"""

HYBRID_SQL = f"""
WITH vec AS (
    SELECT id, row_number() OVER (ORDER BY d) AS rank
    FROM (SELECT id, embedding <=> %(q)s AS d FROM chunks WHERE {_LAYERS}
          ORDER BY embedding <=> %(q)s LIMIT %(n)s) v
), kw AS (
    SELECT id, row_number() OVER (ORDER BY score DESC, id) AS rank
    FROM ({_KEYWORD_SCORES}) k
), fused AS (
    SELECT id, sum(weight / (%(rrf_k)s + rank)) AS rrf
    FROM (SELECT id, rank, 1.0 AS weight FROM vec
          UNION ALL SELECT id, rank, %(kw_weight)s AS weight FROM kw) both_lists
    GROUP BY id
)
SELECT c.id, c.embedding <=> %(q)s AS distance, {_COLUMNS}
FROM fused f JOIN chunks c USING (id)
ORDER BY f.rrf DESC, distance
LIMIT %(k)s
"""


@lru_cache
def _document_frequencies() -> tuple[int, dict[str, int]]:
    """(number of chunks, {word: chunks containing it}), read once per process.

    Re-indexing changes these, so restart the API after `make index`.
    """
    with connect() as conn:
        count = conn.execute("SELECT count(*) FROM chunks").fetchone()
        n = count[0] if count else 0
        rows = conn.execute("SELECT word, ndoc FROM ts_stat('SELECT tsv FROM chunks')").fetchall()
    return n, dict(rows)


def keyword_terms(query: str) -> tuple[list[str], list[float]]:
    """The question's words as Postgres stores them, each with its IDF weight."""
    with connect() as conn:
        row = conn.execute(
            "SELECT tsvector_to_array(to_tsvector('english', %s))", (query,)
        ).fetchone()
    n, df = _document_frequencies()
    terms = [
        t for t in (row[0] if row else []) if t in df
    ]  # a word in no chunk can't match anything
    weights = [math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5)) for t in terms]
    return terms, weights


def keyword_search(query: str, k: int = 5, jurisdiction: str | None = None) -> list[SearchHit]:
    """The k chunks that best match the question's words, rare words counting most.

    `distance` is still the cosine distance, so hits can be compared with vector search.
    """
    terms, weights = keyword_terms(query)
    vector = np.array(embed_query(query))
    params = {
        "q": vector,
        "terms": terms,
        "weights": weights,
        "layers": jurisdictions_for(jurisdiction),
        "n": k,
    }
    with connect(vectors=True) as conn:
        rows = conn.execute(KEYWORD_SQL, params).fetchall()
    return [SearchHit(*row) for row in rows]


def hybrid_search(query: str, k: int = 5, jurisdiction: str | None = None) -> list[SearchHit]:
    """Keyword + vector search, merged with reciprocal rank fusion (see above)."""
    terms, weights = keyword_terms(query)
    vector = np.array(embed_query(query))
    params = {
        "q": vector,
        "terms": terms,
        "weights": weights,
        "layers": jurisdictions_for(jurisdiction),
        "n": CANDIDATES,
        "rrf_k": RRF_K,
        "kw_weight": KEYWORD_WEIGHT,
        "k": k,
    }
    with connect(vectors=True) as conn:
        conn.execute(f"SET hnsw.ef_search = {HNSW_EF_SEARCH}")
        rows = conn.execute(HYBRID_SQL, params).fetchall()
    return [SearchHit(*row) for row in rows]


RETRIEVERS = {"vector": vector_search, "keyword": keyword_search, "hybrid": hybrid_search}


def search(
    query: str, k: int = 5, jurisdiction: str | None = None, retriever: str | None = None
) -> list[SearchHit]:
    """Search with the named retriever, or the one set in settings (RETRIEVER in .env)."""
    from app.config import get_settings

    name = retriever or get_settings().retriever
    if name not in RETRIEVERS:
        raise ValueError(f"unknown retriever {name!r}; choose from {sorted(RETRIEVERS)}")
    return RETRIEVERS[name](query, k=k, jurisdiction=jurisdiction)


def rerank(query: str, hits: list[SearchHit], top_n: int = 5) -> list[SearchHit]:
    """Cross-encoder rerank, e.g. BAAI/bge-reranker-base."""
    raise NotImplementedError("Weeks 2 to 3")


if __name__ == "__main__":
    import sys

    question = " ".join(sys.argv[1:]) or "At what temperature must cold food be held?"
    for hit in vector_search(question, jurisdiction="us-ny-nyc"):
        pages = f" p{hit.page_start}" if hit.page_start else ""
        print(f"{hit.distance:.3f}  {hit.source} {hit.section or ''}{pages}  {hit.url}")
