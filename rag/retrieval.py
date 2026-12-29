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
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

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


# --- Section expansion ("vector-section") -------------------------------------------------
#
# Vector search finds the right section but often the wrong chunk of it: for "can I fry with
# partially hydrogenated oil?" it returns the §81.08 chunk about documentation (it contains
# those exact words) and misses the chunk before it, which holds the ban. The chunk is the
# unit we *search*; it doesn't have to be the unit we *show the model*. So this retriever
# searches chunks as before (same top 5, so it stays comparable with "vector"), then hands
# the model the sections those chunks came from:
#
# 1. Group the hits by section: two hits from §81.50 become one source, not two.
# 2. A section of up to SECTION_MAX_TOKENS goes in whole (98% of sections; the median is
#    ~100 tokens). A longer one (21 CFR 101.11 is ~10,500) gets its first chunk, where
#    definitions usually sit, plus each matched chunk and its neighbours, with "[...]" for
#    the parts left out.
# 3. All sources together stay under TOTAL_MAX_TOKENS. A section that doesn't fit what is
#    left shrinks to its matched chunks and their neighbours, then to the matched chunks
#    alone, and is dropped if even that doesn't fit (the top section always goes in).
# 4. Chunks overlap by ~50 tokens, so the repeated words are removed when chunks are joined.
#    The text is in reading order, and the parts search matched are marked, so the model
#    (and a person reading the trace) can see which part triggered the match.

SECTION_MAX_TOKENS = 3000
TOTAL_MAX_TOKENS = 9000
MATCH_START = "[search match]"
MATCH_END = "[end of search match]"

SECTION_CHUNKS_SQL = """
SELECT id, chunk_index, page_start, page_end, url, content, token_count
FROM chunks
WHERE document_id = (SELECT document_id FROM chunks WHERE id = %(id)s)
  AND section IS NOT DISTINCT FROM %(section)s
ORDER BY chunk_index
"""


def _strip_overlap(previous: str, current: str, max_words: int = 150) -> str:
    """`current` without the words it repeats from the end of `previous` (chunk overlap)."""
    prev_words, cur_words = previous.split(), current.split()
    for n in range(min(max_words, len(prev_words), len(cur_words)), 0, -1):
        if prev_words[-n:] == cur_words[:n]:
            return " ".join(cur_words[n:])
    return current


def _join_chunks(rows: list[tuple], keep: list[int], matched: set[int]) -> str:
    """Bodies of rows[i] for i in `keep` (sorted), overlap removed, matches marked."""
    parts: list[str] = []
    previous_i = None
    previous_body = ""
    for i in keep:
        body = re.sub(r"\s+", " ", rows[i][5].split("\n", 1)[-1]).strip()  # drop header line
        if previous_i is not None and i == previous_i + 1:
            text = _strip_overlap(previous_body, body)
        else:
            text = body
            if previous_i is not None:
                parts.append("[...]")
        if i in matched:
            text = f"{MATCH_START} {text} {MATCH_END}"
        parts.append(text)
        previous_i, previous_body = i, body
    if keep and keep[-1] < len(rows) - 1:
        parts.append("[...]")
    return "\n".join(parts)


def _tokens(rows: list[tuple], keep: list[int]) -> int:
    return sum(rows[i][6] for i in keep)


def expand_to_sections(hits: list[SearchHit]) -> list[SearchHit]:
    """Turn chunk hits into section sources (see above).

    Returns at most len(hits) sources, often fewer: hits from the same section are merged.
    """
    groups: dict[tuple[str, str | None], list[SearchHit]] = {}
    for hit in hits:  # rank order; a section's place is that of its best chunk
        groups.setdefault((hit.source, hit.section), []).append(hit)

    out: list[SearchHit] = []
    budget = TOTAL_MAX_TOKENS
    with connect() as conn:
        for group in groups.values():
            best = group[0]
            rows = conn.execute(
                SECTION_CHUNKS_SQL, {"id": best.id, "section": best.section}
            ).fetchall()
            matched = {i for i, row in enumerate(rows) if row[0] in {h.id for h in group}}
            near = sorted({j for i in matched for j in (i - 1, i, i + 1) if 0 <= j < len(rows)})
            options = [
                list(range(len(rows))),  # whole section
                sorted({0, *near}),  # first chunk + matches and their neighbours
                near,
                sorted(matched),
            ]
            keep = next(
                (
                    o
                    for o in options
                    if (o is not options[0] or _tokens(rows, o) <= SECTION_MAX_TOKENS)
                    and _tokens(rows, o) <= budget
                ),
                sorted(matched) if not out else None,  # the top section always goes in
            )
            if keep is None:
                continue
            budget -= _tokens(rows, keep)
            header = best.content.split("\n", 1)[0]
            pages = [p for i in keep for p in (rows[i][2], rows[i][3]) if p is not None]
            out.append(
                SearchHit(
                    id=best.id,
                    distance=best.distance,
                    jurisdiction=best.jurisdiction,
                    source=best.source,
                    section=best.section,
                    heading=best.heading,
                    page_start=min(pages) if pages else None,
                    page_end=max(pages) if pages else None,
                    url=best.url,
                    content=f"{header}\n{_join_chunks(rows, keep, matched)}",
                )
            )
    return out


def section_search(query: str, k: int = 5, jurisdiction: str | None = None) -> list[SearchHit]:
    """Vector search for chunks, then hand over the sections they belong to."""
    return expand_to_sections(vector_search(query, k=k, jurisdiction=jurisdiction))


# --- Reranking ("vector-rerank") ----------------------------------------------------------
#
# Vector search compares two vectors made separately: one for the question, one for the
# chunk. That is fast (one vector per chunk, computed once at indexing) but coarse: a single
# vector must squeeze in everything a chunk says. A cross-encoder reads the question and the
# chunk *together*, word against word, and outputs one relevance score. Much more accurate,
# but it has to run once per (question, chunk) pair at question time, so it can't scan all
# ~3,300 chunks. Hence two stages: vector search fetches RERANK_CANDIDATES chunks (cheap,
# high recall), the cross-encoder re-sorts them (expensive, high precision), and the top k
# go to the model. bge-reranker-base (~280M parameters) runs locally on the CPU: no API cost.
#
# `distance` stays the cosine distance from vector search; the order is the reranker's.

RERANK_MODEL = "BAAI/bge-reranker-base"
RERANK_CANDIDATES = 30


@lru_cache
def _reranker() -> Any:
    from sentence_transformers import CrossEncoder  # lazy: loading torch takes seconds

    return CrossEncoder(RERANK_MODEL, max_length=512)


def rerank(query: str, hits: list[SearchHit], top_n: int = 5) -> list[SearchHit]:
    """The top_n of `hits`, re-sorted by the cross-encoder's relevance score."""
    if not hits:
        return []
    scores = _reranker().predict([(query, h.content) for h in hits], batch_size=16)
    order = sorted(range(len(hits)), key=lambda i: -float(scores[i]))
    return [hits[i] for i in order[:top_n]]


def rerank_search(query: str, k: int = 5, jurisdiction: str | None = None) -> list[SearchHit]:
    """Vector search for RERANK_CANDIDATES chunks, reranked by the cross-encoder, top k."""
    candidates = vector_search(query, k=max(k, RERANK_CANDIDATES), jurisdiction=jurisdiction)
    return rerank(query, candidates, top_n=k)


def rerank_section_search(
    query: str, k: int = 5, jurisdiction: str | None = None
) -> list[SearchHit]:
    """Reranked chunks, then hand over the sections they belong to."""
    return expand_to_sections(rerank_search(query, k=k, jurisdiction=jurisdiction))


RETRIEVERS = {
    "vector": vector_search,
    "keyword": keyword_search,
    "hybrid": hybrid_search,
    "vector-section": section_search,
    "vector-rerank": rerank_search,
    "vector-rerank-section": rerank_section_search,
}


def search(
    query: str, k: int = 5, jurisdiction: str | None = None, retriever: str | None = None
) -> list[SearchHit]:
    """Search with the named retriever, or the one set in settings (RETRIEVER in .env)."""
    from app.config import get_settings

    name = retriever or get_settings().retriever
    if name not in RETRIEVERS:
        raise ValueError(f"unknown retriever {name!r}; choose from {sorted(RETRIEVERS)}")
    return RETRIEVERS[name](query, k=k, jurisdiction=jurisdiction)


if __name__ == "__main__":
    import sys

    question = " ".join(sys.argv[1:]) or "At what temperature must cold food be held?"
    for hit in vector_search(question, jurisdiction="us-ny-nyc"):
        pages = f" p{hit.page_start}" if hit.page_start else ""
        print(f"{hit.distance:.3f}  {hit.source} {hit.section or ''}{pages}  {hit.url}")
