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

import logging
import math
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from app.db import connect
from rag import tracing
from rag.embeddings import embed_query

logger = logging.getLogger(__name__)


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


# The name of each city the app covers, and the words in a question that already name it.
# Keep in step with ui/cities.py (the picker), which cannot import this package.
CITY_NAMES = {"us-ny-nyc": "New York City"}
CITY_ALIASES = {
    "us-ny-nyc": (
        "new york city", "new york", "nyc", "manhattan", "brooklyn", "queens", "bronx",
        "staten island",
    ),
}  # fmt: skip


def search_text(question: str, jurisdiction: str | None) -> str:
    """The question with its city added, when the question does not name it.

    Used by answer_search for its one extra source (see there). The answer prompt still gets
    the question exactly as typed.
    """
    name = CITY_NAMES.get(jurisdiction or "")
    if name is None:
        return question
    lowered = question.lower()
    aliases = CITY_ALIASES.get(jurisdiction or "", ())
    if any(re.search(rf"(?<!\w){re.escape(a)}(?!\w)", lowered) for a in aliases):
        return question
    return re.sub(r"[?.\s]*$", "", question) + f" in {name}?"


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


# --- Rules, not commentary ----------------------------------------------------------------
#
# The FDA Food Code repeats most section numbers in its annexes: "Annex 3 3-201.11" explains
# why rule 3-201.11 exists (public health reasons) but does not state the rule. Annex text is
# written in plainer words, so it often ranks above the rule a question needs (eval/RESULTS.md,
# "Free analysis"). So a chunk from "Annex N X" is swapped for the rule X itself, from the same
# document, when that section exists; annex parts with no matching rule (Annex 5, Annex 7
# Guide 3-B items) are kept. Chunk level, before expand_to_sections.

ANNEX_SECTION = re.compile(r"^Annex \d+ (.+)$")

# The first chunk of a named section in the same document as chunk `id` (also used below).
RULE_FIRST_CHUNK_SQL = """
SELECT id, jurisdiction, source, section, heading, page_start, page_end, url, content
FROM chunks
WHERE document_id = (SELECT document_id FROM chunks WHERE id = %(id)s)
  AND section = %(section)s
ORDER BY chunk_index
LIMIT 1
"""


def rules_not_commentary(hits: list[SearchHit]) -> list[SearchHit]:
    """`hits` with each annex chunk replaced by the first chunk of the rule it discusses."""
    out: list[SearchHit] = []
    with connect() as conn:
        for hit in hits:
            match = ANNEX_SECTION.match(hit.section or "")
            row = (
                conn.execute(
                    RULE_FIRST_CHUNK_SQL, {"id": hit.id, "section": match.group(1)}
                ).fetchone()
                if match
                else None
            )
            out.append(SearchHit(row[0], hit.distance, *row[1:]) if row else hit)
    return out


def section_search(query: str, k: int = 5, jurisdiction: str | None = None) -> list[SearchHit]:
    """Vector search for chunks (rules in place of annex commentary), then hand over the
    sections they belong to."""
    hits = rules_not_commentary(vector_search(query, k=k, jurisdiction=jurisdiction))
    return expand_to_sections(hits)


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


# How many extra sources the search with the city named may add (see answer_search).
CITY_EXTRA = 1


def answer_search(
    question: str,
    k: int = 5,
    jurisdiction: str | None = None,
    retriever: str | None = None,
    city: bool = True,
) -> list[SearchHit]:
    """The sources an answer is built on: the search for the question as typed, plus the
    best new section from a second search with the city named.

    The jurisdiction filter keeps other cities out, but it does not move the city's or its
    state's rules up the ranking. "How long must I keep payroll records?" ranks federal
    29 CFR 516 first and the stricter NY rule (12 NYCRR 146-2.1) 14th; with "in New York
    City" added it ranks 1st. Searching only with the city added pushes federal and FDA
    sources out for other questions (hit@5 0.85 -> 0.75), so the search as typed keeps its
    k results and the city search adds CITY_EXTRA section(s) it did not already find, after
    them. Nothing is added when the question already names its city, or `city` is False.
    With a section retriever, sections the sent text refers to are added last
    (with_references). RETRIEVER=several-section runs several searches instead (see
    several_search below), and this search if writing them fails.
    The app, the eval, the judge and `python -m rag.chain` all come through here.
    """
    from app.config import get_settings

    name = retriever or get_settings().retriever
    if name == SEVERAL:
        sources = several_or_fallback(question, jurisdiction)
        if sources is not None:
            return sources
        name = SEVERAL_FALLBACK
    hits = search(question, k=k, jurisdiction=jurisdiction, retriever=name)
    query = search_text(question, jurisdiction)
    sections = name.endswith("section")
    if not city or query == question:
        return with_references(hits) if sections else hits
    seen = {(h.source, h.section) for h in hits}
    extra: list[SearchHit] = []
    city_hits = vector_search(query, k=10, jurisdiction=jurisdiction)
    if sections:
        city_hits = rules_not_commentary(city_hits)
    for hit in city_hits:
        if (hit.source, hit.section) not in seen:
            seen.add((hit.source, hit.section))
            extra.append(hit)
        if len(extra) == CITY_EXTRA:
            break
    if sections:  # same shape as the other sources: the whole section; then references
        return with_references(hits + expand_to_sections(extra))
    return hits + extra


# --- Following references -----------------------------------------------------------------
#
# Rules point at each other: ADA 208.1 says parking spaces must comply with "Table 208.2",
# which holds the numbers; the NYC Health Code says "as required by §81.09". Search finds the
# pointing section but often not the one pointed at. So after the search, any section named
# in the sent text ("Table 208.2", "§81.09", "Section 5-04", "in accordance with 3-501.16", and
# the Food Code's paragraph signs "¶ 3-501.17(A)", "Subparagraph 3-501.19(B)")
# that exists in the same document is sent as well, in the order they appear, at most
# MAX_REFERENCES of them.

MAX_REFERENCES = 2
REFERENCE = re.compile(
    r"(?:Table|§§?|¶¶?|Subparagraph|Section|section|in accordance with|under|see)\s*"
    r"((?:\d+-)?\d+(?:[.-]\d+)+)"
)


def with_references(sources: list[SearchHit]) -> list[SearchHit]:
    """`sources` plus up to MAX_REFERENCES sections that their text names (see above)."""
    seen = {(s.source, s.section) for s in sources}
    found: list[SearchHit] = []
    with connect() as conn:
        for source in sources:
            for ref in REFERENCE.findall(source.content):
                if len(found) == MAX_REFERENCES:
                    break
                if (source.source, ref) in seen:
                    continue
                params = {"id": source.id, "section": ref}
                row = conn.execute(RULE_FIRST_CHUNK_SQL, params).fetchone()
                if row:
                    seen.add((source.source, ref))
                    found.append(SearchHit(row[0], 1.0, *row[1:]))
    return sources + expand_to_sections(found) if found else sources


# --- Several searches ("several-section", the default since 2026-12-30) ---------------------
#
# One search for the question as typed often finds one of the rules it needs and misses the
# others: "Can I pay a new employee less during training?" needs the training rule and the
# minimum wage. So the small model writes 3 or 4 searches, one per rule or aspect
# (rag/prompts.py SEARCH_SYSTEM), and each of them and the question is a plain vector search
# for SEARCH_DEPTH chunks. Sections are ranked by reciprocal rank fusion: a section scores
# 1 / (RRF_K + its rank) in each search's list of sections and the scores are added, so a
# section that several searches find rises. The top SEVERAL_SECTIONS sections are sent, each
# with the chunk every search ranked best in it (not only the single best over all searches:
# keeping one lost the paragraph that answered the question, eval/RESULTS.md "Fixing how the
# token limit cuts sections"). Then, as in answer_search, one section from a search with the
# city named, and the sections the text refers to.
# Graded on 2026-12-30 (eval/RESULTS.md): correctness 0.845 -> 0.945 on the 55 covered
# questions of the first two sets, about 16,000 input tokens per answer instead of 10,000.
# If writing the searches fails, answer_search falls back to SEVERAL_FALLBACK, so a question
# never fails because of this step.

SEVERAL = "several-section"
SEVERAL_FALLBACK = "vector-section"
SEARCH_DEPTH = 20
RRF_K = 60
SEVERAL_SECTIONS = 8
MAX_SEARCHES = 4
# The prompt asks for no section numbers; any that slip through are removed, because a bare
# number pulls in chunks that merely mention it.
SECTION_NUMBER = re.compile(
    r"\b\d+\s*CFR\s*(?:Part\s*)?[\d.]+\b|\b[Ss]ection\s+\d+\([a-z]\)|§+\s*[\d.()-]+"
)


def clean_search(text: str) -> str:
    return re.sub(r"\s+", " ", SECTION_NUMBER.sub("", text)).strip()


def write_searches(question: str) -> list[str]:
    """The small model's searches for `question` (at most MAX_SEARCHES, cleaned)."""
    from pydantic import BaseModel, Field

    from app.config import get_settings
    from rag.llm import get_llm_client
    from rag.prompts import SEARCH_SYSTEM

    class Searches(BaseModel):
        searches: list[str] = Field(description="3 or 4 short search queries")

    model = get_settings().llm_model_small
    with tracing.observe(
        "write-searches", as_type="generation", model=model, input=question
    ) as obs:
        reply = get_llm_client().complete_json(
            SEARCH_SYSTEM, question, Searches, model=model, effort="low"
        )
        searches = [c for c in (clean_search(x) for x in reply.parsed.searches) if c]
        obs.update(
            output=searches[:MAX_SEARCHES],
            model=reply.model,
            usage_details={"input": reply.input_tokens, "output": reply.output_tokens},
        )
    return searches[:MAX_SEARCHES]


def several_search(
    question: str, searches: list[str], jurisdiction: str | None = None
) -> list[SearchHit]:
    """Sources from the question plus `searches` (see above)."""
    scores: dict[tuple, float] = {}
    chunks: dict[tuple, dict[int, SearchHit]] = {}
    for query in [question, *searches]:
        hits = rules_not_commentary(vector_search(query, k=SEARCH_DEPTH, jurisdiction=jurisdiction))
        seen: set[tuple] = set()
        for hit in hits:
            key = (hit.source, hit.section)
            if key in seen:
                continue
            seen.add(key)  # this search's best chunk of the section
            got = chunks.setdefault(key, {})
            if hit.id not in got or hit.distance < got[hit.id].distance:
                got[hit.id] = hit
            scores[key] = scores.get(key, 0.0) + 1 / (RRF_K + len(seen))
    top = sorted(scores, key=lambda key: -scores[key])[:SEVERAL_SECTIONS]
    picked = [h for key in top for h in sorted(chunks[key].values(), key=lambda h: h.distance)]
    sources = expand_to_sections(picked)
    query = search_text(question, jurisdiction)
    if query != question:
        have = {(h.source, h.section) for h in sources}
        for hit in rules_not_commentary(vector_search(query, k=10, jurisdiction=jurisdiction)):
            if (hit.source, hit.section) not in have:
                sources = sources + expand_to_sections([hit])
                break
    return with_references(sources)


def several_or_fallback(question: str, jurisdiction: str | None = None) -> list[SearchHit] | None:
    """several_search, or None when the searches could not be written (caller falls back)."""
    try:
        searches = write_searches(question)
    except Exception as exc:  # any provider or parsing error: answer with the single search
        logger.warning("writing searches failed, using %s: %s", SEVERAL_FALLBACK, exc)
        with tracing.observe(
            "several-searches-fallback", input=question, metadata={"error": str(exc)}
        ):
            pass
        return None
    if not searches:
        return None
    return several_search(question, searches, jurisdiction)


if __name__ == "__main__":
    import sys

    question = " ".join(sys.argv[1:]) or "At what temperature must cold food be held?"
    for hit in answer_search(question, jurisdiction="us-ny-nyc"):
        pages = f" p{hit.page_start}" if hit.page_start else ""
        print(f"{hit.distance:.3f}  {hit.source} {hit.section or ''}{pages}  {hit.url}")
