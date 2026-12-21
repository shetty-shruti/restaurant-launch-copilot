"""Check the `chunks` table after `python -m ingest.index`.

    python scripts/check_index.py                       # health checks + sample searches
    python scripts/check_index.py "can I keep tips?"    # search for your own question

1. Health checks: chunks per document, token counts within bge-small's 512 limit, every
   row has a vector, no empty text.
2. Sample searches: embed a question, find the 5 nearest chunks with pgvector, and print
   where they came from. If the right section comes back, retrieval works end to end.

The search is the same SQL the app will use (rag/retrieval.py, next step):

    SELECT ... FROM chunks
    WHERE jurisdiction = ANY(%s)               -- the city + its state + federal
    ORDER BY embedding <=> %s                  -- <=> = cosine distance (0 = same direction)
    LIMIT 5
"""

import sys

import numpy as np
from pgvector.psycopg import register_vector

from ingest.db import connect
from rag.embeddings import embed_query

# (question, a section we expect in the top 5)
SAMPLES = [
    ("At what temperature must cold food be held in NYC?", "81.09"),
    ("Can my employer take part of my tips?", "531.52"),
    ("What letter grade do I get with 12 points on an inspection?", "23-03"),
    # Known baseline miss: the rule says "dining surfaces", not "tables". Vector search
    # alone does not bridge the vocabulary; query rewriting / hybrid search (weeks 2-3)
    # should. Keep it here so you can watch it start passing.
    ("How many accessible tables does a restaurant need?", "226.1"),
]
TOP_K = 5  # the week 1 plan retrieves the top 5 chunks
JURISDICTIONS = ["us-ny-nyc", "us-ny", "federal"]  # what an NYC question searches


def health(conn) -> None:
    print("Chunks per document")
    rows = conn.execute(
        """SELECT jurisdiction, source, count(*), round(avg(token_count)), max(token_count)
           FROM chunks GROUP BY 1, 2 ORDER BY 1, 2"""
    ).fetchall()
    for jur, source, n, avg, mx in rows:
        print(f"  {jur:<10} {source:<34} {n:>5} chunks  avg {avg:>3} tokens  max {mx}")
    total, over, no_vec, empty = conn.execute(
        """SELECT count(*), count(*) FILTER (WHERE token_count + 2 > 512),
                  count(*) FILTER (WHERE embedding IS NULL),
                  count(*) FILTER (WHERE length(trim(content)) = 0) FROM chunks"""
    ).fetchone()
    print(
        f"\n  total {total:,} chunks | over 512 tokens: {over} | no vector: {no_vec} "
        f"| empty: {empty}"
    )
    print("  " + ("OK" if total and not (over or no_vec or empty) else "PROBLEM: see above"))


def search(conn, question: str, k: int = TOP_K) -> list[tuple]:
    vector = np.array(embed_query(question))
    return conn.execute(
        """SELECT source, section, page_start, page_end, round((embedding <=> %s)::numeric, 3),
                  left(regexp_replace(content, '\\s+', ' ', 'g'), 110)
           FROM chunks WHERE jurisdiction = ANY(%s)
           ORDER BY embedding <=> %s LIMIT %s""",
        (vector, JURISDICTIONS, vector, k),
    ).fetchall()


def show(conn, question: str, expected: str | None = None) -> bool:
    hits = search(conn, question)
    found = expected is None or any(expected == (h[1] or "") for h in hits)
    mark = "" if expected is None else ("  PASS" if found else f"  MISS (expected {expected})")
    print(f"\nQ: {question}{mark}")
    for source, section, p1, p2, dist, text in hits:
        pages = f" p{p1}" + (f"-{p2}" if p2 != p1 else "") if p1 else ""
        print(f"  {dist}  {source} {section or ''}{pages}\n         {text}...")
    return found


def main() -> None:
    with connect() as conn:
        register_vector(conn)
        if len(sys.argv) > 1:
            show(conn, " ".join(sys.argv[1:]))
            return
        health(conn)
        passed = sum(show(conn, q, expected) for q, expected in SAMPLES)
        print(f"\n{passed}/{len(SAMPLES)} sample questions found their expected section")


if __name__ == "__main__":
    main()
