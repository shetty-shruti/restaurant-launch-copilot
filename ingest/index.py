"""Steps 3 and 4 of RAG ingestion: chunk the parsed sections, embed them, store them.

    python -m ingest.index                          # every document
    python -m ingest.index --only "29 CFR 531"      # one document

Input:  data/processed/{jurisdiction}/{file}.jsonl   (written by ingest.parse)
Output: rows in the `chunks` table, one per chunk, each with its 384-number vector.

For each document:

1. Chunk: split every section into ~450-token windows with ~50 tokens of overlap
   (rag/chunking.py). A chunk never crosses a section boundary, so it has exactly one
   section id to cite, and it keeps the PDF pages it came from.
2. Embed: run every chunk's text through bge-small-en-v1.5 (rag/embeddings.py). The model
   turns text into 384 numbers such that texts with similar meaning get vectors that point
   in similar directions. Vectors are normalised to length 1, so the cosine similarity of
   two chunks is just their dot product.
3. Store: replace the document's rows in `chunks` (delete, then insert) inside one
   transaction, so a re-run never leaves a document half indexed or indexed twice. Rows
   of older versions of the same document are removed too, so search only sees the latest.

Postgres then indexes the vectors with HNSW (see db/init.sql), an approximate
nearest-neighbour index that finds the closest vectors without comparing against every row.
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

import numpy as np
from pgvector.psycopg import register_vector

from ingest.db import connect
from ingest.parse import latest_documents, processed_path
from rag.chunking import MODEL_MAX_TOKENS, Chunk, chunk_section
from rag.embeddings import embed_texts

INSERT = """
INSERT INTO chunks (document_id, chunk_index, jurisdiction, source, section, heading,
                    page_start, page_end, url, content, token_count, embedding)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
"""


def chunk_document(doc: dict[str, Any]) -> list[Chunk]:
    path = processed_path(doc)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `python -m ingest.parse` first")
    chunks: list[Chunk] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            section = json.loads(line)
            chunks.extend(chunk_section(section, doc["jurisdiction"], doc["source"], doc["url"]))
    return chunks


def store(conn: Any, doc: dict[str, Any], chunks: list[Chunk], vectors: list[Any]) -> None:
    with conn.transaction():
        # This document's old rows, and any rows of older versions of it.
        conn.execute(
            "DELETE FROM chunks WHERE document_id = %s OR (jurisdiction = %s AND source = %s)",
            (doc["id"], doc["jurisdiction"], doc["source"]),
        )
        with conn.cursor() as cur:
            cur.executemany(
                INSERT,
                [
                    (
                        doc["id"], i, c.jurisdiction, c.source, c.section, c.heading,
                        c.page_start, c.page_end, c.url, c.text, c.token_count, np.array(v),
                    )
                    for i, (c, v) in enumerate(zip(chunks, vectors, strict=True))
                ],
            )  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description="Chunk, embed and store parsed documents")
    parser.add_argument("--only", help="just the document with this source name")
    args = parser.parse_args()

    docs = latest_documents(args.only)
    total_chunks, t_start = 0, time.perf_counter()
    with connect(autocommit=True) as conn:
        register_vector(conn)  # lets psycopg send numpy arrays as `vector` values
        for doc in docs:
            t0 = time.perf_counter()
            chunks = chunk_document(doc)
            too_long = sum(1 for c in chunks if c.token_count + 2 > MODEL_MAX_TOKENS)
            vectors = embed_texts([c.text for c in chunks])
            store(conn, doc, chunks, vectors)
            total_chunks += len(chunks)
            tokens = [c.token_count for c in chunks]
            print(
                f"{doc['source']:<34} {len(chunks):>5} chunks, tokens avg {np.mean(tokens):>4.0f} "
                f"max {max(tokens):>3}  ({time.perf_counter() - t0:.0f}s)"
                + (f"  WARNING: {too_long} over {MODEL_MAX_TOKENS} tokens" if too_long else "")
            )
    print(f"\n{total_chunks:,} chunks stored in {time.perf_counter() - t_start:.0f}s")


if __name__ == "__main__":
    main()
