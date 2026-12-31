"""Embed every chunk with another model into its own table, to compare embedding models.

    python scripts/embed_alt.py BAAI/bge-base-en-v1.5      # -> table chunk_vectors_bge_base

The app's own index (chunks.embedding, bge-small) is not touched. Each model gets a table
`chunk_vectors_<name>` (chunk id + vector) with an HNSW cosine index, like chunks. The text
embedded is chunks.content, exactly what the app's index embedded. Prints time, peak memory
and table size. Compare with `python scripts/compare_embeddings.py`.
"""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import psutil  # noqa: E402
from pgvector.psycopg import register_vector  # noqa: E402

from app.db import connect  # noqa: E402

BATCH = 64


def table_for(model: str) -> str:
    short = re.sub(r"[^a-z0-9]+", "_", model.split("/")[-1].lower().replace("-en-v1.5", ""))
    return f"chunk_vectors_{short}"


def main() -> None:
    from sentence_transformers import SentenceTransformer

    model_name = sys.argv[1]
    table = table_for(model_name)
    process = psutil.Process()
    t0 = time.perf_counter()
    model = SentenceTransformer(model_name)
    dim = model.get_sentence_embedding_dimension()
    print(f"{model_name}: {dim} dims, loaded in {time.perf_counter() - t0:.0f}s")

    with connect(autocommit=True) as conn:
        register_vector(conn)
        rows = conn.execute("SELECT id, content FROM chunks ORDER BY id").fetchall()
        conn.execute(f"DROP TABLE IF EXISTS {table}")
        conn.execute(
            f"CREATE TABLE {table} (id integer PRIMARY KEY REFERENCES chunks(id) "
            f"ON DELETE CASCADE, embedding vector({dim}) NOT NULL)"
        )
        peak = process.memory_info().rss
        t1 = time.perf_counter()
        for start in range(0, len(rows), BATCH):
            batch = rows[start : start + BATCH]
            vectors = model.encode([c for _, c in batch], normalize_embeddings=True)
            with conn.cursor() as cur:
                cur.executemany(
                    f"INSERT INTO {table} (id, embedding) VALUES (%s, %s)",
                    [(i, np.asarray(v)) for (i, _), v in zip(batch, vectors, strict=True)],
                )
            peak = max(peak, process.memory_info().rss)
        embed_s = time.perf_counter() - t1
        t2 = time.perf_counter()
        conn.execute(
            f"CREATE INDEX {table}_hnsw ON {table} USING hnsw (embedding vector_cosine_ops)"
        )
        index_s = time.perf_counter() - t2
        size = conn.execute(f"SELECT pg_size_pretty(pg_total_relation_size('{table}'))").fetchone()
    print(
        f"{len(rows)} chunks embedded in {embed_s:.0f}s "
        f"({embed_s / len(rows) * 1000:.0f} ms/chunk), "
        f"HNSW index {index_s:.0f}s, table {table} {size[0]}, peak memory {peak / 1e9:.1f} GB"
    )


if __name__ == "__main__":
    main()
