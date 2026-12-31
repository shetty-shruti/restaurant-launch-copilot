# mypy: ignore-errors
# (one-off eval experiment script, not part of the app; not type-checked)
"""Search-only comparison of embedding models on both question sets (no API calls).

    python scripts/compare_embeddings.py                       # bge-small (the app) only
    python scripts/compare_embeddings.py BAAI/bge-base-en-v1.5 # also the model in its table

Runs the app's real answer_search (vector-section, fixes A and B, city section) with
vector_search pointed at another model's table (scripts/embed_alt.py). bge models use the
same query prefix and cosine distance on normalized vectors, so only the model and the
table change. The bge-base table used on 2026-12-29 was dropped afterwards; re-create it
with scripts/embed_alt.py first. Reports, per set: gold section sent for any / all gold,
recall of gold sections among the sources sent, and search time per question; then the
per-question changes.
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from embed_alt import table_for  # noqa: E402

import rag.retrieval as retrieval  # noqa: E402
from app.db import connect  # noqa: E402
from eval.run_eval import load_dataset  # noqa: E402
from rag.embeddings import BGE_QUERY_PREFIX, embed_query  # noqa: E402

EVAL = Path(__file__).resolve().parents[1] / "eval"
SETS = {"54": EVAL / "dataset.jsonl", "holdout": EVAL / "holdout.jsonl"}
APP_VECTOR_SEARCH = retrieval.vector_search


def alt_vector_search(model_name: str):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    table = table_for(model_name)
    sql = f"""
    SELECT c.id, v.embedding <=> %(q)s AS distance, c.jurisdiction, c.source, c.section,
           c.heading, c.page_start, c.page_end, c.url, c.content
    FROM {table} v JOIN chunks c USING (id)
    WHERE %(layers)s::text[] IS NULL OR c.jurisdiction = ANY(%(layers)s::text[])
    ORDER BY v.embedding <=> %(q)s
    LIMIT %(k)s
    """

    def search(query: str, k: int = 5, jurisdiction: str | None = None):
        vector = model.encode([BGE_QUERY_PREFIX + query], normalize_embeddings=True)[0]
        with connect(vectors=True) as conn:
            conn.execute(f"SET hnsw.ef_search = {retrieval.HNSW_EF_SEARCH}")
            rows = conn.execute(
                sql,
                {
                    "q": np.asarray(vector),
                    "layers": retrieval.jurisdictions_for(jurisdiction),
                    "k": k,
                },
            ).fetchall()
        return [retrieval.SearchHit(*row) for row in rows]

    search("warm up")
    return search


def run(label: str) -> dict:
    out = {}
    for name, path in SETS.items():
        rows = []
        for q in load_dataset(path):
            t0 = time.perf_counter()
            hits = retrieval.answer_search(
                q.question, k=5, jurisdiction=q.jurisdiction, retriever="vector-section"
            )
            ms = (time.perf_counter() - t0) * 1000
            sent = {(h.source, h.section) for h in hits}
            gold = [(g.source, g.section) for g in q.gold]
            found = [
                g for g in gold if g in sent or (g[1] is None and any(s == g[0] for s, _ in sent))
            ]
            rows.append(
                {
                    "id": q.id,
                    "gold": len(gold),
                    "found": len(found),
                    "ms": ms,
                    "missing": [f"{s} {sec}" for s, sec in gold if (s, sec) not in found],
                    "sent": sorted(f"{s} {sec}" for s, sec in sent),
                }
            )
        ans = [r for r in rows if r["gold"]]
        print(
            f"{label:24} {name:8} any {sum(r['found'] > 0 for r in ans)}/{len(ans)}  "
            f"all {sum(r['found'] == r['gold'] for r in ans)}/{len(ans)}  "
            f"recall {statistics.mean(r['found'] / r['gold'] for r in ans):.2f}  "
            f"search {statistics.median(r['ms'] for r in rows[1:]):.0f} ms/question (median)"
        )
        out[name] = rows
    return out


def main() -> None:
    embed_query("warm up")
    results = {"bge-small (app)": run("bge-small (app)")}
    for model_name in sys.argv[1:]:
        retrieval.vector_search = alt_vector_search(model_name)
        results[model_name] = run(model_name)
        retrieval.vector_search = APP_VECTOR_SEARCH
    base = results["bge-small (app)"]
    for model_name in sys.argv[1:]:
        print(f"\nChanges, bge-small -> {model_name} (gold sections sent):")
        for name in SETS:
            for b, a in zip(base[name], results[model_name][name], strict=True):
                if b["gold"] and b["found"] != a["found"]:
                    print(
                        f"  {a['id']} {b['found']} -> {a['found']} of {a['gold']}  "
                        f"missing now {a['missing']}"
                    )
    out = Path(sys.argv[0]).resolve().parents[1] / "eval" / "runs" / "embedding_comparison.json"
    out.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
