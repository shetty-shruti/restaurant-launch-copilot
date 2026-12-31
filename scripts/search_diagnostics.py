# mypy: ignore-errors
# (one-off eval experiment script, not part of the app; not type-checked)
"""Search diagnostics, free (no API calls): where do missed gold sections rank, and are the
basics right? Used for eval/RESULTS.md "Search diagnostics" (2026-12-29).

    python scripts/search_diagnostics.py basics   # embeddings, norms, token limit, index vs exact
    python scripts/search_diagnostics.py ranks    # exact rank of every gold section not sent
    python scripts/search_diagnostics.py sizes    # top k = 5, 10, 15, 20, vector and hybrid

All three question files count: eval/dataset.jsonl, eval/holdout.jsonl, eval/holdout2.jsonl
(h29 left out). "Exact" = cosine distance to every chunk in numpy, no HNSW.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

import rag.retrieval as r  # noqa: E402
from app.db import connect  # noqa: E402
from eval.run_eval import load_dataset  # noqa: E402
from rag.chunking import MODEL_MAX_TOKENS, count_tokens  # noqa: E402
from rag.embeddings import embed_query, embed_texts  # noqa: E402

EVAL = Path(__file__).resolve().parents[1] / "eval"
SETS = {"54": "dataset.jsonl", "holdout": "holdout.jsonl", "holdout2": "holdout2.jsonl"}
SKIP = {"h29"}
OUT = EVAL / "runs" / "search_diagnostics.json"


def questions():
    for name, f in SETS.items():
        for q in load_dataset(EVAL / f):
            if q.id not in SKIP:
                yield name, q


def all_chunks():
    with connect(vectors=True) as conn:
        rows = conn.execute(
            "SELECT id, jurisdiction, source, section, content, embedding FROM chunks ORDER BY id"
        ).fetchall()
    meta = [row[:5] for row in rows]
    matrix = np.array([row[5].to_numpy() for row in rows], dtype=np.float32)
    return meta, matrix


def basics() -> None:
    meta, matrix = all_chunks()
    norms = np.linalg.norm(matrix, axis=1)
    print(f"chunks {len(meta)}, vector norms min {norms.min():.4f} max {norms.max():.4f}")
    with connect() as conn:
        nulls = conn.execute("SELECT count(*) FROM chunks WHERE embedding IS NULL").fetchone()[0]
    print(f"chunks without an embedding: {nulls}")
    tokens = [count_tokens(m[4]) + 2 for m in meta]
    over = sum(t > MODEL_MAX_TOKENS for t in tokens)
    print(
        f"tokens per chunk incl. special: median {statistics.median(tokens):.0f}, "
        f"max {max(tokens)}, over {MODEL_MAX_TOKENS}: {over}"
    )
    # Stale embeddings: embed the stored text again and compare.
    fresh = np.array(embed_texts([m[4] for m in meta]), dtype=np.float32)
    sims = (fresh * matrix).sum(axis=1)
    print(
        f"stored vs fresh embedding cosine: min {sims.min():.4f}, "
        f"below 0.99: {int((sims < 0.99).sum())}"
    )
    # Query instruction: documents embedded without it, queries with it.
    plain = np.array(embed_texts([m[4] for m in meta[:50]]), dtype=np.float32)
    print(
        f"first 50 chunks embedded without the query prefix match stored: "
        f"{bool(np.allclose(plain, matrix[:50], atol=1e-3))}"
    )
    # HNSW + filter vs exact, per question: overlap of the top 10 chunks.
    losses = []
    for _, q in questions():
        vec = np.asarray(embed_query(q.question), dtype=np.float32)
        layers = set(r.jurisdictions_for(q.jurisdiction) or [])
        dist = 1 - matrix @ vec
        order = [i for i in np.argsort(dist) if not layers or meta[i][1] in layers][:10]
        exact = {meta[i][0] for i in order}
        hnsw = {h.id for h in r.vector_search(q.question, k=10, jurisdiction=q.jurisdiction)}
        losses.append(len(exact - hnsw))
    print(
        f"HNSW+filter vs exact top 10: questions with a difference {sum(x > 0 for x in losses)}"
        f" of {len(losses)}, chunks missing in total {sum(losses)}"
    )
    unfiltered = sum(
        1 for name, q in questions() for g in q.gold if g.source not in {m[2] for m in meta}
    )
    print(f"gold sources not in the index: {unfiltered}")


def sent(q, k=5, retriever="vector-section"):
    return r.answer_search(q.question, k=k, jurisdiction=q.jurisdiction, retriever=retriever)


def ranks() -> None:
    meta, matrix = all_chunks()
    rows = []
    for name, q in questions():
        if not q.gold:
            continue
        have = {(h.source, h.section) for h in sent(q)}
        vec = np.asarray(embed_query(q.question), dtype=np.float32)
        layers = set(r.jurisdictions_for(q.jurisdiction) or [])
        dist = 1 - matrix @ vec
        order = [i for i in np.argsort(dist) if not layers or meta[i][1] in layers]
        sections: list[tuple[str, str]] = []  # distinct sections in order of their best chunk
        for i in order:
            key = (meta[i][2], meta[i][3])
            if key not in sections:
                sections.append(key)
        for g in q.gold:
            key = (g.source, g.section)
            if key in have:
                continue
            chunk_rank = next(
                (n for n, i in enumerate(order, 1) if (meta[i][2], meta[i][3]) == key), None
            )
            sec_rank = sections.index(key) + 1 if key in sections else None
            above = [f"{s} {sec}" for s, sec in sections[:5]]
            rows.append(
                {
                    "set": name,
                    "id": q.id,
                    "gold": f"{g.source} {g.section}",
                    "chunk_rank": chunk_rank,
                    "section_rank": sec_rank,
                    "top5": above,
                }
            )
    groups = {"6-30": [], "31-100": [], ">100": [], "not in index": []}
    for row in rows:
        c = row["chunk_rank"]
        key = (
            "not in index" if c is None else "6-30" if c <= 30 else "31-100" if c <= 100 else ">100"
        )
        groups[key].append(row)
    for key, items in groups.items():
        print(f"\nchunk rank {key}: {len(items)}")
        for row in items:
            print(
                f"  {row['set']:8} {row['id']} {row['gold']:<45} chunk {row['chunk_rank']} "
                f"section {row['section_rank']}  top: {row['top5'][:3]}"
            )
    OUT.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")


def hybrid_section(query, k=5, jurisdiction=None):
    hits = r.rules_not_commentary(r.hybrid_search(query, k=k, jurisdiction=jurisdiction))
    return r.expand_to_sections(hits)


def sizes(ks=(5, 10, 15, 20), retrievers=("vector-section", "hybrid-section")) -> None:
    r.RETRIEVERS["hybrid-section"] = hybrid_section
    embed_query("warm up")
    for retriever in retrievers:
        for k in ks:
            per_set: dict[str, list] = {n: [] for n in SETS}
            for name, q in questions():
                hits = sent(q, k=k, retriever=retriever)
                have = {(h.source, h.section) for h in hits}
                gold = [(g.source, g.section) for g in q.gold]
                found = sum(g in have for g in gold)
                tokens = sum(len(h.content) for h in hits) // 4
                per_set[name].append((len(gold), found, tokens))
            parts = []
            for name, rows in per_set.items():
                ans = [x for x in rows if x[0]]
                parts.append(
                    f"{name} all {sum(f == g for g, f, _ in ans)}/{len(ans)} "
                    f"any {sum(f > 0 for g, f, _ in ans)} "
                    f"recall {statistics.mean(f / g for g, f, _ in ans):.2f} "
                    f"tok {statistics.mean(t for *_, t in rows):,.0f}"
                )
            print(f"{retriever:15} k={k:<3} " + " | ".join(parts))


def no_annex() -> None:
    """Variant: FDA Food Code annex chunks (commentary, guides, forms) left out of the search."""
    sql = r.SEARCH_SQL.replace(
        "WHERE %(layers)s::text[] IS NULL OR jurisdiction = ANY(%(layers)s::text[])",
        "WHERE (%(layers)s::text[] IS NULL OR jurisdiction = ANY(%(layers)s::text[])) "
        "AND (section IS NULL OR section NOT LIKE 'Annex %%')",
    )
    assert sql != r.SEARCH_SQL
    r.SEARCH_SQL = sql
    sizes(ks=(5, 10, 15), retrievers=("vector-section",))


def budget() -> None:
    """Variant: section token budget 9,000 -> 15,000."""
    r.TOTAL_MAX_TOKENS = 15000
    sizes(ks=(10, 15), retrievers=("vector-section", "hybrid-section"))


COMMANDS = {
    "basics": basics,
    "ranks": ranks,
    "sizes": sizes,
    "no_annex": no_annex,
    "budget": budget,
}

if __name__ == "__main__":
    COMMANDS[sys.argv[1]]()
