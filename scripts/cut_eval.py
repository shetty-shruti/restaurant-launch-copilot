# mypy: ignore-errors
# (one-off eval experiment script, not part of the app; not type-checked)
"""Does the passage that holds the needed fact survive the token limit? (free, search only)

    python scripts/cut_eval.py

Until now "a needed section was sent" counted a section as found even when the 9,000-token
limit had cut it down to a part without the fact (q032, q017 in the regression check). This
script counts passages instead:

- The needed passage of a gold section is its chunk closest in meaning to the question's
  expected answer (the whole section when it is one chunk). Picked automatically, the same
  way for every question.
- It counts as sent if the middle of that chunk's text is in the sources after cutting.

Variants (sources only, no model calls):
- today: the app's search (answer_search, RETRIEVER from .env), as graded.
- several-8: several searches with 8 sections, as graded.
- several-5: the same with 5 sections (fewer sections, same count as today).
- "+ matched first": the limit is shared out in passes instead of section by section. First
  every section's matched chunks (rank order), then their neighbours, then the first chunk,
  then the whole section (up to 3,000 tokens). So a lower-ranked section's matched part is
  kept before a higher-ranked section's neighbours. For several searches, "matched" means
  the chunk each search ranked best in that section (up to one per search), not only the
  single best one over all searches. (Every chunk any search returned was tried first: a
  long section then matches up to 20 chunks, 9,000 tokens for 21 CFR 101.11, and crowds
  out other sections.)
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from multi_search_eval import DEPTH, RRF_K, SEARCHES, chunk_search, clean  # noqa: E402

import rag.retrieval as r  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.db import connect  # noqa: E402
from eval.run_eval import RUNS_DIR, load_dataset  # noqa: E402
from rag.chain import TOP_K  # noqa: E402
from rag.embeddings import embed_query  # noqa: E402

EVAL = Path(__file__).resolve().parents[1] / "eval"
SETS = ("dataset.jsonl", "holdout.jsonl", "holdout2.jsonl")
SKIP = {"h29"}
TODAY = "vector-section"  # the app's search before several searches
GRADED = {
    "today": RUNS_DIR / "20261230-115648_judge_batch-current-regression.json",
    "several-8": RUNS_DIR / "20261230-115648_judge_batch-multi-regression.json",
}
LOCAL = ("NYC", "12 NYCRR", "NY ")
ORIGINAL_EXPAND = r.expand_to_sections

GOLD_CHUNKS_SQL = """
SELECT id, content, embedding <=> %(q)s AS distance
FROM chunks
WHERE source = %(source)s AND (%(section)s::text IS NULL OR section = %(section)s)
ORDER BY distance
"""


def norm(text: str) -> str:
    text = text.replace(r.MATCH_START, " ").replace(r.MATCH_END, " ")
    return re.sub(r"\s+", " ", text).strip()


def needed_passages(q) -> list[tuple]:
    """(gold, chunk id, probe text) for each gold section of q."""
    vector = np.array(embed_query(q.expected_answer))
    out = []
    with connect(vectors=True) as conn:
        for g in q.gold:
            rows = conn.execute(
                GOLD_CHUNKS_SQL, {"q": vector, "source": g.source, "section": g.section}
            ).fetchall()
            if not rows:
                continue
            body = norm(rows[0][1].split("\n", 1)[-1])
            # The middle of the chunk, clear of the ~50-token overlap with its neighbours.
            mid = len(body) // 2
            out.append((g, rows[0][0], body[max(0, mid - 100) : mid + 100]))
    return out


def present(probe: str, sources) -> bool:
    return any(probe in norm(s.content) for s in sources)


# --- Matched first ------------------------------------------------------------------------


def expand_matched_first(hits: list[r.SearchHit]) -> list[r.SearchHit]:
    """expand_to_sections, with the limit shared out level by level across sections."""
    groups: dict[tuple, list[r.SearchHit]] = {}
    for hit in hits:
        groups.setdefault((hit.source, hit.section), []).append(hit)
    secs = []
    with connect() as conn:
        for group in groups.values():
            best = group[0]
            rows = conn.execute(
                r.SECTION_CHUNKS_SQL, {"id": best.id, "section": best.section}
            ).fetchall()
            ids = {h.id for h in group}
            matched = sorted(i for i, row in enumerate(rows) if row[0] in ids)
            near = sorted({j for i in matched for j in (i - 1, i, i + 1) if 0 <= j < len(rows)})
            whole = list(range(len(rows)))
            levels = [matched, near, sorted({0, *near})]
            if r._tokens(rows, whole) <= r.SECTION_MAX_TOKENS:
                levels.append(whole)
            secs.append({"best": best, "rows": rows, "matched": set(matched), "levels": levels})
    budget = r.TOTAL_MAX_TOKENS
    for s in secs:  # pass 1: matched chunks, rank order; the top section always goes in
        cost = r._tokens(s["rows"], s["levels"][0])
        s["keep"] = s["levels"][0] if (cost <= budget or s is secs[0]) else None
        if s["keep"] is not None:
            budget -= cost
    for level in (1, 2, 3):  # then neighbours, first chunk, whole section
        for s in secs:
            if s["keep"] is None or level >= len(s["levels"]):
                continue
            extra = r._tokens(s["rows"], s["levels"][level]) - r._tokens(s["rows"], s["keep"])
            if extra <= budget:
                s["keep"] = s["levels"][level]
                budget -= extra
    out = []
    for s in secs:
        if s["keep"] is None:
            continue
        best, rows, keep = s["best"], s["rows"], s["keep"]
        header = best.content.split("\n", 1)[0]
        pages = [p for i in keep for p in (rows[i][2], rows[i][3]) if p is not None]
        out.append(
            r.SearchHit(
                id=best.id,
                distance=best.distance,
                jurisdiction=best.jurisdiction,
                source=best.source,
                section=best.section,
                heading=best.heading,
                page_start=min(pages) if pages else None,
                page_end=max(pages) if pages else None,
                url=best.url,
                content=f"{header}\n{r._join_chunks(rows, keep, s['matched'])}",
            )
        )
    return out


# --- Several searches, keeping every matched chunk ----------------------------------------


def several(q, n: int, all_matched: bool) -> list[r.SearchHit]:
    """multi_search_eval.multi_sources; with all_matched, every chunk any search matched."""
    queries = [q.question] + [clean(s) for s in SEARCHES[q.id]["searches"]]
    scores: dict[tuple, float] = {}
    chunks: dict[tuple, dict[int, r.SearchHit]] = {}
    for query in queries:
        hits = r.rules_not_commentary(
            chunk_search("vector")(query, k=DEPTH, jurisdiction=q.jurisdiction)
        )
        rank, seen = 0, set()
        for hit in hits:
            key = (hit.source, hit.section)
            if key in seen:
                continue
            seen.add(key)
            got = chunks.setdefault(key, {})  # this search's best chunk of the section
            if hit.id not in got or hit.distance < got[hit.id].distance:
                got[hit.id] = hit
            rank += 1
            scores[key] = scores.get(key, 0.0) + 1 / (RRF_K + rank)
    top = sorted(scores, key=lambda k: -scores[k])[:n]
    picked = []
    for key in top:
        by_distance = sorted(chunks[key].values(), key=lambda h: h.distance)
        picked += by_distance if all_matched else by_distance[:1]
    sources = r.expand_to_sections(picked)
    query = r.search_text(q.question, q.jurisdiction)
    if query != q.question:
        have = {(h.source, h.section) for h in sources}
        for hit in r.rules_not_commentary(
            r.vector_search(query, k=10, jurisdiction=q.jurisdiction)
        ):
            if (hit.source, hit.section) not in have:
                sources = sources + r.expand_to_sections([hit])
                break
    return r.with_references(sources)


def main() -> None:
    get_settings()
    questions = [
        (f, q) for f in SETS for q in load_dataset(EVAL / f) if q.gold and q.id not in SKIP
    ]

    def today(q):
        return r.answer_search(q.question, k=TOP_K, jurisdiction=q.jurisdiction, retriever=TODAY)

    variants = {
        "today": (today, False),
        "today + matched first": (today, True),
        "several-8": (lambda q: several(q, 8, False), False),
        "several-8 + each search's match": (lambda q: several(q, 8, True), False),
        "several-8 + matched first": (lambda q: several(q, 8, True), True),
        "several-5": (lambda q: several(q, 5, False), False),
        "several-5 + matched first": (lambda q: several(q, 5, True), True),
    }
    needed = {q.id: needed_passages(q) for _, q in questions}
    results: dict[str, dict] = {}
    for name, (pick, matched_first) in variants.items():
        r.expand_to_sections = expand_matched_first if matched_first else ORIGINAL_EXPAND
        per_q = {}
        for f, q in questions:
            sources = pick(q)
            sent = {(s.source, s.section) for s in sources}
            per_q[q.id] = {
                "set": f,
                "sections_sent": [
                    g.label()
                    for g, _, _ in needed[q.id]
                    if (g.source, g.section) in sent
                    or (g.section is None and g.source in {s[0] for s in sent})
                ],
                "passages_sent": [g.label() for g, _, p in needed[q.id] if present(p, sources)],
                "needed": [g.label() for g, _, _ in needed[q.id]],
                "tokens": sum(len(s.content) for s in sources) // 4,
                "sources": [[s.source, s.section, s.content] for s in sources],
            }
        results[name] = per_q
    r.expand_to_sections = ORIGINAL_EXPAND

    # Sanity: recomputed graded arms send the same text as the graded runs.
    for name, path in GRADED.items():
        graded = {x["id"]: x for x in json.loads(path.read_text("utf-8"))["results"]}
        diff = [
            qid
            for qid, x in results[name].items()
            if qid in graded
            and [norm(s[2]) for s in x["sources"]]
            != [norm(c["content"]) for c in graded[qid]["response"]["retrieved"]]
        ]
        print(f"{name}: recomputed text differs from the graded run for {diff or 'none'}")

    print()
    print(
        "variant | set | questions | all needed sections sent | all needed passages sent"
        " | passages sent / needed | tokens per question (approx)"
    )
    for name, per_q in results.items():
        for f in SETS + ("all",):
            xs = [x for x in per_q.values() if f in ("all", x["set"])]
            sec = sum(len(x["sections_sent"]) == len(x["needed"]) for x in xs)
            pas = sum(len(x["passages_sent"]) == len(x["needed"]) for x in xs)
            got = sum(len(x["passages_sent"]) for x in xs)
            tot = sum(len(x["needed"]) for x in xs)
            tok = round(sum(x["tokens"] for x in xs) / len(xs))
            print(f"{name} | {f} | {len(xs)} | {sec} | {pas} | {got}/{tot} | {tok:,}")

    print("\nSection sent but its needed passage cut:")
    for name, per_q in results.items():
        cut = [
            f"{qid} {lab}"
            for qid, x in per_q.items()
            for lab in x["sections_sent"]
            if lab not in x["passages_sent"]
        ]
        print(f"  {name}: {cut or 'none'}")

    print("\nNeeded passages lost compared with today (NYC and NY first):")
    for name, per_q in results.items():
        if name == "today":
            continue
        lost = [
            (qid, lab)
            for qid, x in per_q.items()
            for lab in results["today"][qid]["passages_sent"]
            if lab not in x["passages_sent"]
        ]
        lost.sort(key=lambda t: (not t[1].startswith(LOCAL), t[0]))
        gained = sum(
            1
            for qid, x in per_q.items()
            for lab in x["passages_sent"]
            if lab not in results["today"][qid]["passages_sent"]
        )
        print(
            f"  {name}: lost {len(lost)}, gained {gained}: "
            + "; ".join(f"{qid} {lab}" for qid, lab in lost)
        )

    out = RUNS_DIR / "cut_comparison.json"
    out.write_text(
        json.dumps(
            {
                name: {
                    qid: {k: v for k, v in x.items() if k != "sources"} for qid, x in per_q.items()
                }
                for name, per_q in results.items()
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (RUNS_DIR / "cut_sources.json").write_text(
        json.dumps(
            {n: {q: x["sources"] for q, x in p.items()} for n, p in results.items()},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
