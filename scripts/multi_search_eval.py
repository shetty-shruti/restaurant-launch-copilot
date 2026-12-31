# mypy: ignore-errors
# (one-off eval experiment script, not part of the app; not type-checked)
"""Search-only comparison: today's default, hybrid top 10, and several searches per question.

    python scripts/multi_search_eval.py   # needs eval/runs/multi_searches.json (make_searches.py)

"Several searches": the question as typed plus the 3 or 4 searches Haiku wrote for it. Each
search returns its own ranked list (vector or hybrid, depth DEPTH, annex commentary swapped
for its rule, fix A). The lists are merged by section with reciprocal rank fusion (RRF): a
section scores 1 / (60 + rank) in every list it appears in, so a section found by several
searches rises, and the top of each list counts about the same, so one search cannot fill
all places. The best N sections are expanded (section budget TOTAL_MAX_TOKENS, 9,000 tokens),
then the city section and up to 2 references are added, as in the app (answer_search).

Section numbers the model added from memory ("21 CFR 101.61", "section 3(t)") are removed
before searching, so the test is fair. No API calls; free.
"""

from __future__ import annotations

import json
import re
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import rag.retrieval as r  # noqa: E402
from eval.run_eval import load_dataset  # noqa: E402
from rag.embeddings import embed_query  # noqa: E402

EVAL = Path(__file__).resolve().parents[1] / "eval"
SETS = {"54": "dataset.jsonl", "holdout": "holdout.jsonl", "holdout2": "holdout2.jsonl"}
SKIP = {"h29"}
SEARCHES = json.loads((EVAL / "runs" / "multi_searches.json").read_text(encoding="utf-8"))
# Stage 1 of the planned search: topics first, then up to 4 searches (make_topic_searches.py).
TOPIC_FILE = EVAL / "runs" / "topic_searches.json"
TOPIC_SEARCHES = json.loads(TOPIC_FILE.read_text(encoding="utf-8")) if TOPIC_FILE.exists() else {}
DEPTH = 20
RRF_K = 60
SECTION_NUMBER = re.compile(
    r"\b\d+\s*CFR\s*(?:Part\s*)?[\d.]+\b|\b[Ss]ection\s+\d+\([a-z]\)|§+\s*[\d.()-]+"
)


def clean(search: str) -> str:
    return re.sub(r"\s+", " ", SECTION_NUMBER.sub("", search)).strip()


def chunk_search(retriever: str):
    return r.vector_search if retriever == "vector" else r.hybrid_search


def multi_sources(q, retriever: str, n: int, searches: dict = SEARCHES) -> list[r.SearchHit]:
    queries = [q.question] + [clean(s) for s in searches[q.id]["searches"]]
    scores: dict[tuple, float] = {}
    best: dict[tuple, r.SearchHit] = {}
    for query in queries:
        hits = r.rules_not_commentary(
            chunk_search(retriever)(query, k=DEPTH, jurisdiction=q.jurisdiction)
        )
        rank = 0
        seen: set[tuple] = set()
        for hit in hits:
            key = (hit.source, hit.section)
            if key in seen:
                continue
            seen.add(key)
            rank += 1
            scores[key] = scores.get(key, 0.0) + 1 / (RRF_K + rank)
            if key not in best or hit.distance < best[key].distance:
                best[key] = hit
    top = sorted(scores, key=lambda k: -scores[k])[:n]
    sources = r.expand_to_sections([best[k] for k in top])
    # City section and references, as in answer_search.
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


def hybrid_section(query, k=5, jurisdiction=None):
    hits = r.rules_not_commentary(r.hybrid_search(query, k=k, jurisdiction=jurisdiction))
    return r.expand_to_sections(hits)


def variants():
    r.RETRIEVERS["hybrid-section"] = hybrid_section

    def app(retriever, k):
        return lambda q: r.answer_search(
            q.question, k=k, jurisdiction=q.jurisdiction, retriever=retriever
        )

    return {
        "today (vector top 5)": app("vector-section", 5),
        "vector top 10": app("vector-section", 10),
        "hybrid top 10": app("hybrid-section", 10),
        "multi vector, 5 sections": lambda q: multi_sources(q, "vector", 5),
        "multi vector, 8 sections": lambda q: multi_sources(q, "vector", 8),
        "multi hybrid, 5 sections": lambda q: multi_sources(q, "hybrid", 5),
        "multi hybrid, 8 sections": lambda q: multi_sources(q, "hybrid", 8),
        "topic vector, 5 sections": lambda q: multi_sources(q, "vector", 5, TOPIC_SEARCHES),
        "topic vector, 8 sections": lambda q: multi_sources(q, "vector", 8, TOPIC_SEARCHES),
        "topic hybrid, 8 sections": lambda q: multi_sources(q, "hybrid", 8, TOPIC_SEARCHES),
    }


def main() -> None:
    embed_query("warm up")
    results: dict = {}
    for label, fn in variants().items():
        results[label] = {}
        for name, f in SETS.items():
            rows = []
            for q in load_dataset(EVAL / f):
                if q.id in SKIP:
                    continue
                t0 = time.perf_counter()
                hits = fn(q)
                ms = (time.perf_counter() - t0) * 1000
                have = {(h.source, h.section) for h in hits}
                gold = [(g.source, g.section) for g in q.gold]
                rows.append(
                    {
                        "id": q.id,
                        "gold": len(gold),
                        "found": sum(g in have for g in gold),
                        "tokens": sum(len(h.content) for h in hits) // 4,
                        "ms": ms,
                        "sent": [f"{h.source} {h.section}" for h in hits],
                        "missing": [f"{s} {x}" for s, x in gold if (s, x) not in have],
                    }
                )
            results[label][name] = rows
            ans = [x for x in rows if x["gold"]]
            nc = [x for x in rows if not x["gold"]]
            print(
                f"{label:26} {name:8} "
                f"all {sum(x['found'] == x['gold'] for x in ans):>2}/{len(ans)} "
                f"any {sum(x['found'] > 0 for x in ans):>2} "
                f"recall {statistics.mean(x['found'] / x['gold'] for x in ans):.2f} "
                f"tok {statistics.mean(x['tokens'] for x in rows):>6,.0f} "
                f"not-covered tok {statistics.mean(x['tokens'] for x in nc):>6,.0f} "
                f"ms {statistics.median(x['ms'] for x in rows):>5.0f}"
            )
    base = results["today (vector top 5)"]
    for label in list(results)[1:]:
        print(f"\n{label} vs today, questions whose all-gold status changed:")
        for name in SETS:
            for b, a in zip(base[name], results[label][name], strict=True):
                if b["gold"] and (b["found"] == b["gold"]) != (a["found"] == a["gold"]):
                    sign = "+" if a["found"] == a["gold"] else "-"
                    print(f"  {sign} {a['id']} {b['found']}->{a['found']}/{a['gold']}")
                elif b["gold"] and b["found"] != a["found"]:
                    print(f"    {a['id']} {b['found']}->{a['found']}/{a['gold']} (partial)")
    for label in [x for x in results if x.startswith("topic")]:
        older = results[label.replace("topic", "multi")]
        print(f"\n{label} vs {label.replace('topic', 'multi')}, sections found per question:")
        for name in SETS:
            for b, a in zip(older[name], results[label][name], strict=True):
                if b["gold"] and b["found"] != a["found"]:
                    sign = "+" if a["found"] > b["found"] else "-"
                    print(f"  {sign} {a['id']} {b['found']}->{a['found']}/{a['gold']}")
    out = EVAL / "runs" / "multi_search_comparison.json"
    out.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
