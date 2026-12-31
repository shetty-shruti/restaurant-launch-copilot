"""Eval harness, step 1: retrieval metrics (weeks 2 to 3).

    python -m eval.run_eval                        # baseline: vector search, saves a run
    python -m eval.run_eval --label "hybrid"       # name the run after the experiment
    python -m eval.run_eval --show q033            # print what came back for one question
    python -m eval.run_eval --no-city              # sources sent without the city section

The ranked metrics (hit@k, MRR) score the search for the question as typed. The app then
adds one more section, found by a second search with the city named (rag/retrieval.py
answer_search). hit@sent scores exactly what the app sends the model: the top 5 plus that
section; --no-city leaves the extra section out, for comparison.

What it measures
----------------
Retrieval is scored on its own, before any LLM is involved, because a wrong answer has
two possible causes: the right text never reached the model (retrieval), or it did and the
model misused it (generation). Fix retrieval first: the model can't cite what it never saw.

Each question in eval/dataset.jsonl lists its "gold" sections, e.g. NYC Health Code 81.09.
A retrieved chunk is *relevant* if it comes from a gold section (any chunk of that section
counts, since long sections are split into several chunks).

  hit@k        1 if at least one relevant chunk is in the top k, else 0. Averaged over the
               questions this is the "hit rate" (also called recall@k when each question has
               a single gold section). The headline number: did the answer reach the model?
  MRR          mean reciprocal rank: 1 / rank of the first relevant chunk (1.0 at rank 1,
               0.5 at rank 2, 0.33 at rank 3 ...; 0 if none in the top k). Rewards putting the
               right chunk FIRST, which matters because models lean on the top sources.
  recall@5     share of a question's gold sections found in the top 5. Differs from hit@5
               when a question needs two sections (city rule AND federal rule).
  unique@5     distinct sections among the top 5 chunks. Low = overlapping windows of one
               section crowd out other sources (a known week 1 problem).
  hit@sent     1 if a gold section is among the sources the app sends the model (the top 5
               plus the city section, see above), else 0.
  annex_hit@5  like hit@5, but a Food Code "Annex 3 3-501.16" chunk also counts for gold
               "3-501.16". Annex 3 explains the public health reasons for a section rather
               than stating the rule, so the strict metrics don't count it; the gap between
               the two shows how often annex text crowds out the rule itself.

"Not covered" questions have no gold sections, so hit rate does not apply. For them the
run records how close the nearest chunk was (top-1 cosine distance): if not-covered
questions sit clearly further away than answerable ones, a distance threshold could flag
"probably not in the documents" before the LLM is even called.

Each run is saved to eval/runs/<timestamp>_<label>.json with its config, so experiments
(hybrid search, reranking, other chunk sizes) can be compared later.

Generation metrics (faithfulness, correctness, citation accuracy) come in step 2.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from app.config import get_settings
from app.db import connect
from rag.chunking import CHUNK_TOKENS, OVERLAP_TOKENS
from rag.embeddings import embed_query
from rag.retrieval import (
    RETRIEVERS as APP_RETRIEVERS,
)
from rag.retrieval import (
    SEARCH_SQL,
    SearchHit,
    answer_search,
    hybrid_search,
    jurisdictions_for,
    keyword_search,
    rerank_search,
    section_search,
    vector_search,
)

EVAL_DIR = Path(__file__).parent
DATASET = EVAL_DIR / "dataset.jsonl"
RUNS_DIR = EVAL_DIR / "runs"
K_VALUES = (1, 3, 5, 10)
FETCH_K = max(K_VALUES)  # retrieve 10, score the prefixes 1, 3, 5, 10
ANSWER_K = 5  # what the chain actually sends to the model (rag/chain.py TOP_K)

ANNEX_PREFIX = re.compile(r"^Annex \d+ ")


def exact_vector_search(query: str, k: int = 5, jurisdiction: str | None = None) -> list[SearchHit]:
    """vector_search without the HNSW index: compares the question with every chunk.

    HNSW is approximate. With pgvector's default hnsw.ef_search = 40 it can skip a chunk that
    is truly among the nearest, and which chunks it skips changes whenever the index is
    rebuilt (e.g. after re-indexing a document). That noise moved hit@5 between runs on
    2026-12-22, so experiments that change chunking or embeddings should be compared with
    this exact search. With ~3k chunks a full scan still takes only milliseconds.
    """
    vector = np.array(embed_query(query))
    with connect(vectors=True) as conn:
        conn.execute("SET enable_indexscan = off")
        conn.execute("SET enable_bitmapscan = off")
        rows = conn.execute(
            SEARCH_SQL, {"q": vector, "layers": jurisdictions_for(jurisdiction), "k": k}
        ).fetchall()
    return [SearchHit(*row) for row in rows]


RETRIEVERS = {
    "vector": vector_search,  # what the app does by default (HNSW, approximate)
    "vector-exact": exact_vector_search,  # same ranking without the approximation
    "keyword": keyword_search,  # Postgres full-text only
    "hybrid": hybrid_search,  # keyword + vector, merged with RRF
    "vector-section": section_search,  # vector hits expanded to their sections
    "vector-rerank": rerank_search,  # top 30 by vector, reranked by a cross-encoder
}  # rerank gets added here when it's built


@dataclass
class Gold:
    source: str
    section: str | None  # None = unsectioned document: any chunk of it counts

    def matches(self, hit: SearchHit) -> bool:
        return hit.source == self.source and (self.section is None or hit.section == self.section)

    def matches_incl_annex(self, hit: SearchHit) -> bool:
        section = ANNEX_PREFIX.sub("", hit.section or "")
        return self.matches(hit) or (hit.source == self.source and section == self.section)

    def label(self) -> str:
        return f"{self.source} {self.section or '(whole doc)'}"


@dataclass
class Question:
    id: str
    type: str
    question: str
    expected_answer: str
    jurisdiction: str | None
    gold: list[Gold]
    tags: list[str] = field(default_factory=list)
    notes: str = ""
    # Sections that only support a point of the expected answer (e.g. FDA guidance in an
    # annex). Not counted in any metric; the perfect-search test sends them with the gold.
    optional_gold: list[Gold] = field(default_factory=list)

    @property
    def answerable(self) -> bool:
        return bool(self.gold)


def load_dataset(path: Path = DATASET) -> list[Question]:
    questions = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        row["gold"] = [Gold(**g) for g in row.get("gold", [])]
        row["optional_gold"] = [Gold(**g) for g in row.get("optional_gold", [])]
        try:
            questions.append(Question(**row))
        except TypeError as e:
            raise SystemExit(f"{path.name} line {n}: {e}") from e
    ids = [q.id for q in questions]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate question ids in the dataset")
    return questions


def check_gold_exists(questions: list[Question]) -> list[str]:
    """Gold sections that no chunk has: a typo in the dataset, or a parsing gap."""
    with connect() as conn:
        rows = conn.execute("SELECT DISTINCT source, section FROM chunks").fetchall()
    sources = {s for s, _ in rows}
    pairs = set(rows)
    problems = []
    for q in questions:
        for g in q.gold + q.optional_gold:
            ok = g.source in sources if g.section is None else (g.source, g.section) in pairs
            if not ok:
                problems.append(f"{q.id}: no chunks for gold {g.label()}")
    return problems


def first_relevant_rank(hits: list[SearchHit], gold: list[Gold]) -> int | None:
    for rank, hit in enumerate(hits, start=1):
        if any(g.matches(hit) for g in gold):
            return rank
    return None


def score(q: Question, hits: list[SearchHit]) -> dict:
    """Per-question retrieval metrics."""
    top5 = hits[:ANSWER_K]
    sections5 = [(h.source, h.section) for h in top5]
    result = {
        "unique@5": len(set(sections5)),
        "top1_distance": round(hits[0].distance, 4) if hits else None,
    }
    if not q.answerable:
        return result
    rank = first_relevant_rank(hits, q.gold)
    result["first_relevant_rank"] = rank
    for k in K_VALUES:
        result[f"hit@{k}"] = int(rank is not None and rank <= k)
    result["rr"] = 1 / rank if rank else 0.0
    found = [g for g in q.gold if any(g.matches(h) for h in top5)]
    result["recall@5"] = len(found) / len(q.gold)
    result["relevant_in_top5"] = sum(any(g.matches(h) for g in q.gold) for h in top5)
    result["annex_hit@5"] = int(any(g.matches_incl_annex(h) for g in q.gold for h in top5))
    return result


def summarise(rows: list[dict]) -> dict:
    """Averages over a group of per-question results."""
    answerable = [r for r in rows if "rr" in r]
    out: dict = {"n": len(rows), "scored": len(answerable)}
    if answerable:
        for k in K_VALUES:
            out[f"hit@{k}"] = statistics.mean(r[f"hit@{k}"] for r in answerable)
        out["MRR"] = statistics.mean(r["rr"] for r in answerable)
        out["recall@5"] = statistics.mean(r["recall@5"] for r in answerable)
        out["annex_hit@5"] = statistics.mean(r["annex_hit@5"] for r in answerable)
        sent = [r["hit@sent"] for r in answerable if "hit@sent" in r]
        if sent:
            out["hit@sent"] = statistics.mean(sent)
    out["unique@5"] = statistics.mean(r["unique@5"] for r in rows)
    distances = [r["top1_distance"] for r in rows if r["top1_distance"] is not None]
    if distances:
        out["top1_distance_median"] = statistics.median(distances)
    return out


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=EVAL_DIR
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, cwd=EVAL_DIR
        ).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "") if out.returncode == 0 else None
    except OSError:
        return None


def _hit_line(rank: int, hit: SearchHit, gold: list[Gold]) -> str:
    mark = "*" if any(g.matches(hit) for g in gold) else " "
    where = f"{hit.source} {hit.section or ''}  {hit.heading or ''}"
    return f"   {mark}{rank:>2}. {hit.distance:.3f}  {where}"


def sent_to_model(q: Question, retriever: str, city: bool = True) -> list[SearchHit] | None:
    """The sources the app sends the model for q (rag/chain.py), or None for an eval-only
    retriever such as vector-exact that the app cannot use."""
    if retriever not in APP_RETRIEVERS:
        return None
    return answer_search(
        q.question, k=ANSWER_K, jurisdiction=q.jurisdiction, retriever=retriever, city=city
    )


def show(q: Question, retriever: str) -> None:
    hits = RETRIEVERS[retriever](q.question, k=FETCH_K, jurisdiction=q.jurisdiction)
    print(f"{q.id} [{q.type}] {q.question}")
    print(f"   gold: {', '.join(g.label() for g in q.gold) or '(none: not covered)'}")
    for rank, hit in enumerate(hits, start=1):
        print(_hit_line(rank, hit, q.gold))
    print(f"   {score(q, hits)}")


def _fmt(v) -> str:
    return f"{v:.2f}" if isinstance(v, float) else str(v)


def print_report(summary: dict, by_type: dict, by_tag: dict, results: list[dict]) -> None:
    cols = [
        "n",
        "hit@1",
        "hit@3",
        "hit@5",
        "hit@10",
        "MRR",
        "hit@sent",
        "recall@5",
        "unique@5",
        "annex_hit@5",
    ]
    print("\n" + "group".ljust(36) + "".join(c.rjust(12) for c in cols))

    def row(name: str, s: dict) -> None:
        print(name.ljust(36) + "".join(_fmt(s.get(c, "-")).rjust(12) for c in cols))

    row(f"ALL ({summary.get('scored', 0)} answerable scored)", summary)
    for name, s in sorted(by_type.items()):
        row(f"  type={name}", s)
    for name, s in sorted(by_tag.items()):
        row(f"  tag={name}", s)

    misses = [r for r in results if r.get("hit@5") == 0]
    if misses:
        print("\nMisses at k=5 (gold not in the top 5):")
        for r in misses:
            rank = r["first_relevant_rank"]
            where = f"first relevant at rank {rank}" if rank else "not in top 10"
            print(f"  {r['id']}  {where}  | {r['question']}")

    ans = [r["top1_distance"] for r in results if "rr" in r]
    nc = [r["top1_distance"] for r in results if "rr" not in r]
    if ans and nc:
        print(
            "\nTop-1 distance (lower = closer):"
            f" answerable median {statistics.median(ans):.3f}"
            f" (min {min(ans):.3f}, max {max(ans):.3f})"
            f" | not covered median {statistics.median(nc):.3f}"
            f" (min {min(nc):.3f}, max {max(nc):.3f})"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--retriever", choices=sorted(RETRIEVERS), default="vector")
    parser.add_argument("--label", default="baseline", help="experiment name for the run file")
    parser.add_argument("--show", metavar="ID", help="print the retrieved chunks for one question")
    parser.add_argument("--no-save", action="store_true", help="don't write a run file")
    parser.add_argument(
        "--dataset", type=Path, default=DATASET, help="question file (e.g. eval/holdout.jsonl)"
    )
    parser.add_argument(
        "--no-city",
        action="store_true",
        help="search the question as typed, without the city the app adds (for comparison)",
    )
    args = parser.parse_args()

    questions = load_dataset(args.dataset)
    if args.show:
        matches = [q for q in questions if q.id == args.show]
        if not matches:
            raise SystemExit(f"no question {args.show}")
        show(matches[0], args.retriever)
        return

    problems = check_gold_exists(questions)
    for p in problems:
        print(f"WARNING {p}")

    search = RETRIEVERS[args.retriever]
    results = []
    for q in questions:
        started = time.perf_counter()
        hits = search(q.question, k=FETCH_K, jurisdiction=q.jurisdiction)
        latency_ms = (time.perf_counter() - started) * 1000
        sent = sent_to_model(q, args.retriever, city=not args.no_city)
        if sent is not None and q.answerable:
            extra: dict[str, Any] = {
                "hit@sent": int(any(g.matches(h) for g in q.gold for h in sent))
            }
        else:
            extra = {}
        if sent is not None:
            extra["sent"] = [f"{h.source} {h.section}" for h in sent]
        results.append(
            {
                "id": q.id,
                "type": q.type,
                "tags": q.tags,
                "question": q.question,
                "gold": [asdict(g) for g in q.gold],
                **score(q, hits),
                **extra,
                "latency_ms": round(latency_ms, 1),
                "hits": [
                    {
                        "rank": i,
                        "chunk_id": h.id,
                        "distance": round(h.distance, 4),
                        "source": h.source,
                        "section": h.section,
                        "heading": h.heading,
                        "relevant": any(g.matches(h) for g in q.gold),
                    }
                    for i, h in enumerate(hits, start=1)
                ],
            }
        )

    summary = summarise(results)
    by_type: dict[str, list] = defaultdict(list)
    by_tag: dict[str, list] = defaultdict(list)
    for r in results:
        by_type[r["type"]].append(r)
        for tag in r["tags"]:
            by_tag[tag].append(r)
    by_type_s = {k: summarise(v) for k, v in by_type.items()}
    by_tag_s = {k: summarise(v) for k, v in by_tag.items()}
    # The first query also loads the embedding model, so leave it out of latency.
    latencies = [r["latency_ms"] for r in results[1:]] or [r["latency_ms"] for r in results]
    summary["latency_ms_p50"] = round(statistics.median(latencies), 1)

    print_report(summary, by_type_s, by_tag_s, results)
    print(f"\nRetrieval latency p50: {summary['latency_ms_p50']} ms (embedding + pgvector)")

    if args.no_save:
        return
    settings = get_settings()
    run = {
        "label": args.label,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "config": {
            "retriever": args.retriever,
            "city_section": not args.no_city,
            "embedding_model": settings.embedding_model,
            "chunk_tokens": CHUNK_TOKENS,
            "overlap_tokens": OVERLAP_TOKENS,
            "fetch_k": FETCH_K,
            "answer_k": ANSWER_K,
            "dataset": args.dataset.name,
            "dataset_size": len(questions),
        },
        "warnings": problems,
        "summary": summary,
        "by_type": by_type_s,
        "by_tag": by_tag_s,
        "results": results,
    }
    RUNS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    safe = "".join(c if c.isalnum() or c in "-_" else "-" for c in args.label)
    path = RUNS_DIR / f"{stamp}_{safe}.json"
    path.write_text(json.dumps(run, indent=2), encoding="utf-8")
    print(f"Saved {path.relative_to(EVAL_DIR.parent)}")


if __name__ == "__main__":
    main()
