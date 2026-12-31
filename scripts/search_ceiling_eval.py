# mypy: ignore-errors
# (one-off eval experiment script, not part of the app; not type-checked)
"""Does search hold correctness back? Graded runs on chosen sources, with a spending cap.

    python scripts/search_ceiling_eval.py current  # the app's search as it is (RETRIEVER in .env)
    python scripts/search_ceiling_eval.py multi    # several searches (2026-12-29 version)
    python scripts/search_ceiling_eval.py oracle   # "perfect search": only the gold sections
    python scripts/search_ceiling_eval.py rejudge eval/runs/<run>.json

    # regression check: both arms on the original 54 and the first holdout
    python scripts/search_ceiling_eval.py current --sets dataset.jsonl,holdout.jsonl --cap 2.30
    python scripts/search_ceiling_eval.py multi --sets dataset.jsonl,holdout.jsonl \
        --covered-only --cap 2.40   # its 10 should-decline answers are in the --declines run

Answers use the app's chain (rag/chain.answer: answer model and ANSWER_PROMPT from .env); only
the sources are swapped. "multi" sends what multi_search_eval.multi_sources picks (question plus
Haiku's saved searches, plain vector search, 8 sections, city section and references).
"oracle" sends each gold section whole (the same header and joined-chunk format the app uses,
with the section and total size caps lifted so no gold text is cut) and nothing else. Every
answer is graded by eval.judge with JUDGE (Haiku), so all runs compare under one judge.

Cost is tracked from the API's token counts and the run stops before CAP dollars, counted
across all runs in eval/runs/ceiling_spend.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import rag.chain as chain  # noqa: E402
import rag.llm as llm  # noqa: E402
import rag.retrieval as r  # noqa: E402
from app.db import connect  # noqa: E402
from eval import judge as j  # noqa: E402
from eval.run_eval import RUNS_DIR, load_dataset  # noqa: E402
from rag.embeddings import embed_query  # noqa: E402

DATASET = Path(__file__).resolve().parents[1] / "eval" / "holdout2.jsonl"
JUDGE = "claude-haiku-5-5"
PRICES = {"sonnet": (2.0, 10.0), "haiku": (0.10, 0.50), "opus": (4.0, 20.0)}  # $ per M tokens
CAP = 1.00
SPEND = RUNS_DIR / "ceiling_spend.json"
lock = threading.Lock()

GOLD_CHUNK_SQL = """
SELECT id, 0.0, jurisdiction, source, section, heading, page_start, page_end, url, content
FROM chunks WHERE source = %s AND section = %s ORDER BY chunk_index LIMIT 1
"""


def spent() -> float:  # reads SPEND at call time, so --cap can point it elsewhere
    return json.loads(SPEND.read_text())["dollars"] if SPEND.exists() else 0.0


def track_costs() -> None:
    original = llm.AnthropicClient.complete_json

    def counted(self, system, user, schema, *, model=None):
        name = model or self._default_model
        rate_in, rate_out = next(v for k, v in PRICES.items() if k in name)
        # Worst case for this call: its prompt plus 2,000 output tokens.
        worst = ((len(system) + len(user)) / 3.5 * rate_in + 2000 * rate_out) / 1e6
        with lock:
            if spent() + worst > CAP:
                raise RuntimeError(
                    f"spending cap: ${spent():.3f} spent, next call up to ${worst:.3f}"
                )
        reply = original(self, system, user, schema, model=model)
        rate_in, rate_out = next(v for k, v in PRICES.items() if k in reply.model)
        cost = (reply.input_tokens * rate_in + reply.output_tokens * rate_out) / 1e6
        with lock:
            SPEND.write_text(json.dumps({"dollars": spent() + cost}))
        return reply

    llm.AnthropicClient.complete_json = counted


def oracle_sources(q) -> list[r.SearchHit]:
    hits = []
    with connect() as conn:
        for g in q.gold:
            row = conn.execute(GOLD_CHUNK_SQL, (g.source, g.section)).fetchone()
            if row is None:
                sys.exit(f"{q.id}: gold section {g.label()} not in the index")
            hits.append(r.SearchHit(*row))
    return r.expand_to_sections(hits)


def one(q, saved: dict | None) -> dict | None:
    try:
        return j.run_one(q, JUDGE, saved, None)
    except RuntimeError as e:  # the spending cap: keep the rows done so far
        print(f"{q.id} skipped: {e}")
        return None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("current", "multi", "oracle", "rejudge"))
    p.add_argument("run", nargs="?", help="saved judge run, for rejudge")
    p.add_argument("--ids", help="comma-separated question ids (default: all 14)")
    p.add_argument("--cap", type=float, help="dollar cap for this run alone")
    p.add_argument("--label", default="", help="added to the run file name")
    p.add_argument(
        "--sets",
        help="question files instead of the newest set, e.g. dataset.jsonl,holdout.jsonl",
    )
    p.add_argument("--covered-only", action="store_true", help="skip should-decline questions")
    p.add_argument(
        "--declines",
        action="store_true",
        help="the should-decline questions of all three sets instead of the 14 covered ones",
    )
    args = p.parse_args()
    global CAP, SPEND
    if args.cap is not None:  # a cap of its own, counted from zero
        CAP = args.cap
        SPEND = RUNS_DIR / f"ceiling_spend_{args.label or args.mode}.json"
        SPEND.write_text(json.dumps({"dollars": 0.0}))
    track_costs()
    questions = [q for q in load_dataset(DATASET) if q.gold and q.id != "h29"]
    if args.sets:
        questions = [
            q
            for f in args.sets.split(",")
            for q in load_dataset(DATASET.parent / f)
            if q.id != "h29" and (q.gold or not args.covered_only)
        ]
    if args.declines:
        sets = ("dataset.jsonl", "holdout.jsonl", "holdout2.jsonl")
        questions = [
            q
            for f in sets
            for q in load_dataset(DATASET.parent / f)
            if not q.gold and q.id != "h29"
        ]
    if args.ids:
        questions = [q for q in questions if q.id in args.ids.split(",")]
    saved: dict = {}
    if args.mode == "current":  # the app as it is: answer_search with RETRIEVER from .env
        embed_query("warm up")
    elif args.mode == "rejudge":
        old = json.loads(Path(args.run).read_text(encoding="utf-8"))
        saved = {x["id"]: x for x in old["results"]}
    else:
        embed_query("warm up")
        by_question = {q.question: q for q in questions}
        if args.mode == "oracle":
            r.SECTION_MAX_TOKENS, r.TOTAL_MAX_TOKENS = 10**6, 10**6
            pick = oracle_sources
        else:
            from multi_search_eval import multi_sources

            def pick(q):
                return multi_sources(q, "vector", 8)

        sources = {q.id: pick(q) for q in questions}  # chosen up front, not in threads
        chain.answer_search = lambda question, **_: sources[by_question[question].id]
    before = spent()
    from concurrent.futures import ThreadPoolExecutor

    if args.mode == "oracle":  # largest first, one at a time, so the cap can't be overshot
        questions.sort(key=lambda q: -sum(len(h.content) for h in sources[q.id]))
    with ThreadPoolExecutor(max_workers=1 if args.mode == "oracle" else 4) as pool:
        rows = [x for x in pool.map(lambda q: one(q, saved.get(q.id)), questions) if x]
    summary = j.summarise(rows)
    j.print_report(rows, summary)
    print(f"\ncost of this run ${spent() - before:.3f}, total so far ${spent():.3f}")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = (
        RUNS_DIR / f"{stamp}_judge_ceiling-{args.mode}{'-' + args.label if args.label else ''}.json"
    )
    config = {
        "answer_model": j.get_settings().llm_model_large,
        "sources": args.mode,
        "answer_prompt": j.get_settings().answer_prompt,
        "judge_model": JUDGE,
        "rejudge_of": args.run,
        "cost": round(spent() - before, 4),
    }
    path.write_text(
        json.dumps(
            {"config": config, "summary": summary, "results": rows}, indent=2, ensure_ascii=False
        ),
        encoding="utf-8",
    )
    print(f"saved {path}")


if __name__ == "__main__":
    main()
