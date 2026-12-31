"""Run the whole agent (saved plans, the app's search, Sonnet answers) on a few questions.

    python -m agent.eval_answers p18 p10 p05 p17 p01 p15

Plans come from the latest saved planner runs (agent/runs/*_model_*.json), so the planner is
not paid for again. Stops before an answer could take the total over BUDGET. For each answer
it lists every number that appears in none of the sources sent, for a person to check.
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

from agent import tools
from agent.answer import ModelWriter
from agent.graph import build_graph
from agent.planner import PlanResult

RUNS = Path(__file__).parent / "runs"
# Sonnet 5.5 list prices, USD per million tokens (platform.claude.com pricing, 2026-12-30).
PRICE_IN, PRICE_OUT = 2.00, 10.00
SEARCH_COST = 0.0003  # Haiku writing 3-4 searches for one rules step (estimate)
BUDGET = 0.30  # 2026-12-31 re-run after trimming annexes; was 0.20 for the first run
WORST_CASE = 0.06  # most one question can cost: ~20,000 tokens in, 1,000 out, one search


class SavedPlanner:
    def __init__(self, plans: dict[str, dict]):
        self.plans = plans

    def plan(self, question: str) -> PlanResult:
        p = self.plans[question]
        return PlanResult(p["plan"], p["out_of_scope_got"], p["reason"], p["errors"])


def saved_plans() -> dict[str, dict]:
    plans: dict[str, dict] = {}
    for f in sorted(RUNS.glob("*_model_*.json")):  # later runs win
        plans.update({row["question"]: row for row in json.loads(f.read_text())})
    return plans


def numbers(text: str) -> set[str]:
    found = re.findall(r"\d[\d,]*(?:\.\d+)?", text)
    return {n.replace(",", "").rstrip(".") for n in found}


def main() -> None:
    ids = sys.argv[1:]
    plans = saved_plans()
    by_id = {row["id"]: row for row in plans.values()}
    app = build_graph(SavedPlanner(plans), ModelWriter(), tools.APP_RETRIEVER)
    spent, rows = 0.0, []
    for qid in ids:
        if spent + WORST_CASE > BUDGET:
            print(f"stopping before {qid}: ${spent:.4f} spent, budget ${BUDGET}")
            break
        q = by_id[qid]
        t = time.perf_counter()
        state = app.invoke({"question": q["question"]})
        secs = time.perf_counter() - t
        info = state["answer_info"]
        searches = sum(r["tool"] == "search_rules" for r in state["tool_results"])
        cost = (info["input_tokens"] * PRICE_IN + info["output_tokens"] * PRICE_OUT) / 1e6
        cost += searches * SEARCH_COST
        spent += cost
        sent = " ".join(
            json.dumps(r["rows"], default=str) if "rows" in r else
            " ".join(h["content"] for h in r["hits"])
            for r in state["tool_results"]
        )  # fmt: skip
        sent += " " + " ".join(
            str(r.get(k)) for r in state["tool_results"] for k in ("bulk_from", "last_date")
        )
        sent_numbers = numbers(sent.replace("-", " "))
        answer_numbers = numbers(re.sub(r"\[\d+\]", "", state["answer"]).replace("-", " "))
        unsourced = sorted(answer_numbers - sent_numbers)
        print(f"\n=== {qid} {secs:.1f}s ${cost:.4f} {info['input_tokens']} in "
              f"{info['output_tokens']} out, {info['sources']} sources, "
              f"confidence {state['confidence']}")  # fmt: skip
        print(q["question"])
        print(state["answer"])
        for c in state["citations"]:
            print(f"   [{c['n']}] {c['label']}")
        print(f"   numbers not in any source: {unsourced or 'none'}")
        if info["error"]:
            print(f"   ERROR {info['error']}")
        rows.append({"id": qid, "question": q["question"], "plan": q["plan"],
                     "answer": state["answer"], "citations": state["citations"],
                     "confidence": state["confidence"], "seconds": secs, "cost": cost,
                     "unsourced_numbers": unsourced, **info,
                     "tool_results": state["tool_results"]})  # fmt: skip
    print(f"\ntotal ${spent:.4f} for {len(rows)} questions")
    name = f"{time.strftime('%Y%m%d-%H%M%S')}_answers.json"
    RUNS.mkdir(exist_ok=True)
    (RUNS / name).write_text(json.dumps(rows, indent=1, default=str))
    print(f"saved agent/runs/{name}")


if __name__ == "__main__":
    main()
