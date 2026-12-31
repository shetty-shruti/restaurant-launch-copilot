"""Score the planner on tests/agent/planner_questions.jsonl: routes and values.

    python -m agent.eval_planner --split tune              # paid: one Haiku call per question
    python -m agent.eval_planner --split final
    python -m agent.eval_planner --split tune --keyword    # free stand-in, for comparison

Route right = the plan uses the expected kinds of step (rules, data, both, or none and out
of scope). Values right = every expected data step is in the plan with the expected
template and values, and there is no extra data step. Only fields the question file names
are compared, so a plan may add a harmless limit. Results go to agent/runs/.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import date
from pathlib import Path

from agent.planner import KeywordPlanner, ModelPlanner, PlanResult

QUESTIONS = Path(__file__).parents[1] / "tests" / "agent" / "planner_questions.jsonl"
RUNS = Path(__file__).parent / "runs"
# Haiku 5.5 list prices, USD per million tokens (platform.claude.com pricing page, 2026-12-30).
PRICE_IN, PRICE_OUT = 0.10, 0.50
BUDGET = 0.25  # total approved for the planner tests; the run stops before going over


def _norm(value):
    return value.isoformat() if isinstance(value, date) else value


def score(q: dict, r: PlanResult) -> tuple[bool, bool | None, list[str]]:
    notes = []
    kinds = sorted({s["kind"] for s in r.steps})
    route_ok = r.out_of_scope == q["out_of_scope"] and kinds == sorted(q["kinds"])
    if not route_ok:
        notes.append(f"route {kinds or 'none'}{' out_of_scope' if r.out_of_scope else ''}")
    if not q["data"]:
        return route_ok, None, notes
    planned = [s for s in r.steps if s["kind"] == "data"]
    unmatched = list(planned)
    for want in q["data"]:
        hit = next(
            (s for s in unmatched if all(_norm(s.get(k)) == v for k, v in want.items())), None
        )
        if hit is None:
            notes.append(f"wanted {want}")
        else:
            unmatched.remove(hit)
    if unmatched:
        notes.append(f"extra/wrong {[{k: _norm(v) for k, v in s.items()} for s in unmatched]}")
    return route_ok, not notes or all(n.startswith("route") for n in notes), notes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["tune", "final", "all"], default="tune")
    ap.add_argument("--keyword", action="store_true", help="use the free keyword planner")
    ap.add_argument("--spent", type=float, default=0.0, help="already spent of the budget")
    args = ap.parse_args()

    qs = [json.loads(line) for line in QUESTIONS.read_text().splitlines() if line.strip()]
    qs = [q for q in qs if args.split == "all" or q["split"] == args.split]
    planner = KeywordPlanner() if args.keyword else ModelPlanner()
    spent, rows = args.spent, []
    routes = values = values_n = 0
    for q in qs:
        if not args.keyword and spent + 0.002 > BUDGET:
            print(f"stopping: ${spent:.4f} spent, budget ${BUDGET}")
            break
        t = time.perf_counter()
        r = planner.plan(q["question"])
        secs = time.perf_counter() - t
        cost = (r.input_tokens * PRICE_IN + r.output_tokens * PRICE_OUT) / 1e6
        spent += cost
        route_ok, values_ok, notes = score(q, r)
        routes += route_ok
        if values_ok is not None:
            values_n += 1
            values += values_ok
        mark = "ok " if route_ok and values_ok is not False else "BAD"
        print(f"{mark} {q['id']} {secs:4.1f}s ${cost:.5f}  {q['question'][:70]}")
        steps = [{k: _norm(v) for k, v in s.items()} for s in r.steps]
        for note in notes + r.errors:
            print(f"      {note}")
        rows.append({**q, "plan": steps, "out_of_scope_got": r.out_of_scope, "reason": r.reason,
                     "errors": r.errors, "fell_back": r.fell_back, "route_ok": route_ok,
                     "values_ok": values_ok, "notes": notes, "input_tokens": r.input_tokens,
                     "output_tokens": r.output_tokens, "cost": cost, "seconds": secs})  # fmt: skip
    n = len(rows)
    print(f"\nroutes {routes}/{n}, values {values}/{values_n}, cost ${spent - args.spent:.4f} "
          f"(total so far ${spent:.4f})")  # fmt: skip
    RUNS.mkdir(exist_ok=True)
    name = f"{time.strftime('%Y%m%d-%H%M%S')}_{'keyword' if args.keyword else 'model'}_{args.split}"
    (RUNS / f"{name}.json").write_text(json.dumps(rows, indent=1, default=str))
    print(f"saved agent/runs/{name}.json")


if __name__ == "__main__":
    main()
