"""Test the verifier on saved answers, and on copies broken on purpose.

    python -m agent.eval_verifier            # all cases
    python -m agent.eval_verifier p15 partial  # only cases whose name has one of these words

No answer is written again: only Haiku's claim check is paid for (about 1-2 cents for all).
Each case says whether the check should pass; the report shows what it found.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

from agent.answer import sources_for
from agent.verifier import ModelVerifier

RUNS = Path(__file__).parent / "runs"
FIRST, SECOND = "20261230-162859_answers.json", "20261230-184308_answers.json"
PRICE_IN, PRICE_OUT = 0.10, 0.50  # Haiku 5.5, USD per million tokens
BUDGET = 0.03


def load(name: str) -> dict[str, dict]:
    return {r["id"]: r for r in json.loads((RUNS / name).read_text(encoding="utf-8"))}


def broken(row: dict, old: str, new: str) -> dict:
    assert old in row["answer"], old
    return {**row, "answer": row["answer"].replace(old, new, 1)}


def cases() -> list[tuple[str, bool, dict]]:
    first, second = load(FIRST), load(SECOND)
    out = [(f"{qid} as saved", True, row) for qid, row in second.items() if qid != "p01"]
    out += [
        ("p01 'Not covered' (real, second run)", False, second["p01"]),
        ("p01 partial answer (real, first run)", True, first["p01"]),
        ("p18 count changed 4,561 -> 4,651", False, broken(second["p18"], "4,561", "4,651")),
        (
            "p10 NYC hot holding changed 140 -> 135",
            False,
            broken(
                second["p10"],
                "at or above 140°F (60°C)** under NYC",
                "at or above 135°F (57°C)** under NYC",
            ),  # fmt: skip
        ),
        (
            "p15 NYC rule cited to the FDA source",
            False,
            broken(second["p15"], "before returning to work [6]", "before returning to work [2]"),
        ),  # fmt: skip
        (
            "p18 invented rule added",
            False,
            {
                **second["p18"],
                "answer": second["p18"]["answer"] + "\n- Cold food may be held "
                "at up to 50°F for two hours during deliveries [10].",
            },  # fmt: skip
        ),
    ]
    return out


def main() -> None:
    check, spent, rows = ModelVerifier(), 0.0, []
    only = sys.argv[1:]  # optional: run only cases whose name contains one of these words
    for name, should_pass, row in cases():
        if only and not any(w in name for w in only):
            continue
        if spent + 0.004 > BUDGET:
            print(f"stopping before {name}: ${spent:.4f} spent")
            break
        t = time.perf_counter()
        v = check.check(row["question"], row["answer"], row["confidence"],
                        sources_for(row["tool_results"]))  # fmt: skip
        cost = (v.input_tokens * PRICE_IN + v.output_tokens * PRICE_OUT) / 1e6
        spent += cost
        ok = "OK " if v.passed == should_pass else "MISS"
        print(f"\n{ok} {name}: expected {'pass' if should_pass else 'fail'}, got "
              f"{'pass' if v.passed else 'fail'}  ({time.perf_counter() - t:.1f}s, "
              f"{v.input_tokens} in, {v.output_tokens} out, ${cost:.4f})")  # fmt: skip
        if v.feedback:
            print(v.feedback)
        if v.error:
            print("ERROR", v.error)
        rows.append({"case": name, "should_pass": should_pass, "cost": cost, **asdict(v)})
    print(f"\n{sum(r['passed'] == r['should_pass'] for r in rows)}/{len(rows)} as expected, "
          f"total ${spent:.4f}")  # fmt: skip
    out = RUNS / f"{time.strftime('%Y%m%d-%H%M%S')}_verifier.json"
    out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"saved agent/runs/{out.name}")


if __name__ == "__main__":
    main()
