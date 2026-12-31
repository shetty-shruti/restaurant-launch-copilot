"""Ask claude-haiku-5-5 to write 3 or 4 specific searches for each eval question, once.

    python scripts/make_searches.py   # -> eval/runs/multi_searches.json (keeps earlier ones)

The searches are saved so every search variant reuses them and each question is paid for
once. The prompt is general: it names the kinds of documents in the index, has no examples
from the eval sets, and asks for no section numbers.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import anthropic  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from app.config import get_settings  # noqa: E402
from eval.run_eval import load_dataset  # noqa: E402

EVAL = Path(__file__).resolve().parents[1] / "eval"
OUT = EVAL / "runs" / "multi_searches.json"
FILES = ("dataset.jsonl", "holdout.jsonl", "holdout2.jsonl")
MODEL = "claude-haiku-5-5"
PRICE_IN, PRICE_OUT = 0.10 / 1e6, 0.50 / 1e6

SYSTEM = """You write search queries for a library of rules for restaurants in New York City:
the FDA Food Code, the NYC Health Code (food service rules) and the NYC rules on inspections,
grades and penalties, NYC outdoor dining rules, New York State wage rules for the hospitality
industry, federal wage and hour rules, OSHA workplace safety rules, FDA food labeling rules and
the ADA Standards for Accessible Design.

A restaurant owner asks a question. Write 3 or 4 short, specific searches that together find
every rule needed to answer it. Each search covers one separate rule or aspect, in the formal
words such rules use. If the question involves more than one kind of rule (for example food
safety and wages), give each its own search. Do not answer the question, do not add facts, and
do not name section, part or paragraph numbers."""


class Searches(BaseModel):
    searches: list[str] = Field(description="3 or 4 short search queries")


def main() -> None:
    done = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    client = anthropic.Anthropic(api_key=get_settings().anthropic_api_key)
    tin = tout = 0
    seconds = []
    for f in FILES:
        for q in load_dataset(EVAL / f):
            if q.id in done:
                continue
            t0 = time.perf_counter()
            reply = client.messages.parse(
                model=MODEL,
                max_tokens=1000,
                system=SYSTEM,
                output_config={"effort": "low"},
                messages=[{"role": "user", "content": q.question}],
                output_format=Searches,
            )
            seconds.append(time.perf_counter() - t0)
            tin += reply.usage.input_tokens
            tout += reply.usage.output_tokens
            done[q.id] = {"question": q.question, "searches": reply.parsed_output.searches[:4]}
            print(q.id, done[q.id]["searches"])
            OUT.write_text(json.dumps(done, indent=1, ensure_ascii=False), encoding="utf-8")
    if seconds:
        cost = tin * PRICE_IN + tout * PRICE_OUT
        print(
            f"{len(seconds)} calls, {tin} in / {tout} out tokens, ${cost:.4f}, "
            f"{sum(seconds) / len(seconds):.2f} s per call (max {max(seconds):.2f})"
        )


if __name__ == "__main__":
    main()
