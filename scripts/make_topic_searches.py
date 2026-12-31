"""Stage 1 of the planned search: pick topics, then write up to 4 searches (claude-haiku-5-5).

    python scripts/make_topic_searches.py   # -> eval/runs/topic_searches.json (keeps earlier ones)

The model first names the question's topics from a fixed, general list of restaurant rule areas
and the pieces of information the answer needs, then writes one search per need (at most 4).
The topics only guide the searches: they never filter documents. The city comes from the app's
city picker, not from the model, and all levels of rules (city, state, federal) stay in one
search. The list was written from the kinds of rules in the library, not from eval questions.
"""

from __future__ import annotations

import json
import sys
import time
from enum import StrEnum
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import anthropic  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from app.config import get_settings  # noqa: E402
from eval.run_eval import load_dataset  # noqa: E402

EVAL = Path(__file__).resolve().parents[1] / "eval"
OUT = EVAL / "runs" / "topic_searches.json"
FILES = ("dataset.jsonl", "holdout.jsonl", "holdout2.jsonl")
MODEL = "claude-haiku-5-5"
PRICE_IN, PRICE_OUT = 0.10 / 1e6, 0.50 / 1e6


class Topic(StrEnum):
    permits = "permits, licenses and registration"
    inspections = "inspections, grading, violations and penalties"
    temperature = "cooking, holding, cooling and reheating temperatures"
    storage = "food sources, receiving, storage and date marking"
    hygiene = "employee health, hygiene and handwashing"
    supervision = "food safety training, certificates and person in charge"
    cleaning = "equipment, cleaning and sanitizing"
    facilities = "water, plumbing, toilets, ventilation and premises"
    pests = "pest control, garbage and waste"
    labeling = "food labeling, allergens and menu information"
    outdoor = "outdoor and sidewalk dining"
    wages = "minimum wage, tips and tip credits"
    hours = "hours, overtime, breaks and pay records"
    pay_other = "uniforms, meals, deductions and other pay rules"
    safety = "workplace safety and hazards"
    access = "accessibility for people with disabilities"
    other = "something else"


SYSTEM = """You plan searches in a library of rules for restaurants in New York City: the FDA
Food Code, the NYC Health Code (food service rules) and the NYC rules on inspections, grades and
penalties, NYC outdoor dining rules, New York State wage rules for the hospitality industry,
federal wage and hour rules, OSHA workplace safety rules, FDA food labeling rules and the ADA
Standards for Accessible Design. City, state and federal rules are searched together.

A restaurant owner asks a question.
1. Pick the one to three topics from the list that the question is about.
2. List the separate pieces of information a complete answer needs (at most 4).
3. Write one short, specific search for each piece, in the formal words such rules use.

Do not answer the question, do not add facts or numbers, and do not name section, part or
paragraph numbers."""


class Plan(BaseModel):
    topics: list[Topic] = Field(description="1 to 3 topics from the list")
    needs: list[str] = Field(description="the pieces of information the answer needs, at most 4")
    searches: list[str] = Field(description="one short search per piece, at most 4")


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
                output_format=Plan,
            )
            seconds.append(time.perf_counter() - t0)
            tin += reply.usage.input_tokens
            tout += reply.usage.output_tokens
            plan = reply.parsed_output
            done[q.id] = {
                "question": q.question,
                "topics": [t.value for t in plan.topics][:3],
                "needs": plan.needs[:4],
                "searches": plan.searches[:4],
            }
            print(q.id, done[q.id]["topics"], done[q.id]["searches"])
            OUT.write_text(json.dumps(done, indent=1, ensure_ascii=False), encoding="utf-8")
    if seconds:
        cost = tin * PRICE_IN + tout * PRICE_OUT
        print(
            f"{len(seconds)} calls, {tin} in / {tout} out tokens, ${cost:.4f}, "
            f"{sum(seconds) / len(seconds):.2f} s per call (max {max(seconds):.2f})"
        )


if __name__ == "__main__":
    main()
