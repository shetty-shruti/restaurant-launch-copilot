"""The planner: reads the question and returns a list of steps for the graph to run.

A step is either a rules search (with its own search text) or one inspection data template
(with its values). A question can need both, for example "How often are Queens restaurants
cited for cold food, and what temperature should it be?" is one data step (code 02G) and one
rules step (the cold holding temperature). A question outside the app's scope gets no steps.

Two planners share one interface, `plan(question) -> PlanResult`:

- KeywordPlanner: keyword rules, free, used in tests and as the stand-in.
- ModelPlanner: one call to the small model (Haiku 5.5) with structured outputs, so the
  reply is JSON matching `Plan`. That call is what costs money: the model reads about 3,000
  tokens (instructions, the templates, the list of violation codes) and writes about 150.

Whatever the model returns is checked in `check_plan` before the graph uses it: unknown
templates, boroughs or violation codes, a missing search text, more than MAX_STEPS steps.
Invalid steps are dropped. If nothing valid is left, or the call itself fails, the plan
falls back to one rules search with the user's question, which is what plain RAG does.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field

from agent.inspections import BOROUGHS, DESCRIPTIONS, _check_params, violation_codes

logger = logging.getLogger(__name__)

MAX_STEPS = 4
TEMPLATES = tuple(DESCRIPTIONS)

# --------------------------------------------------------------------------- the plan's shape


class Step(BaseModel):
    kind: Literal["rules", "data"]
    search: str | None = Field(
        None, description="rules steps: what to look up in the rule documents, in plain words"
    )
    template: Literal[TEMPLATES] | None = Field(None, description="data steps: which template")  # type: ignore[valid-type]
    borough: Literal[BOROUGHS] | None = None  # type: ignore[valid-type]
    since: str | None = Field(None, description="YYYY-MM-DD, only if the question names a period")
    violation_code: str | None = Field(None, description="violation_by_borough only")
    critical_only: bool = False
    limit: int = 10


class Plan(BaseModel):
    steps: list[Step]
    out_of_scope: bool = Field(description="true if neither the rules nor the data can answer")
    reason: str = Field(description="one short sentence on why these steps")


@dataclass
class PlanResult:
    steps: list[dict]
    out_of_scope: bool
    reason: str
    errors: list[str] = field(default_factory=list)  # what check_plan dropped, or the failure
    fell_back: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    model: str | None = None  # the model that planned (the backup's name after a failure)


def fallback(question: str, error: str) -> PlanResult:
    return PlanResult(
        steps=[{"kind": "rules", "search": question}],
        out_of_scope=False,
        reason="fallback: plain rules search",
        errors=[error],
        fell_back=True,
    )


def check_plan(plan: Plan, question: str) -> PlanResult:
    """Keep only valid steps. The model's values never reach SQL without passing this."""
    steps, errors = [], []
    try:
        codes: dict[str, str] | None = violation_codes()
    except Exception as exc:  # noqa: BLE001  no database: codes can't be checked
        codes = None
        errors.append(f"could not load violation codes: {exc}")
    for step in plan.steps[:MAX_STEPS]:
        if step.kind == "rules":
            if not (step.search and step.search.strip()):
                errors.append("rules step without search text")
                continue
            steps.append({"kind": "rules", "search": step.search.strip()})
            continue
        values: dict[str, Any] = {
            "borough": step.borough,
            "since": step.since,
            "violation_code": step.violation_code,
            "critical_only": step.critical_only,
            "limit": step.limit,
        }
        try:
            if step.template is None:
                raise ValueError("data step without a template")
            checked = _check_params(step.template, **values)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        if step.template == "violation_by_borough":
            if codes is None:
                continue  # a code we can't check never reaches SQL
            if checked["violation_code"] not in codes:
                errors.append(f"unknown violation code {checked['violation_code']!r}")
                continue
        if step.template != "violation_by_borough":
            checked["violation_code"] = None  # only that template uses a code
        if step.template not in ("top_violations",):
            checked.pop("limit")
            checked.pop("critical_only")
        if step.template == "violation_by_borough":
            checked.pop("borough")  # it always shows every borough
        steps.append({"kind": "data", "template": step.template, **checked})
    if len(plan.steps) > MAX_STEPS:
        errors.append(f"{len(plan.steps)} steps, kept the first {MAX_STEPS}")

    if plan.out_of_scope and not plan.steps:
        return PlanResult([], True, plan.reason, errors)
    if not steps:
        return fallback(question, "; ".join(errors) or "plan had no steps")
    return PlanResult(steps, False, plan.reason, errors)


# --------------------------------------------------------------------------- the model planner

SYSTEM = """You plan lookups for a copilot that helps people open a restaurant in New York City.
Return the steps needed to answer the question. Do not answer it.

Two kinds of step:

1. "rules": search the rule documents: NYC Health Code and NYC rules, New York State rules,
   and federal rules (FDA Food Code, OSHA, ADA). Use it for what a restaurant must or must
   not do: temperatures, permits, certificates, signs, equipment, pests, and so on.
   Give `search` as a short plain-English search, one topic per step.

2. "data": exact numbers from NYC restaurant inspection results (2022 to today). Templates:
{templates}
   Boroughs: {boroughs}. Use `since` only when the question names a period
   (today is {today}). For violation_by_borough, pick the code from this list:
{codes}

How to plan:
- A question about a rule gets one rules step, or two if it asks about two separate rules.
- A question about counts, rates, how common or how often gets a data step.
- A question that asks both (how often X is cited AND what the rule is) gets both kinds.
- Do not add steps the question did not ask for.
- If neither the rules nor the templates can answer it (another state or city, reviews,
  weather, a breakdown no template offers), return no steps and out_of_scope = true.
"""


def _system_prompt(today: date | None = None) -> str:
    templates = "\n".join(f"   - {name}: {desc}" for name, desc in DESCRIPTIONS.items())
    codes = "\n".join(f"   {c}: {d[:90]}" for c, d in violation_codes().items())
    return SYSTEM.format(
        templates=templates,
        boroughs=", ".join(BOROUGHS),
        today=(today or date.today()).isoformat(),
        codes=codes,
    )


class ModelPlanner:
    def __init__(self, model: str | None = None) -> None:
        from app.config import get_settings

        self.model = model or get_settings().llm_model_small

    def plan(self, question: str) -> PlanResult:
        from agent.limits import call_model

        try:
            call = call_model("plan", _system_prompt(), question, Plan, model=self.model)
        except Exception as exc:  # noqa: BLE001  any failure: fall back, don't crash the graph
            logger.warning("planner call failed: %s", exc)
            return fallback(question, f"planner call failed: {exc}")
        reply = call.reply
        result = check_plan(reply.parsed, question)
        result.input_tokens, result.output_tokens = reply.input_tokens, reply.output_tokens
        result.model = call.model
        if call.backed_up:
            result.errors.append(f"planned by the backup model after: {call.first_error}")
        return result


# --------------------------------------------------------------------------- the free stand-in


class KeywordPlanner:
    """Keyword rules with the same output as ModelPlanner. Free; good enough for tests."""

    DATA_WORDS = (
        "how many", "most common", "most cited", "percent", "share", "rate", "how often",
        "statistics", "count", "grade", "closed", "closures", "shut down",
    )  # fmt: skip

    def plan(self, question: str) -> PlanResult:
        q = question.lower()
        if not any(w in q for w in self.DATA_WORDS):
            return PlanResult([{"kind": "rules", "search": question}], False, "keywords: rules")
        borough = next((b for b in BOROUGHS if b.lower() in q), None)
        code = re.search(r"\b(\d{2}[a-z]|\d{2}-\d{2})\b", q)
        if code:
            step = {"template": "violation_by_borough", "violation_code": code.group(1)}
        elif "grade" in q:
            step = {"template": "current_grades", "borough": borough}
        elif "closed" in q or "closure" in q or "shut down" in q:
            step = {"template": "closures", "borough": borough}
        else:
            step = {
                "template": "top_violations",
                "borough": borough,
                "critical_only": "critical" in q,
                "limit": 5,
            }
        return PlanResult([{"kind": "data", **step}], False, "keywords: data")
