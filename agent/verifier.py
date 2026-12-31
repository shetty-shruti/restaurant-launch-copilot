"""The verifier: checks a written answer against the sources it was written from.

Two checks, cheapest first:
- Numbers (free): every number in the answer must appear in a source that was sent: a data
  table's rows, its label (dates), or a rule section's text. "4,651" when the table says
  4,561 fails here without any model call.
- Claims (Haiku 5.5, about $0.001): the small model splits the answer into claims and says,
  for each, whether the sources it cites say it. When the answer says it is partial or not
  covered, the model also reads every source sent and says what in them does answer the
  question, if anything: that catches an answer that gives up while the rule is right there.

A failed check returns feedback in plain words. The graph sends it back to the writer once
(see graph.py); the second answer is checked again but not rewritten again.

Two verifiers share one interface, `check(question, answer, confidence, sources) -> Verdict`:
- NumberVerifier: the free check only (tests and the free demo).
- ModelVerifier: the free check, then Haiku.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

CITATION = re.compile(r"\[\d+\]")
CODE = re.compile(r"\b\d{2}[A-Z]\b|\b\d{2}-\d{2}\b")  # violation codes such as 02G, 20-06
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
# How many things a list shows, not a fact from a source: "the top 5", "the next 4",
# "5 most cited codes". Without this, "top 5" failed the check and cost a rewrite.
LIST_COUNT = re.compile(
    r"\b(?:top|first|next|last|other)\s+\d{1,2}\b"
    r"|\b\d{1,2}\s+(?:most|least|highest|lowest|codes?|violations?|rows?|boroughs?)\b",
    re.IGNORECASE,
)


def numbers(text: str, codes: set[str] | None = None) -> set[str]:
    """The numbers in `text`, without citation markers and without the violation codes in
    `codes` (so "02G" is not read as the number 02, while "45F" still counts as 45)."""
    text = LIST_COUNT.sub(" ", CITATION.sub(" ", text))
    drop = codes or set()
    text = CODE.sub(lambda m: " " if m.group(0) in drop else m.group(0), text)
    return {n.replace(",", "").rstrip(".") for n in NUMBER.findall(text.replace("-", " "))}


def unsourced_numbers(answer: str, sources: list[dict]) -> list[str]:
    sent = " ".join(f"{s['label']} {s['content']}" for s in sources)
    codes = set(CODE.findall(sent))
    return sorted(numbers(answer, codes) - numbers(sent), key=lambda n: (len(n), n))


OK_VERDICTS = ("supported", "conclusion")


@dataclass
class Verdict:
    passed: bool
    unsourced_numbers: list[str] = field(default_factory=list)
    claims: list[dict] = field(default_factory=list)  # claim, cited, verdict, problem
    missed: str = ""  # what the sources say that an answer that gave up should have used
    feedback: str = ""  # for the rewrite; empty when passed
    input_tokens: int = 0
    output_tokens: int = 0
    error: str | None = None
    model: str | None = None  # the model that checked claims (None: free check only)
    skipped: str | None = None  # why the claim check did not run (budget, deadline)


def feedback_for(v: Verdict) -> str:
    lines = []
    if v.unsourced_numbers:
        lines.append(
            "These numbers are in no source; use only numbers the sources show: "
            + ", ".join(v.unsourced_numbers)
        )
    for c in v.claims:
        if c["verdict"] not in OK_VERDICTS:
            lines.append(f'Claim "{c["claim"]}" (cited {c["cited"]}): {c["problem"]}')
    if v.missed:
        lines.append(f"The sources do cover this, so answer from them: {v.missed}")
    return "\n".join(f"- {line}" for line in lines)


class NumberVerifier:
    def check(self, question: str, answer: str, confidence: str, sources: list[dict]) -> Verdict:
        v = Verdict(passed=True, unsourced_numbers=unsourced_numbers(answer, sources))
        v.passed = not v.unsourced_numbers
        v.feedback = "" if v.passed else feedback_for(v)
        return v


# ----------------------------------------------------------------------- the claim check


class Claim(BaseModel):
    claim: str = Field(description="one statement from the answer, in its own words")
    cited: list[int] = Field(description="the source numbers the answer gives for it")
    verdict: Literal["supported", "conclusion", "not_supported", "wrong_source"] = Field(
        description="supported: a cited source says it. conclusion: the answer's own short "
        "conclusion that follows from supported claims and adds no new rule, number or limit. "
        "wrong_source: it is true in another source shown but not in the ones cited. "
        "not_supported: no source shown says it."
    )
    problem: str = Field(description="empty when supported; else one sentence on what is wrong")


class ClaimCheck(BaseModel):
    claims: list[Claim]
    missed: str = Field(
        description="Only when the answer says it is partial or not covered: what the sources "
        "say that answers the question and the answer leaves out, with source numbers. "
        "Empty if nothing is left out."
    )


SYSTEM = """You check an answer written for a restaurant owner in New York City against the \
sources it was written from. You do not judge style or length.

Split the answer into its factual claims, taken only from the answer below: each rule, \
number, date, temperature, limit or exception. Skip sentences that only say what the \
sources do not cover. For each claim, read the sources the answer cites for it and decide:
- supported: a cited source says it. Rewording is fine. A number must match exactly.
- conclusion: the answer's own short conclusion that follows from its supported claims and \
adds no new rule, number or limit. It needs no citation.
- wrong_source: a source shown says it, but not one the answer cites for it.
- not_supported: no source shown says it, or a source says something different.
Data tables (labelled "NYC inspection data") count as sources like any rule section. A short \
plain name for a violation code is supported when it keeps the code's meaning, and listing \
only some of a table's rows is not a problem.

If the answer says the sources only partly cover the question, or do not cover it, read \
every source and fill "missed" with what they say that answers the question and that the \
answer leaves out, citing the source numbers. Only list what directly answers the question, \
not related details. Leave "missed" empty if the answer already uses that, or the sources \
really say nothing about it."""

USER = """Question: {question}

The answer says its confidence is: {confidence}

Answer:
{answer}

Sources:
{sources}"""


def source_block(sources: list[dict], numbers: set[int] | None) -> str:
    return "\n\n".join(
        f"[{n}] {s['label']}\n{s['content']}"
        for n, s in enumerate(sources, 1)
        if numbers is None or n in numbers
    )


class ModelVerifier:
    """The free number check, then Haiku (LLM_MODEL_SMALL) checks each claim. Haiku reads
    only the cited sources, unless the answer gave up or is partial: then it reads them all.
    Price: Haiku 5.5 is $0.10 per million tokens in, $0.50 out."""

    def __init__(self, model: str | None = None) -> None:
        from app.config import get_settings

        self.model = model or get_settings().llm_model_small

    def check(self, question: str, answer: str, confidence: str, sources: list[dict]) -> Verdict:
        from agent.limits import call_model

        v = NumberVerifier().check(question, answer, confidence, sources)
        cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
        read_all = confidence != "high" or not cited
        prompt = USER.format(
            question=question,
            confidence=confidence,
            answer=answer,
            sources=source_block(sources, None if read_all else cited) or "(none)",
        )
        try:
            call = call_model("verify", SYSTEM, prompt, ClaimCheck, model=self.model, effort="low")
        except Exception as exc:  # noqa: BLE001  the free check still stands
            logger.warning("claim check failed: %s", exc)
            v.error = f"claim check failed: {exc}"
            return v
        reply, v.model = call.reply, call.model
        if call.backed_up:
            v.error = f"checked by the backup model after: {call.first_error}"
        v.claims = [c.model_dump() for c in reply.parsed.claims]
        v.missed = reply.parsed.missed.strip() if read_all else ""
        v.input_tokens, v.output_tokens = reply.input_tokens, reply.output_tokens
        bad_claims = any(c["verdict"] not in OK_VERDICTS for c in v.claims)
        v.passed = not (v.unsourced_numbers or bad_claims or v.missed)
        v.feedback = "" if v.passed else feedback_for(v)
        return v
