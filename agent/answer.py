"""The answer step: one answer written from everything the planned steps returned.

Rule sources and data tables go to the model as one numbered list, so it cites both the
same way: "[2]" can be NYC Health Code §81.09 or the inspection table for code 02G. The
app's own answer prompt (rag/prompts.py, ANSWER_PROMPT in .env) is reused as is, with
DATA_RULES added for the tables. The reply shape is the app's LLMAnswer (structured output).

Two writers share one interface, `write(question, tool_results) -> AnswerResult`:
- ListWriter: free, lists what the tools found (tests and the free demo).
- ModelWriter: Sonnet 5.5 (LLM_MODEL_LARGE). The cost is mostly reading: about 16,000
  tokens when a rules step ran (the app's several-section search sends whole sections),
  about 1,500 for data only.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date

logger = logging.getLogger(__name__)

DATA_RULES = """

Some sources are tables of NYC restaurant inspection results, labelled "NYC inspection data".
For those:
- Give numbers exactly as the table shows them. Say what each counts (inspections that cited
  the violation, restaurants, or a share of inspections), which borough or filter it is for,
  and the period from the table's label. Do not work out new numbers from them.
- One inspection is one visit; a share of inspections is the cited inspections divided by all
  inspections in that borough and period.
- Cite a table by its number, like any other source. When a list comes from one table, cite
  it once after the list's opening sentence, not on every line.
- The reader never sees the table, so never write "the table" or its column names. Say what a
  number counts in plain words: "cited in 4,319 inspections, 50.3% of all Bronx inspections".
- Keep lists short: the top 5 rows, or as many as the question asks for. Say once what the
  counts mean and the period, in one opening sentence, then the list. Do not name the first
  row in that sentence and again in the list. Write counts with thousands commas (4,319).
- Name a violation by its code and a short plain name of a few words that keeps its meaning,
  not the official wording: "10F, dirty or unsuitable non-food surfaces", "08A, conditions
  that attract pests", "02G, cold food not kept cold enough". Keep "(critical)" where the
  table marks it, and the exact count and percentage.
- When the question asks for a rule and for numbers, answer both. If the sources hold only one
  part, answer that part, say in one sentence which part these sources do not cover, and set
  confidence to "partial"."""

TEMPLATE_WHAT = {
    "top_violations": "most cited violation codes; inspections_citing = inspections that cited "
    "the code, pct_of_inspections = share of all inspections in scope",
    "violation_by_borough": "one violation code by borough; inspections_citing = inspections "
    "that cited it, inspections_total = all inspections in that borough",
    "current_grades": "restaurants by their latest A/B/C letter grade",
    "closures": "inspections where the Health Department closed the restaurant",
}


@dataclass
class AnswerResult:
    answer: str
    citations: list[dict] = field(default_factory=list)  # the sources cited, in order
    confidence: str = "high"
    sources: list[dict] = field(default_factory=list)  # everything that was sent
    input_tokens: int = 0
    output_tokens: int = 0
    error: str | None = None
    model: str | None = None  # the model that wrote it (the backup's name after a failure)


def data_label(result: dict) -> str:
    step = result["step"]
    filters = [f"code {step['violation_code']}"] if step.get("violation_code") else []
    filters.append(step.get("borough") or "all boroughs")
    if step.get("critical_only"):
        filters.append("critical violations only")
    period = f"inspections from {result['bulk_from']} to {result['last_date']}"
    if step.get("since"):
        period = f"inspections from {step['since']} to {result['last_date']}"
    return f"NYC inspection data: {step['template']}, {', '.join(filters)}, {period}"


def data_content(result: dict) -> str:
    rows = result["rows"]
    if not rows:
        return "No rows."
    cols = list(rows[0])
    lines = [TEMPLATE_WHAT[result["step"]["template"]]]
    code = result["step"].get("violation_code")
    if code:  # without this the model can't tell that 02G is the cold food code, and says so
        from agent.inspections import violation_codes

        try:
            meaning = violation_codes().get(code)
        except Exception as exc:  # noqa: BLE001  database gone since the query: carry on
            logger.warning("could not look up what code %s means: %s", code, exc)
            meaning = None
        if meaning:
            lines.append(f"Code {code} means: {meaning}")
    lines.append(" | ".join(cols))
    lines += [" | ".join(str(r[c]) for c in cols) for r in rows]
    return "\n".join(lines)


def sources_for(tool_results: list[dict]) -> list[dict]:
    """One numbered list: rule sections (deduplicated across rules steps) and data tables."""
    out, seen = [], set()
    for r in tool_results:
        if r["tool"] == "search_rules":
            for h in r["hits"]:
                key = (h["source"], h["section"])
                if key in seen:
                    continue
                seen.add(key)
                label = f"{h['source']} {h['section'] or ''} ({h['jurisdiction']})"
                out.append({"label": label.replace("  ", " "), "content": h["content"],
                            "url": h["url"], "kind": "rules"})  # fmt: skip
        else:
            out.append({"label": data_label(r), "content": data_content(r), "url": None,
                        "kind": "data"})  # fmt: skip
    return out


REWRITE = """

A checker compared your last answer for this question with the sources and found these \
problems:
{feedback}

Write the answer again from the sources above, fixing each problem. Keep what was right."""


class ListWriter:
    def write(
        self,
        question: str,
        tool_results: list[dict],
        feedback: str | None = None,
        max_input_tokens: int | None = None,
    ) -> AnswerResult:
        sources = sources_for(tool_results)
        text = "\n".join(f"[{n}] {s['label']}" for n, s in enumerate(sources, 1))
        return AnswerResult(text or "Nothing found.", sources=sources, confidence="partial")


class ModelWriter:
    def __init__(self, model: str | None = None) -> None:
        from app.config import get_settings

        self.model = model or get_settings().llm_model_large

    def write(
        self,
        question: str,
        tool_results: list[dict],
        feedback: str | None = None,
        max_input_tokens: int | None = None,
    ) -> AnswerResult:
        from agent.limits import call_model, estimate_tokens
        from rag.chain import LLMAnswer
        from rag.prompts import ANSWER_USER, SOURCE_BLOCK, answer_system

        sources = sources_for(tool_results)
        if not sources:
            return AnswerResult("Not covered by these documents.", confidence="not_found")
        dropped = 0
        while True:
            block = "\n\n".join(
                SOURCE_BLOCK.format(n=n, label=s["label"], content=s["content"])
                for n, s in enumerate(sources, 1)
            )
            prompt = ANSWER_USER.format(sources=block, question=question, today=date.today())
            if feedback:  # the verifier's second chance: same sources, its problems listed
                prompt += REWRITE.format(feedback=feedback)
            rules = [i for i, s in enumerate(sources) if s["kind"] == "rules"]
            if max_input_tokens is None or estimate_tokens(prompt) <= max_input_tokens:
                break
            if len(rules) <= 1:
                break  # keep at least one rule source; data tables are small and always kept
            # Over the budget: leave out the last rule source (the search ranks best first).
            sources = sources[: rules[-1]] + sources[rules[-1] + 1 :]
            dropped += 1
        try:
            call = call_model(
                "answer", answer_system() + DATA_RULES, prompt, LLMAnswer, model=self.model
            )
        except Exception as exc:  # noqa: BLE001  keep the sources; say the writer failed
            logger.warning("answer call failed: %s", exc)
            fallback = ListWriter().write(question, tool_results)
            fallback.error = f"answer call failed: {exc}"
            return fallback
        reply = call.reply
        cited = [n for n in dict.fromkeys(reply.parsed.citation_ids) if 1 <= n <= len(sources)]
        if call.backed_up:
            note = f"written by the backup model after: {call.first_error}"
        elif dropped:
            note = f"left out {dropped} rule sources to stay in the token budget"
        else:
            note = None
        return AnswerResult(
            answer=reply.parsed.answer,
            citations=[
                {"n": n, "label": sources[n - 1]["label"], "url": sources[n - 1]["url"]}
                for n in cited
            ],  # fmt: skip
            confidence=reply.parsed.confidence,
            sources=sources,
            input_tokens=reply.input_tokens,
            output_tokens=reply.output_tokens,
            error=note,
            model=call.model,
        )
