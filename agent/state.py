"""LangGraph state for the copilot agent.

The state is the one dict every node reads and writes. A node never mutates it: it returns
a small dict of the keys it changed, and LangGraph merges that in. For most keys "merge"
means the new value replaces the old one. A key wrapped in Annotated[..., reducer] is merged
with that reducer instead: operator.add appends lists and adds numbers, so each tool node
can add its result, or count one step, without overwriting what came before.
"""

import operator
from typing import Annotated, TypedDict


class AgentState(TypedDict, total=False):
    question: str
    jurisdiction: str | None  # the city picked on the screen; None searches every layer
    plan: list[dict]  # the planner's steps: {"kind": "rules", "search": ...} or a data template
    out_of_scope: bool  # the planner said neither the rules nor the data can answer
    plan_info: dict  # reason, dropped steps, fallback, tokens: for the report and tracing
    done: Annotated[int, operator.add]  # how many planned steps have run; picks the next one
    tool_results: Annotated[list[dict], operator.add]  # each tool node appends its result
    answer: str
    citations: list[dict]  # the sources the answer cites, in order (rules and data tables)
    confidence: str  # high, partial or not_found (the app's LLMAnswer field)
    answer_info: dict  # tokens, how many sources were sent, writer error if any
    steps: Annotated[int, operator.add]  # every node adds 1; the graph stops at MAX_STEPS
    sources: list[dict]  # the numbered sources the writer was given (the verifier reads them)
    answer_tokens: Annotated[list[tuple[int, int]], operator.add]  # (in, out) per answer call
    verdict: dict  # the latest check: passed, problems found, feedback (agent/verifier.py)
    verdicts: Annotated[list[dict], operator.add]  # every check, first answer's included
    rewrites: Annotated[int, operator.add]  # answers rewritten after a failed check (max 1)
    first_answer: str | None  # the answer that failed the check, kept when it is rewritten
    # Limits (agent/limits.py)
    started: float  # time.monotonic() when planning began; the deadline counts from here
    tokens: Annotated[int, operator.add]  # tokens used by every model call, in and out
    errors: Annotated[list[str], operator.add]  # tools that failed; the answer goes on without
    skipped: Annotated[list[str], operator.add]  # optional steps not run, and why
