"""The agent graph: plan, run every planned step, then answer.

    START -> plan -> next? --rules--> search_rules --+
                       ^  \\--data--> query_data  --+--> back to next?
                       |   \\-done--> write_answer -> verify --passed or rewritten once--> END
                       |    \\-none--> decline         ^   \\--failed--> write_answer (again)
                       +-----------------------------+ (decline -> END)

`next_step` is the conditional edge. It runs after the plan and again after every tool node,
reads the state, and returns the name of the node to run next: the next planned step's
kind, or write_answer when all steps are done (or the step cap is hit), or decline when the
planner said the question is out of scope. That loop is how one question can use both the
rules search and the inspection data before a single answer is written.

Limits (agent/limits.py): every model call has a timeout, retries and a backup model; a
tool that fails is noted in `errors` and the answer is written from what the other steps
found; the question has a token budget and a deadline. The plan and the first answer always
run. The check and the rewrite run only while the budget and the deadline leave room, and
`skipped` says why one did not.

After the answer, `verify` checks it against the sources (agent/verifier.py). A second
conditional edge, `after_verify`, sends a failed answer back to write_answer once, with the
problems found; the rewritten answer is checked again and then the graph ends either way.

The planner is passed in: KeywordPlanner (free) by default, ModelPlanner for the real one.

    python -m agent.graph "most common violations in Queens"
    python -m agent.graph --model "How often is cold food cited in Queens, and at what temperature?"
                                      # paid: Haiku plans and searches, Sonnet writes
"""

from __future__ import annotations

import sys
import time
from dataclasses import asdict

from langgraph.graph import END, START, StateGraph

from agent import limits, tools
from agent.answer import ListWriter, ModelWriter
from agent.planner import KeywordPlanner, ModelPlanner
from agent.state import AgentState
from agent.verifier import ModelVerifier, NumberVerifier
from app.config import get_settings

# Nodes per question, counting plan, answer and check: AGENT_MAX_STEPS in .env (default 8).
MAX_STEPS = get_settings().agent_max_steps


MAX_REWRITES = 1
NYC = "us-ny-nyc"  # the only city with inspection data loaded


def build_graph(planner=None, writer=None, retriever: str = tools.FREE_RETRIEVER, verifier=None):
    """planner: KeywordPlanner (free) or ModelPlanner. writer: ListWriter (free) or
    ModelWriter. retriever: the rules search, tools.FREE_RETRIEVER or tools.APP_RETRIEVER.
    verifier: NumberVerifier (free) or ModelVerifier."""
    planner = planner or KeywordPlanner()
    writer = writer or ListWriter()
    verifier = verifier or NumberVerifier()

    # ------------------------------------------------------------------- nodes
    # A node takes the state and returns only the keys it changes.

    def plan(state: AgentState) -> dict:
        started = time.monotonic()
        result = planner.plan(state["question"])
        return {
            "started": started,
            "tokens": result.input_tokens + result.output_tokens,
            "plan": result.steps,
            "out_of_scope": result.out_of_scope,
            "plan_info": {
                "reason": result.reason,
                "errors": result.errors,
                "fell_back": result.fell_back,
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
                "model": getattr(result, "model", None),
            },
            "steps": 1,
        }

    def search_rules(state: AgentState) -> dict:
        step = state["plan"][state.get("done", 0)]
        # A plan that is one rules search and nothing else searches the question as typed:
        # that is what the app's search was tuned on. Otherwise each step uses its own text.
        only_rules = len(state["plan"]) == 1
        query = state["question"] if only_rules else step["search"]
        # The city picked on the screen (AskRequest.jurisdiction); without one, the tool's
        # default (New York City). None searches every layer.
        try:
            if "jurisdiction" in state:
                hits = tools.search_rules(
                    query, retriever=retriever, jurisdiction=state["jurisdiction"]
                )
            else:
                hits = tools.search_rules(query, retriever=retriever)
        except Exception as exc:  # noqa: BLE001  answer from the other steps, say what failed
            return {"errors": [f"rules search failed: {exc}"], "done": 1, "steps": 1}
        result = {"tool": "search_rules", "step": step, "query": query, "hits": hits}
        return {"tool_results": [result], "done": 1, "steps": 1}

    def query_data(state: AgentState) -> dict:
        step = state["plan"][state.get("done", 0)]
        if state.get("jurisdiction", NYC) != NYC:
            return {
                "errors": ["the inspection data covers New York City only, so it was not used"],
                "done": 1,
                "steps": 1,
            }
        values = {k: v for k, v in step.items() if k != "kind"}
        try:
            stats = tools.get_inspection_stats(**values)  # has its own 15 s SQL timeout
        except Exception as exc:  # noqa: BLE001
            return {"errors": [f"inspection query failed: {exc}"], "done": 1, "steps": 1}
        result = {
            "tool": "get_inspection_stats",
            "step": step,
            "rows": stats.as_dicts(),
            "first_date": stats.first_date,
            "bulk_from": stats.bulk_from,
            "last_date": stats.last_date,
        }
        return {"tool_results": [result], "done": 1, "steps": 1}

    def write_answer(state: AgentState) -> dict:
        verdict = state.get("verdict")
        feedback = verdict["feedback"] if verdict and not verdict["passed"] else None
        # The writer may use what is left of the budget, less room for its reply (~1,500).
        room = limits.token_budget() - state.get("tokens", 0) - 1500
        result = writer.write(
            state["question"], state.get("tool_results", []), feedback, max_input_tokens=room
        )
        return {
            "tokens": result.input_tokens + result.output_tokens,
            "rewrites": 1 if feedback else 0,
            "first_answer": state["answer"] if feedback else None,
            "sources": result.sources,
            "answer": result.answer,
            "citations": result.citations,
            "confidence": result.confidence,
            "answer_info": {
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
                "sources": len(result.sources),
                "error": result.error,
                "model": result.model,
            },
            "answer_tokens": [(result.input_tokens, result.output_tokens)],
            "steps": 1,
        }

    def verify(state: AgentState) -> dict:
        args = (state["question"], state["answer"], state["confidence"], state.get("sources", []))
        # Worst case the checker reads every source; it reads only the cited ones when it can.
        need = limits.estimate_tokens(state["answer"], *(s["content"] for s in args[3])) + 1500
        why = out_of_room(state, need)
        if why:
            v = NumberVerifier().check(*args)  # the free check always runs
            v.skipped = f"claim check skipped: {why}"
        else:
            v = verifier.check(*args)
        return {
            "verdict": asdict(v),
            "verdicts": [asdict(v)],
            "tokens": v.input_tokens + v.output_tokens,
            "skipped": [v.skipped] if v.skipped else [],
            "steps": 1,
        }

    def out_of_room(state: AgentState, tokens_needed: int) -> str | None:
        """Why an optional step can't run (budget or deadline), or None if it can."""
        if state.get("tokens", 0) + tokens_needed > limits.token_budget():
            return (
                f"needs about {tokens_needed:,} tokens, {state.get('tokens', 0):,} of "
                f"{limits.token_budget():,} used"
            )
        if past_deadline(state):
            return f"past the {limits.DEADLINE_S:.0f} s deadline"
        return None

    def past_deadline(state: AgentState) -> bool:
        return time.monotonic() - state.get("started", time.monotonic()) > limits.DEADLINE_S

    def decline(state: AgentState) -> dict:
        reason = state["plan_info"]["reason"]
        return {"answer": f"I can't answer that from NYC rules or inspection data. ({reason})"}

    # ------------------------------------------------------------------- the conditional edge

    def next_step(state: AgentState) -> str:
        if state.get("out_of_scope"):
            return "decline"
        done = state.get("done", 0)
        if past_deadline(state):
            return "write_answer"  # answer from what the finished steps found
        if done >= len(state["plan"]) or state["steps"] >= MAX_STEPS - 2:
            return "write_answer"  # all steps done, or only room left to answer and verify
        return state["plan"][done]["kind"]

    def rewrite_need(state: AgentState) -> int:
        # A rewrite reads what the first answer read, and its check what the first check read.
        info, check = state["answer_info"], state["verdict"]
        return info["input_tokens"] + 1500 + check["input_tokens"] + check["output_tokens"]

    def after_verify(state: AgentState) -> str:
        if state["verdict"]["passed"] or state.get("rewrites", 0) >= MAX_REWRITES:
            return "end"
        if state["steps"] + 2 > MAX_STEPS:
            return "end"  # no room for another answer and check
        if out_of_room(state, rewrite_need(state)):
            return "skip_rewrite"
        return "write_answer"

    def skip_rewrite(state: AgentState) -> dict:
        return {"skipped": [f"rewrite skipped: {out_of_room(state, rewrite_need(state))}"]}

    routes = {
        "rules": "search_rules",
        "data": "query_data",
        "write_answer": "write_answer",
        "decline": "decline",
    }

    # ------------------------------------------------------------------- wiring
    graph = StateGraph(AgentState)
    for node in (plan, search_rules, query_data, write_answer, verify, skip_rewrite, decline):
        graph.add_node(node.__name__, traced(node))
    graph.add_edge(START, "plan")
    for source in ("plan", "search_rules", "query_data"):
        graph.add_conditional_edges(source, next_step, routes)
    graph.add_edge("write_answer", "verify")
    graph.add_conditional_edges(
        "verify",
        after_verify,
        {"write_answer": "write_answer", "skip_rewrite": "skip_rewrite", "end": END},
    )
    graph.add_edge("skip_rewrite", END)
    graph.add_edge("decline", END)
    return graph.compile()


# ----------------------------------------------------------------------- tracing
# Each node is one step in the question's Langfuse trace, under "ask-agent" (agent/api.py):
# the plan, each tool with what it found, each answer and each check, with model and tokens.
# Without Langfuse keys rag.tracing does nothing.

TRACE_TYPES = {"plan": "generation", "search_rules": "retriever", "query_data": "tool",
               "write_answer": "generation", "verify": "generation"}  # fmt: skip


def trace_fields(name: str, state: AgentState, out: dict) -> dict:
    """What the trace shows for one node's step: output, and model and tokens for calls."""

    def call(info: dict) -> dict:
        usage = {"input": info["input_tokens"], "output": info["output_tokens"]}
        return {"model": info.get("model"), "usage_details": usage}

    fields: dict = {"output": out.get("errors") or out.get("skipped") or None}
    if name == "plan":
        fields = {"output": out["plan"], "metadata": out["plan_info"], **call(out["plan_info"])}
    elif name == "search_rules" and out.get("tool_results"):
        hits = out["tool_results"][0]["hits"]
        fields["output"] = [f"{h['source']} {h['section'] or ''}".strip() for h in hits]
    elif name == "query_data" and out.get("tool_results"):
        result = out["tool_results"][0]
        fields["output"] = {"step": result["step"], "rows": len(result["rows"])}
    elif name == "write_answer":
        info = out["answer_info"]
        meta = {**info, "rewrite": bool(out["rewrites"])}
        fields = {"output": out["answer"], "metadata": meta, **call(info)}
    elif name == "verify":
        v = out["verdict"]
        keys = ("passed", "unsourced_numbers", "claims", "missed", "feedback", "skipped", "error")
        fields = {"output": {k: v[k] for k in keys}, **call(v)}
    return {k: val for k, val in fields.items() if val is not None}


def traced(node):
    from rag import tracing

    name = node.__name__

    def run_node(state: AgentState) -> dict:
        step = (
            state["plan"][state.get("done", 0)] if name in ("search_rules", "query_data") else None
        )
        with tracing.observe(
            name, as_type=TRACE_TYPES.get(name, "span"), input=step or state["question"]
        ) as obs:
            out = node(state)
            obs.update(**trace_fields(name, state, out))
        return out

    run_node.__name__ = name
    return run_node


def run(question: str, planner=None, writer=None, retriever=tools.FREE_RETRIEVER) -> AgentState:
    return build_graph(planner, writer, retriever).invoke({"question": question})


if __name__ == "__main__":
    args = sys.argv[1:]
    use_model = "--model" in args
    question = " ".join(a for a in args if a != "--model") or "Most common violations in Queens?"
    # --model: Haiku plans, the app's search finds rules, Sonnet writes, Haiku checks
    # (about 4 cents; about 8 if the answer fails the check and is rewritten).
    if use_model:
        app = build_graph(ModelPlanner(), ModelWriter(), tools.APP_RETRIEVER, ModelVerifier())
    else:
        app = build_graph()
    # stream_mode="updates" yields what each node returned, in order: good for seeing the flow.
    answer = ""
    for update in app.stream({"question": question}, stream_mode="updates"):
        for node, changes in update.items():
            if node == "plan":
                print(f"[plan] {changes['plan']}  out_of_scope={changes['out_of_scope']}")
                print(f"       {changes['plan_info']}")
            else:
                print(f"[{node}]")
            answer = changes.get("answer", answer)
    print("\n" + answer)
