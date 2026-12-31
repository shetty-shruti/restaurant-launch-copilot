# mypy: ignore-errors
# (one-off eval experiment script, not part of the app; not type-checked)
"""Graded runs through the Message Batches API (half price), for the regression check.

    python scripts/batch_eval.py --ids q001 --label trial            # try one question
    python scripts/batch_eval.py --label regression --cap 2.30        # both arms, all questions

Two arms on the original 54 and the first holdout, with everything else the same:
- "current": the app's search as it is (rag/retrieval.answer_search, RETRIEVER from .env).
- "multi": several searches (multi_search_eval.multi_sources: the question plus Haiku's saved
  searches, plain vector search, 8 sections, city section and references). Its should-decline
  answers are reused from the --declines run (REUSE_DECLINES), which had the same setup.

Each answer is built exactly as rag/chain.answer builds it (same system prompt from
ANSWER_PROMPT, same user prompt, same answer schema, model and max_tokens, same citation
grounding) and graded exactly as eval/judge does it (same judge prompt and schema, JUDGE).
Only the transport differs: requests go in a batch, which has no server-side fallback, so a
request that errors, is refused or does not parse is re-run the normal way, in both arms.

Batch prices are half the standard ones. The run stops before submitting a batch whose
worst-case cost would take the total past --cap.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import anthropic  # noqa: E402
from anthropic.lib._parse._transform import cached_json_schema, transform_schema  # noqa: E402
from cut_eval import several  # noqa: E402
from multi_search_eval import multi_sources  # noqa: E402
from pydantic import TypeAdapter, ValidationError  # noqa: E402

import rag.retrieval as r  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.schemas import AskResponse  # noqa: E402
from eval import judge as j  # noqa: E402
from eval.run_eval import RUNS_DIR, load_dataset  # noqa: E402
from rag.chain import TOP_K, LLMAnswer, _citation, _retrieved, build_prompt  # noqa: E402
from rag.embeddings import embed_query  # noqa: E402
from rag.llm import get_llm_client  # noqa: E402
from rag.prompts import ANSWER_SYSTEMS  # noqa: E402

EVAL = Path(__file__).resolve().parents[1] / "eval"
SETS = ("dataset.jsonl", "holdout.jsonl")
JUDGE = "claude-haiku-5-5"
TODAY = "vector-section"  # the "current" arm: the app's search before several searches
MAX_TOKENS = 16000  # as rag/llm.AnthropicClient
REUSE_DECLINES = RUNS_DIR / "20261230-113059_judge_ceiling-multi-declines.json"
# Batch prices, $ per million tokens (half the standard ones).
BATCH = {"sonnet": (1.0, 5.0), "haiku": (0.05, 0.25)}
STANDARD = {"sonnet": (2.0, 10.0), "haiku": (0.10, 0.50)}


def output_config(model_cls) -> dict:
    schema = transform_schema(cached_json_schema(TypeAdapter(model_cls)))
    return {"format": {"type": "json_schema", "schema": schema}}


def price(model: str, tin: int, tout: int, table=BATCH) -> float:
    rate_in, rate_out = next(v for k, v in table.items() if k in model)
    return (tin * rate_in + tout * rate_out) / 1e6


def run_batch(client, requests: list[dict], what: str) -> dict[str, object]:
    """Submit, wait, return {custom_id: result}."""
    batch = client.messages.batches.create(requests=requests)
    print(f"{what}: batch {batch.id}, {len(requests)} requests", flush=True)
    (RUNS_DIR / "batch_ids.log").open("a").write(f"{datetime.now()} {what} {batch.id}\n")
    while True:
        batch = client.messages.batches.retrieve(batch.id)
        if batch.processing_status == "ended":
            break
        time.sleep(30)
    print(f"{what}: ended {batch.request_counts}", flush=True)
    return {x.custom_id: x.result for x in client.messages.batches.results(batch.id)}


def parsed(result, model_cls):
    """(parsed reply, message) or (None, reason) for a batch result."""
    if result.type != "succeeded":
        return None, result.type
    msg = result.message
    if msg.stop_reason == "refusal":
        return None, "refusal"
    text = "".join(b.text for b in msg.content if b.type == "text")
    try:
        return model_cls.model_validate_json(text), msg
    except ValidationError:
        return None, f"unparsed ({msg.stop_reason})"


def response_from(reply: LLMAnswer, hits, model: str, input_tokens: int) -> AskResponse:
    cited = [n for n in dict.fromkeys(reply.citation_ids) if 1 <= n <= len(hits)]
    return AskResponse(
        answer=reply.answer,
        citations=[_citation(n, hits[n - 1]) for n in cited],
        retrieved=[_retrieved(n, hit) for n, hit in enumerate(hits, start=1)],
        confidence=reply.confidence,
        model=model,
        input_tokens=input_tokens,
    )


def judge_prompt(q, resp: AskResponse) -> str:
    sources = "\n\n".join(
        j.SOURCE.format(n=c.id, label=f"{c.source} {c.section or ''}".strip(), content=c.content)
        for c in resp.retrieved
    )
    return j.JUDGE_USER.format(
        question=q.question, sources=sources, expected=q.expected_answer, answer=resp.answer
    )


def row(q, resp: AskResponse, verdict, judge_usage: dict) -> dict:
    return {
        "id": q.id,
        "type": q.type,
        "tags": q.tags,
        "question": q.question,
        "expected_answer": q.expected_answer,
        "gold": [g.label() for g in q.gold],
        "response": resp.model_dump(),
        "verdict": verdict.model_dump(),
        "judge_usage": judge_usage,
        "declined": resp.confidence == "not_found",
        **j.verdict_scores(verdict),
        **j.citation_scores(q, resp),
    }


def sync_one(q, hits, model: str, system: str) -> tuple[dict, float]:
    """The normal (non-batch) path, for a request the batch could not do."""
    prompt = build_prompt(q.question, hits)
    reply = get_llm_client().complete_json(system, prompt, LLMAnswer, model=model)
    resp = response_from(reply.parsed, hits, reply.model, reply.input_tokens)
    verdict, usage = j.judge(q, resp, JUDGE)
    cost = price(reply.model, reply.input_tokens, reply.output_tokens, STANDARD) + price(
        JUDGE, usage["input_tokens"], usage["output_tokens"], STANDARD
    )
    return row(q, resp, verdict, usage), cost


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ids", help="comma-separated question ids (default: all)")
    p.add_argument("--label", default="regression")
    p.add_argument("--cap", type=float, default=2.30, help="dollars, for this run")
    p.add_argument("--no-reuse", action="store_true", help="answer multi's declines too")
    p.add_argument("--arms", default="current,multi", help="current, multi and/or fixed")
    p.add_argument("--prompt", help="answer prompt, e.g. v5 (default: ANSWER_PROMPT in .env)")
    p.add_argument("--sets", default=",".join(SETS), help="comma-separated files in eval/")
    args = p.parse_args()

    settings = get_settings()
    model = settings.llm_model_large
    questions = [q for f in args.sets.split(",") for q in load_dataset(EVAL / f)]
    if args.ids:
        questions = [q for q in questions if q.id in args.ids.split(",")]
    reused = {}
    if not args.no_reuse:
        reused = {x["id"]: x for x in json.loads(REUSE_DECLINES.read_text("utf-8"))["results"]}

    embed_query("warm up")
    arms = {
        "current": lambda q: r.answer_search(
            q.question, k=TOP_K, jurisdiction=q.jurisdiction, retriever=TODAY
        ),
        "multi": lambda q: multi_sources(q, "vector", 8),
        # Several searches keeping each search's best chunk of a section (scripts/cut_eval.py).
        "fixed": lambda q: several(q, 8, True),
    }
    arms = {a: arms[a] for a in args.arms.split(",")}
    hits = {
        (arm, q.id): pick(q)
        for arm, pick in arms.items()
        for q in questions
        if not (arm == "multi" and not q.gold and q.id in reused)
    }
    prompt_name = args.prompt or settings.answer_prompt
    system = ANSWER_SYSTEMS[prompt_name]
    by_id = {q.id: q for q in questions}
    requests = [
        {
            "custom_id": f"{arm}-{qid}",
            "params": {
                "model": model,
                "max_tokens": MAX_TOKENS,
                "system": system,
                "messages": [{"role": "user", "content": build_prompt(by_id[qid].question, h)}],
                "output_config": output_config(LLMAnswer),
            },
        }
        for (arm, qid), h in hits.items()
    ]
    # Estimate before sending: prompts at 1 token per 3.5 characters, 800 answer tokens and
    # 1,500 judge tokens out (the trial run averaged about 330 and 1,400). The judge batch is
    # checked again, with 3,000 tokens out each, once the answers are back.
    estimate = sum(
        price(model, (len(system) + len(x["params"]["messages"][0]["content"])) / 3.5, 800)
        + price(JUDGE, (len(x["params"]["messages"][0]["content"]) + 4000) / 3.5, 1500)
        for x in requests
    )
    print(f"{len(requests)} answers to write, estimate ${estimate:.2f} (cap ${args.cap:.2f})")
    if estimate > args.cap:
        sys.exit("estimate is over the cap; not sending")

    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
    spent = 0.0
    failed: set[str] = set()
    answers: dict[tuple, AskResponse] = {}
    for cid, result in run_batch(client, requests, "answers").items():
        arm, qid = cid.split("-", 1)
        reply, msg = parsed(result, LLMAnswer)
        if reply is None:
            print(f"  {cid}: {msg}, re-run the normal way")
            failed.add(qid)
            continue
        spent += price(msg.model, msg.usage.input_tokens, msg.usage.output_tokens)
        answers[(arm, qid)] = response_from(
            reply, hits[(arm, qid)], msg.model, msg.usage.input_tokens
        )

    judge_requests = [
        {
            "custom_id": f"{arm}-{qid}",
            "params": {
                "model": JUDGE,
                "max_tokens": MAX_TOKENS,
                "system": j.JUDGE_SYSTEM,
                "messages": [{"role": "user", "content": judge_prompt(by_id[qid], resp)}],
                "output_config": output_config(j.Verdict),
            },
        }
        for (arm, qid), resp in answers.items()
        if qid not in failed
    ]
    judge_worst = sum(
        price(JUDGE, (len(j.JUDGE_SYSTEM) + len(x["params"]["messages"][0]["content"])) / 3.5, 3000)
        for x in judge_requests
    )
    print(f"answers cost ${spent:.3f}; grading at most ${judge_worst:.3f}")
    if spent + judge_worst > args.cap:
        sys.exit("grading would pass the cap; stopping before the judge batch")
    rows: dict[str, dict[str, dict]] = {arm: {} for arm in arms}
    for cid, result in run_batch(client, judge_requests, "grades").items():
        arm, qid = cid.split("-", 1)
        verdict, msg = parsed(result, j.Verdict)
        if verdict is None:
            print(f"  judge {cid}: {msg}, re-run the normal way")
            failed.add(qid)
            continue
        spent += price(msg.model, msg.usage.input_tokens, msg.usage.output_tokens)
        usage = {
            "model": msg.model,
            "input_tokens": msg.usage.input_tokens,
            "output_tokens": msg.usage.output_tokens,
        }
        rows[arm][qid] = row(by_id[qid], answers[(arm, qid)], verdict, usage)

    for qid in sorted(failed):  # both arms, the normal way
        for arm in arms:
            if (arm, qid) not in hits:
                continue
            rows[arm][qid], cost = sync_one(by_id[qid], hits[(arm, qid)], model, system)
            spent += cost
            rows[arm][qid]["rerun_sync"] = True
            print(f"  {arm}-{qid}: re-run the normal way (${cost:.3f})")
    for qid, x in reused.items():
        if "multi" in arms and qid in by_id and ("multi", qid) not in hits:
            rows["multi"][qid] = {**x, "reused_from": REUSE_DECLINES.name}

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    for arm, by_q in rows.items():
        ordered = [by_q[q.id] for q in questions if q.id in by_q]
        path = RUNS_DIR / f"{stamp}_judge_batch-{arm}-{args.label}.json"
        config = {
            "answer_model": model,
            "sources": arm,
            "retriever": TODAY if arm == "current" else arm,
            "answer_prompt": prompt_name,
            "judge_model": JUDGE,
            "transport": "message batches (sync for re-runs)",
            "rerun_sync": sorted(failed),
        }
        summary = j.summarise(ordered)
        path.write_text(
            json.dumps(
                {"config": config, "summary": summary, "results": ordered},
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print(f"{arm}: {summary}\nsaved {path}")
    print(f"cost ${spent:.3f} (batch prices; re-runs at standard prices)")


if __name__ == "__main__":
    main()
