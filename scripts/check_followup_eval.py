# mypy: ignore-errors
# (one-off eval experiment script, not part of the app; not type-checked)
"""Steps 4 and 5 of the planned search, search only: check the sources, one follow-up search.

    python scripts/check_followup_eval.py   # -> eval/runs/evidence_checks.json (cached)

Starts from yesterday's several searches (question plus Haiku's searches, plain vector search,
8 sections; multi_search_eval.multi_sources). claude-haiku-5-5 then reads the question and the
sources that would be sent, says whether they cover every part of the question, and if not,
names the missing part and writes one search for it. That search runs once (vector, fix A),
and its top FOLLOW_N sections that are not already there are added. No answers, no judging.
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import anthropic  # noqa: E402
from multi_search_eval import EVAL, SETS, SKIP, clean, multi_sources  # noqa: E402
from pydantic import BaseModel, Field, ValidationError  # noqa: E402

import rag.retrieval as r  # noqa: E402
from app.config import get_settings  # noqa: E402
from eval.run_eval import load_dataset  # noqa: E402
from rag.embeddings import embed_query  # noqa: E402

OUT = EVAL / "runs" / "evidence_checks.json"
MODEL = "claude-haiku-5-5"
PRICE_IN, PRICE_OUT = 0.10 / 1e6, 0.50 / 1e6
BUDGET = 0.20  # stop paying past this many dollars
FOLLOW_N = 2

SYSTEM = """You check whether excerpts from restaurant rules (FDA Food Code, NYC Health Code and
NYC rules, NY State and federal wage rules, OSHA, FDA labeling, ADA Standards) contain what is
needed to answer a restaurant owner's question. Do not answer the question.

Decide whether the excerpts state the rule for every part of the question. If a part is not
covered, name that part and write one short search, in the formal words such rules use, that
would find the missing rule. If the question is about something these kinds of rules do not
cover at all, say it is covered as far as the library goes (complete) rather than searching
again. Do not name section, part or paragraph numbers in the search."""


class Check(BaseModel):
    complete: bool = Field(description="true if the excerpts cover every part of the question")
    missing: str = Field(description="the part not covered, or empty")
    search: str = Field(description="one search for the missing part, or empty")


def prompt(q, hits: list[r.SearchHit]) -> str:
    return f"Question: {q.question}\n\nExcerpts:\n\n{excerpts(hits)}"


def excerpts(hits: list[r.SearchHit]) -> str:
    return "\n\n".join(f"[{i}] {h.content}" for i, h in enumerate(hits, 1))


def main() -> None:
    embed_query("warm up")
    done = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    client = anthropic.Anthropic(api_key=get_settings().anthropic_api_key)
    spent = 0.0
    rows = {}
    for name, f in SETS.items():
        rows[name] = []
        for q in load_dataset(EVAL / f):
            if q.id in SKIP:
                continue
            before = multi_sources(q, "vector", 8)
            if q.id not in done:
                if spent > BUDGET:
                    sys.exit(f"budget reached at ${spent:.4f}")
                t0 = time.perf_counter()
                for attempt in range(3):  # a reply is now and then cut short; ask again
                    try:
                        reply = client.messages.parse(
                            model=MODEL,
                            max_tokens=1000,
                            system=SYSTEM,
                            output_config={"effort": "low"},
                            messages=[{"role": "user", "content": prompt(q, before)}],
                            output_format=Check,
                        )
                        break
                    except ValidationError:
                        spent += 0.001
                        if attempt == 2:
                            raise
                cost = reply.usage.input_tokens * PRICE_IN + reply.usage.output_tokens * PRICE_OUT
                spent += cost
                c = reply.parsed_output
                done[q.id] = {
                    "complete": c.complete,
                    "missing": c.missing,
                    "search": c.search,
                    "seconds": time.perf_counter() - t0,
                    "cost": cost,
                }
                OUT.write_text(json.dumps(done, indent=1, ensure_ascii=False), encoding="utf-8")
            c = done[q.id]
            after = before
            t0 = time.perf_counter()
            if not c["complete"] and c["search"].strip():
                have = {(h.source, h.section) for h in before}
                added = []
                for hit in r.rules_not_commentary(
                    r.vector_search(clean(c["search"]), k=20, jurisdiction=q.jurisdiction)
                ):
                    key = (hit.source, hit.section)
                    if key not in have:
                        have.add(key)
                        added.append(hit)
                    if len(added) == FOLLOW_N:
                        break
                after = before + r.expand_to_sections(added)
            search_ms = (time.perf_counter() - t0) * 1000
            gold = [(g.source, g.section) for g in q.gold]
            hb = {(h.source, h.section) for h in before}
            ha = {(h.source, h.section) for h in after}
            rows[name].append(
                {
                    "id": q.id,
                    "gold": len(gold),
                    "found_before": sum(g in hb for g in gold),
                    "found_after": sum(g in ha for g in gold),
                    "tok_before": sum(len(h.content) for h in before) // 4,
                    "tok_after": sum(len(h.content) for h in after) // 4,
                    "followup": not c["complete"] and bool(c["search"].strip()),
                    "search_ms": search_ms,
                    **c,
                }
            )
    report(rows)
    (EVAL / "runs" / "evidence_check_comparison.json").write_text(
        json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8"
    )


def report(rows: dict) -> None:
    allrows = [x for v in rows.values() for x in v]
    for name, v in rows.items():
        ans = [x for x in v if x["gold"]]
        nc = [x for x in v if not x["gold"]]
        print(
            f"{name:8} all {sum(x['found_before'] == x['gold'] for x in ans)}"
            f"->{sum(x['found_after'] == x['gold'] for x in ans)}/{len(ans)} "
            f"any {sum(x['found_before'] > 0 for x in ans)}"
            f"->{sum(x['found_after'] > 0 for x in ans)} "
            f"follow-ups {sum(x['followup'] for x in v)}/{len(v)} "
            f"not-covered tok {statistics.mean(x['tok_before'] for x in nc):,.0f}"
            f"->{statistics.mean(x['tok_after'] for x in nc):,.0f} "
            f"(follow-ups on {sum(x['followup'] for x in nc)}/{len(nc)})"
        )
    ans = [x for x in allrows if x["gold"]]
    full = [x for x in ans if x["found_before"] == x["gold"]]
    gap = [x for x in ans if x["found_before"] < x["gold"]]
    print(f"follow-up although all gold was sent: {sum(x['followup'] for x in full)}/{len(full)}")
    print(f"said complete although gold missing: {sum(not x['followup'] for x in gap)}/{len(gap)}")
    print(
        f"follow-up on a real gap that found more: "
        f"{sum(x['found_after'] > x['found_before'] for x in gap)}"
        f"/{sum(x['followup'] for x in gap)}"
    )
    print(
        f"Haiku: ${sum(x['cost'] for x in allrows):.4f} total, "
        f"{statistics.mean(x['seconds'] for x in allrows):.2f} s mean, "
        "follow-up search "
        f"{statistics.median(x['search_ms'] for x in allrows if x['followup']):.0f} ms"
    )
    for x in allrows:
        if x["found_after"] != x["found_before"]:
            print(
                f"  + {x['id']} {x['found_before']}->{x['found_after']}/{x['gold']}: {x['search']}"
            )


if __name__ == "__main__":
    main()
