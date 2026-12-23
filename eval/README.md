# Eval

    python -m eval.run_eval                     # retrieval metrics, saves eval/runs/<time>_baseline.json
    python -m eval.run_eval --label hybrid      # name a run after the experiment
    python -m eval.run_eval --show q033         # what came back for one question (* = gold)
    python -m eval.run_eval --retriever vector-exact   # no HNSW approximation: use to compare experiments

Metric definitions are in the docstring of `run_eval.py`. Results per experiment: `RESULTS.md`.

## dataset.jsonl

One question per line:

```json
{"id": "q013", "type": "single_fact", "question": "What letter grade do I get with 12 points on an inspection?",
 "expected_answer": "An A: fewer than 14 points ... (24 RCNY §23-03(b))", "jurisdiction": "us-ny-nyc",
 "gold": [{"source": "NYC Rules Chapter 23 (Inspections)", "section": "23-03"}], "tags": [], "notes": ""}
```

- `gold`: the sections that answer the question, as `source` + `section` exactly as in the
  `chunks` table. Any chunk of a gold section counts as relevant. `section: null` means the
  document has no sections (the NY wage order summary), so any chunk of it counts.
  `run_eval.py` warns if a gold section has no chunks (typo or parsing gap).
- `jurisdiction`: what the app would search; `us-ny-nyc` searches city + state + federal.
- `type`: `single_fact`, `cross_jurisdiction` (city vs federal rule, needs both),
  `multi_step` (apply a rule to the user's numbers), `not_covered` (the answer is not in the
  indexed documents; `gold` is empty and a good answer says so). `inspection_numbers`
  (answered from inspection data) comes with the SQL tool later.
- `tags`: `known_miss:*` for the week 1 failures, `vocab_gap` (question words differ from the
  rule's words), `needs_both`, `table`, `distractor`, `out_of_scope:21cfr101` (the rest of
  Part 101 is deliberately not indexed).

Expected answers were written from the indexed text; review them before trusting
correctness scores built on them.
