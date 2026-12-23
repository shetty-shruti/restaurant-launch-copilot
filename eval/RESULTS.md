# Eval results

Dataset: 53 questions (47 answerable, 6 not covered); q049 to q053 (tag `food_logs`) were added
2026-12-22 for the rules behind temperature/food logs. Retrieval runs are in `eval/runs/`.

## Retrieval

| Experiment | hit@1 | hit@5 | hit@10 | MRR | recall@5 | unique@5 | annex_hit@5 | p50 latency |
|---|---|---|---|---|---|---|---|---|
| Baseline, 48 Qs (2026-12-21) | 0.62 | 0.88 | 0.95 | 0.73 | 0.77 | 3.31 | 0.90 | 39 ms |
| Baseline, 53 Qs incl. food-log rules (2026-12-22) | 0.55 | 0.83 | 0.91 | 0.66 | 0.71 | 3.43 | 0.87 | 44 ms |
| &nbsp;&nbsp;food_logs questions only (5) | 0.00 | 0.40 | 0.60 | 0.14 | 0.20 | 4.60 | 0.60 | |
| Food Code parser fix, HNSW (2026-12-22) | 0.53 | 0.81 | 0.87 | 0.64 | 0.69 | 3.49 | 0.85 | 37 ms |
| **Food Code parser fix, exact search (2026-12-22): reference from now on** | 0.57 | 0.85 | 0.91 | 0.68 | 0.73 | 3.45 | 0.89 | 47 ms |

Baseline = section-aware chunks of 450/50 tokens, bge-small, plain vector search. Rows above the
parser fix used the app's HNSW index (approximate); see the HNSW note below before comparing them.
Run the reference with `python -m eval.run_eval --retriever vector-exact`.

Misses at k=5 with exact search after the parser fix: q026, q033, q037, q038, q049, q051, q052.
q024 (tip pool) was an HNSW miss, not an embedding miss: exact search finds 531.x in the top 5.

Baseline misses at k=5 before the fix (HNSW):

- q024 managers in the tip pool: no 29 CFR 531 chunk in the top 10; Food Code exclusion text wins.
- q026 paid lunch break: 785.19 at rank 9, behind other wage sections of Part 531.
- q033 accessible tables (known): 226.1 at rank 10; the rule says "dining surfaces".
- q037 vomiting cook: the rule 2-201.12 is not in the top 10, but its Annex 3 rationale is at rank 2.
- q038 NYC vs Food Code hot holding: only one of the two needed sections in the top 5.
- q049 which temperature records to keep: the HACCP record rule (NYC 81.06, 90 days) is not in the top 10.
- q051 food thermometer: first relevant section at rank 9.
- q052 cooler reads 45°F: the 41°F rules (81.18, 81.09) are not in the top 10.

Observations:

- Food Code Annex 3 (the public health reasons for each rule) often outranks the rule itself.
  Food Code Annex 7 3-401.15 also turns up for most temperature questions without answering them.
- Parser gap: the Food Code section regex takes only two digits after the dot, so 38 main-code
  sections such as 4-204.110 to 4-204.116 (incl. 4-204.112, cooler thermometers) are merged into
  the previous section (4-204.19 Can Openers on Vending Machines). That is likely why the
  "Can Openers" chunk matches temperature questions. **Fixed 2026-12-22** (`\d{2,3}` in
  sources.yaml): 832 -> 896 sections, 1,481 -> 1,525 chunks; 4-204.19 shrank from 9,291 to 192
  characters and no longer shows up for the cold-holding question (q001).
- HNSW noise: pgvector's HNSW index is approximate (default `hnsw.ef_search` = 40). After the
  re-index its top 10 matched exact search on 95.5% of chunks (6 questions differ), and each
  rebuild changes which ones: q035 dropped out entirely until `REINDEX`, then q032 and q033 did.
  With `SET hnsw.ef_search = 200` it matched exact search on all 53 questions. Compare
  experiments with `--retriever vector-exact`; `rag/retrieval.py` now sets `hnsw.ef_search = 200` (2026-12-22):
  the app's top 10 is identical to exact search (same chunks, same order) on all 53 questions.
- Duplicate windows: on average only 3.3 distinct sections in the top 5.
- Not-covered questions are not further away than answerable ones (top-1 distance median 0.249 vs
  0.239), so a distance threshold cannot detect "not in the documents". That job falls to the
  answer step.

## Generation

| Experiment | Faithfulness | Correctness | Citation precision | p50 latency | Cost / 100 Qs |
|---|---|---|---|---|---|
| Baseline | | | | | |
