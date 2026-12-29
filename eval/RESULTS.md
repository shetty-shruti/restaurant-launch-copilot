# Eval results

Dataset: 53 questions (47 answerable, 6 not covered); q049 to q053 (tag `food_logs`) were added
2026-12-22 for the rules behind temperature/food logs. Retrieval runs are in `eval/runs/`.

## Retrieval

| Experiment | hit@1 | hit@5 | hit@10 | MRR | recall@5 | unique@5 | annex_hit@5 | p50 latency |
|---|---|---|---|---|---|---|---|---|[]()
| Baseline, 48 Qs (2026-12-21) | 0.62 | 0.88 | 0.95 | 0.73 | 0.77 | 3.31 | 0.90 | 39 ms |
| Baseline, 53 Qs incl. food-log rules (2026-12-22) | 0.55 | 0.83 | 0.91 | 0.66 | 0.71 | 3.43 | 0.87 | 44 ms |
| &nbsp;&nbsp;food_logs questions only (5) | 0.00 | 0.40 | 0.60 | 0.14 | 0.20 | 4.60 | 0.60 | |
| Food Code parser fix, HNSW (2026-12-22) | 0.53 | 0.81 | 0.87 | 0.64 | 0.69 | 3.49 | 0.85 | 37 ms |
| **Food Code parser fix, exact search (2026-12-22): reference from now on** | 0.57 | 0.85 | 0.91 | 0.68 | 0.73 | 3.45 | 0.89 | 47 ms |
| 11 dataset fixes + Chapter 23 appendix fix, HNSW ef_search 200 (2026-12-28) | 0.55 | 0.83 | 0.91 | 0.66 | 0.72 | 3.53 | 0.87 | 145 ms |
| Keyword only, IDF-weighted (2026-12-28) | 0.30 | 0.51 | 0.74 | 0.40 | 0.43 | 3.81 | 0.55 | 54 ms |
| Hybrid, RRF, keyword weight 1.0 (2026-12-28) | 0.51 | 0.79 | 0.89 | 0.63 | 0.68 | 3.60 | 0.87 | 68 ms |
| Hybrid, RRF, keyword weight 0.3 (2026-12-28) | 0.55 | 0.85 | 0.89 | 0.68 | 0.71 | 3.68 | 0.91 | 66 ms |

Baseline = section-aware chunks of 450/50 tokens, bge-small, plain vector search. Rows above the
parser fix used the app's HNSW index (approximate); see the HNSW note below before comparing them.
Run the reference with `python -m eval.run_eval --retriever vector-exact`.

Misses at k=5 with exact search after the parser fix: q026, q033, q037, q038, q049, q051, q052.
q024 (tip pool) was an HNSW miss, not an embedding miss: exact search finds 531.x in the top 5.

Dec 28 dataset review: 11 expected answers corrected against the rule text (q001, q002, q006,
q007, q015, q017, q018, q029, q051, q052, q053). q017's gold was Appendix 23-B, but the 04L
penalties are in Appendix 23-C. The parser had filed the 23-C scored-penalty pages (39 to 47)
under 23-B because the "APPENDIX 23-C" heading touches the table below it and was dropped as
table text (fixed in ingest/parse.py). So q017 used to "hit" on mislabeled chunks; with the
right labels it is an honest miss (23-C at rank 8, behind four 23-B condition-guide chunks): a
table row of codes and dollar amounts embeds poorly, a case for hybrid (keyword) search.
Misses at k=5: q017, q026, q033, q037, q038, q049, q051, q052. Latency is higher than earlier
rows, probably because the database had just been restarted (cold cache); not investigated.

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

### Hybrid search (Dec 28)

Keyword search (Postgres full text, words weighted by IDF so rare words count more) merged with
vector search by reciprocal rank fusion. `python -m eval.run_eval --retriever hybrid`.

- A first version ranked keyword hits with Postgres's ts_rank, which has no IDF: "food" (in 52% of
  chunks) counted as much as "chicken" (1%). Keyword alone got hit@5 0.49 and hybrid 0.72, worse
  than vector alone. IDF weights raised hybrid to 0.79.
- With equal weights, keyword results pushed correct vector hits from rank 5 to 6 (q021, q025,
  q034, q035, q036). Giving the keyword list 0.3 of the vector list's weight: hit@5 0.85, MRR 0.68.
- vs vector at 0.83: hybrid fixes q017 (penalty table row, now rank 4), q026 and q038, and loses
  q034 and q035. Net +1 question of 47, within noise. The weight 0.3 was picked on these same 53
  questions (0.3 / 0.5 / 0.7 / 1.0 tried), so the real gain on new questions may be smaller.
- Still missed by both: vocabulary gaps (q033 ADA "tables" vs "dining surfaces", q037, q049,
  q051, q052). Keyword search can't fix a word the document doesn't use; a reranker or query
  rewriting might.
- /ask still uses vector search (RETRIEVER=vector default); RETRIEVER=hybrid in .env switches.

## Generation

Answers from `/ask` (Sonnet 5.5), graded by an Opus 5.6 judge (`python -m eval.judge`). Means over
the 48 answerable questions; the 6 not-covered questions are reported separately.

| Experiment | Faithfulness | Correctness | Relevance | Citation precision | Citation recall | p50 answer latency | Cost / 100 Qs |
|---|---|---|---|---|---|---|---|
| Baseline, vector search, 54 Qs (2026-12-28) | 0.97 | 0.76 | 0.67 | 0.59 | 0.67 | 2.6 s | ~$5 (estimate) |

Run `20261228-162310_judge_baseline-vector`. Correctness: 33 correct, 7 partial, 8 incorrect.
Not-covered questions: all 6 declined, all judged correct. 6 of 290 claims had no citation.
Judge calibrated first on 8 hand-graded answers (8/8 agreement after two rubric changes).

Why the 15 answers that weren't fully correct went wrong:

| Cause | Questions |
|---|---|
| Right section, wrong chunk (the needed sentence is in a neighbouring chunk) | q010, q039, q050, q053, q054 |
| Question words differ from the rule's words | q026 (lunch break vs meal period), q033 (tables vs dining surfaces), q049 |
| Food Code Annex commentary ranked above the rule | q036, q051, q052 |
| Penalty table row ranked below the condition guide | q017 |
| One of two needed rules not retrieved | q038 (FDA 3-501.16 missing) |
| Rule not in the indexed documents | q029 (NY 6-year payroll retention) |
| Model left out a condition it had | q028 |

The model almost never invents (faithfulness 0.97): when it fails it says it can't find the
answer. Most failures are retrieval, and the largest group is wrong-chunk, which giving the model
the whole section (or its neighbouring chunks) targets.
