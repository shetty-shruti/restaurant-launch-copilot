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
| Vector, re-run (2026-12-29) | 0.56 | 0.83 | 0.92 | 0.67 | 0.72 | 3.50 | 0.88 | 47 ms |
| Vector top 30 + bge-reranker-base to top 5 (2026-12-29) | 0.60 | 0.83 | 0.92 | 0.69 | 0.70 | 3.74 | 0.88 | 7,827 ms |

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
| Section expansion (`vector-section`), 54 Qs (2026-12-29) | 0.98 | 0.83 | 0.62 | 0.62 | 0.72 | 3.0 s | ~$6.70 (list price, incl. judge) |
| Section expansion + prompt v2 (focus rule), 54 Qs (2026-12-29) | 0.98 | 0.85 | 0.68 | 0.63 | 0.72 | 2.5 s | ~$6.70 (list price, incl. judge) |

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

### Section expansion, `vector-section` (Dec 29)

Cause it targets: right section, wrong chunk (q010, q039, q050, q053, q054). Chunk check: in
q010, q050 and q053 the needed text is in the chunk directly before or after the hit (§81.08,
§81.18 and §81.10 are 2 to 3 chunks each). In q039 and q054 it is the "covered establishment"
definition in the first chunk of §81.50 (7 chunks, ~3,000 tokens) and 21 CFR 101.11 (23 chunks,
~10,500 tokens), 3 to 5 chunks away from the hits, so the chunk before and after would not reach it.

Change (`rag/retrieval.py` `section_search`, `--retriever vector-section`; the app default stays
`vector`): same top 5 chunks from vector search, then each hit's whole section goes to the model,
one source per section (hits from the same section merged). Sections over 3,000 tokens send their
first chunk plus the matched chunks and their neighbours, with `[...]` for gaps. All sources
together are capped at 9,000 tokens. Chunk overlap is removed and matched parts are marked
`[search match]`. 98% of sections are under 3,000 tokens (median 101).

Same five questions, both arms answered fresh on 2026-12-29 (runs `20261229-103355_judge_five-vector`
and `20261229-103435_judge_five-vector-section`):

| Retriever | Correctness | Faithfulness | Relevance | Citation precision | Citation recall | Answer input tokens / Q |
|---|---|---|---|---|---|---|
| vector (baseline) | 0.10 | 0.96 | 0.80 | 0.40 | 0.40 | 4,805 |
| vector-section | 0.90 | 0.97 | 0.70 | 0.90 | 0.80 | 10,714 |

- Correct now: q010, q039, q050, q054. q053 stays partial: the NYC labeling details are now
  complete, but FDA 3-501.19 was never retrieved (a search miss, not a chunk miss). q050 also
  misses FDA 4-204.112 for the same reason.
- Baseline faithfulness covers only 3 questions: q010 and q039 declined, which have no claims.
- Cost of the extra context: 2.2x the input tokens per question. Relevance fell 0.80 to 0.70:
  more side rules from the larger sections made it into the answers (rounding rules and
  "additional nutrition information" in q039, the 41°F holding limit in q050). Faithfulness did
  not drop, so the extra text adds clutter, not invented facts.
- Caveat: these five were picked because they fail on chunks, so this shows the fix works, not
  the overall gain. The full 54-question run is needed to check the other questions don't regress.

Full run, 54 questions (2026-12-29, run `20261229-104202_judge_full-vector-section`), compared
with `20261228-162310_judge_baseline-vector`:

- Correctness 0.76 to 0.83: 36 correct, 8 partial, 4 incorrect (was 33 / 7 / 8). Faithfulness
  0.97 to 0.98. Relevance 0.67 to 0.62 (5 questions better, 10 worse: more side rules from the
  bigger sections). Citation precision 0.59 to 0.62, recall 0.67 to 0.72. Uncited claims 6 to
  13 of 290 to 321. Not-covered questions: all 6 still declined, all judged correct.
- Better: q010, q039, q050, q054 (incorrect to correct), the four wrong-chunk failures.
  q053 stays partial (FDA 3-501.19 never retrieved).
- Worse: q002 (cold holding temperature), correct to partial. Four of its five hits were
  §81.09 chunks, so the model now got §81.09 as one ~2,400-token source plus §81.18 instead of
  five chunks, and answered in one line without the exceptions (smoked fish 38°F, shell eggs
  45°F) that were in that source. Could be the single long source or answer-to-answer
  variation; one run can't tell.
- Answer input tokens: 7,600 per question on average (cap 9,000), about 2x the baseline.
- Cost at list prices: answers ~411k input tokens on Sonnet 5.5 (~$0.80) plus output (~$0.15);
  judge 467k input + 37k output on Opus 5.6 (~$2.60). About $3.60 for the run.

Remaining failures (12 of 48):

| Cause | Questions |
|---|---|
| Question words differ from the rule's words | q026, q033, q049 |
| Food Code Annex commentary ranked above the rule | q036, q051, q052 |
| One of two needed rules not retrieved | q038 (FDA 3-501.16), q053 (FDA 3-501.19) |
| Penalty table row ranked below the condition guide | q017 |
| Rule not in the indexed documents | q029 |
| Model left out a condition it had | q028 |
| Answer shortened after sections were merged | q002 |

The wrong-chunk group is gone; what is left is mostly search not finding the section at all.

### Reranking, `vector-rerank` (Dec 29)

Question first: are the missing sections in vector's top 30 at all? For most remaining misses yes:
q017 23-C rank 8, q026 rank 9, q033 rank 11, q037 rank 16, q038 FDA 3-501.16 rank 14, q050 FDA
4-204.112 rank 11, q051 rank 9 and 16, q053 FDA 3-501.19 rank 8. Not in the top 30: q049 (all
three gold sections), q052 (all three), q036's 3-501.17 and q007's 81.09. No reranker can fix those.

Change: vector search fetches 30 chunks, BAAI/bge-reranker-base (a cross-encoder that reads the
question and chunk together) re-sorts them, top 5 go on. Runs locally on the CPU, no API cost.
`--retriever vector-rerank`; `vector-rerank-section` adds the section expansion on top.

Result (runs `20261229-104759_vector-20261229`, `20261229-105527_vector-rerank-20261229`): hit@5
unchanged at 0.83, MRR 0.67 to 0.69, hit@1 0.56 to 0.60. It moves the right section up a lot for
some questions (q026 9 to 1, q017 8 to 2, q050 5 to 1, q051 9 to 4, q038 8 to 5, q053 3 to 1) and
pushes it out of the top 5 for others (q004 2 to 6, q012 2 to 6, q027 1 to 7, q036 4 to 7): 4 fixed,
4 lost. And it adds ~7.8 s per question on this laptop's CPU (vector search: 47 ms), which would
roughly triple the answer time. Not worth it as is; no judge run.

Relevance drop with sections (why the 10 answers lost points): all 10 still lead with the direct
answer, and correctness held or improved in every one. Each got one or two extra bullets for a
side rule that sits in the same section, e.g. the service-employee wage next to the waiter wage
(q023), the alarm-system rule next to the voice-communication exception (q041), the
sealed-package exception to the trans fat ban (q010). Answers were 1.1 to 2x longer. Reranking
does not touch this (it picks which sections go in, not what is in them); the prompt or the
section size limit does.

### Focus rule in the answer prompt, v2 (Dec 29)

Cause: with whole sections the model adds side rules from the same section (see above). Change:
one bullet added to the system prompt (`rag/prompts.py` `FOCUS_RULE`, on with `ANSWER_PROMPT=v2`
in .env; the default `v1` is the original prompt):

> Leave out rules for situations the question does not describe, even when they appear in the
> same source as the answer (e.g. the rules for a different job category, type of business or
> product). Still keep every exception that can change the answer for this reader, and what
> happens if they miss the requirement (e.g. what a B or C grade means).

The examples are deliberately generic, not taken from eval questions. Tested on the 11 questions
whose answers changed for the worse with sections (the 10 with lower relevance, plus q002), with
`vector-section` (run `20261229-110344_judge_focus-v2-vector-section`):

| Same 11 questions | Correctness | Faithfulness | Relevance | Citation precision | Answer length (chars) |
|---|---|---|---|---|---|
| vector, prompt v1 (Dec 28) | 0.77 | 0.99 | 0.95 | 0.62 | 385 |
| vector-section, prompt v1 (Dec 29 full run) | 0.91 | 0.98 | 0.55 | 0.82 | 683 |
| vector-section, prompt v2 | 0.95 | 0.99 | 0.64 | 0.85 | 578 |

- Relevance back up on q010, q023, q041 (to focused); q002 back to correct (exceptions kept), but
  its relevance fell to some_noise (it added the hot-holding temperature).
- Still some_noise on 7: mostly one small item each, e.g. "the sources list no later scheduled
  change" (q022, prompted by the prompt's own rule about scheduled rate changes), the A grade
  card being handed over (q013), the paid-rest offset rule (q027).
- These 11 were chosen because their relevance was high on vector and dropped, so the vector row
  is flattering here; the full run decides.

Full run with prompt v2 (run `20261229-110950_judge_full-vector-section-v2`, `vector-section`,
`ANSWER_PROMPT=v2`):

- Correctness 0.85 (37 correct, 8 partial, 3 incorrect; baseline 33 / 7 / 8, sections with v1
  36 / 8 / 4). Faithfulness 0.98, relevance 0.68 (baseline 0.67), citation precision 0.63
  (0.59), recall 0.72 (0.67). Not-covered: 6 of 6 declined. Uncited claims 4 of 301.
- No question scores lower on correctness than on the baseline. q002 is correct again. q017 moved
  to partial (it now gives the 04L penalty range but not the per-level fines).
- Answer input ~7,700 tokens per question; median answer time 2.5 s; ~$3.60 for the run.
- Meets the proposed scorecard (correctness >= 0.85, faithfulness >= 0.95, relevance and
  citation precision not below baseline, 6/6 declines), but only just, on the same 54 questions
  the prompt line and section limits were tuned on. Not separated yet: how much comes from the
  prompt alone (vector + v2 not run). Still failing: q026, q033, q049 (search misses).
