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

### New document: full NY hospitality wage order, 12 NYCRR Part 146 (Dec 29)

Cause: q029 (payroll record retention) can only give the federal 3 years (29 CFR 516.5); the
only NY file indexed was the wage rate summary. Change: added the full order (`12 NYCRR 146`,
NYSDOL CR 146 (09/24), https://forms.labor.ny.gov/WP/CR146.pdf, jurisdiction `us-ny`): 42
sections, 81 chunks (3,355 chunks in total), HNSW reindexed. §146-2.1(a): payroll records kept
"for at least six years"; 6 years also for pay-notice acknowledgments (146-2.2(c)) and tip pool
and gratuity records (146-2.17, 146-2.18). Its 2026 rates (146-1.2, 146-1.3, 146-1.7) match
the summary sheet; it also lists every earlier rate since 2016. No retrieval tuning.

Search-only eval, 54 questions (runs `*_before-part146-*` and `*_after-part146-*`):

| | hit@1 | hit@5 | hit@10 | MRR |
|---|---|---|---|---|
| vector, before | 0.56 | 0.83 | 0.92 | 0.67 |
| vector, after | 0.46 | 0.83 | 0.90 | 0.61 |
| vector-section, before | 0.56 | 0.85 | 0.92 | 0.68 |
| vector-section, after | 0.46 | 0.85 | 0.90 | 0.62 |

- The drop is mostly the new order outranking the gold on NY wage and tip questions where it is
  a correct source the gold does not list yet: q022 (146-1.2), q023 (146-1.3), q024 (146-2.14
  to 2.17, NY tip pool rules, first gold now rank 5). Noise: q027 (146-1.6 spread of hours above
  the federal break rule), q028 (146-2.11 learner rates). q026 (lunch break) fell from rank 9
  to out of the top 10 (146-2.8 meals). q047 (not covered, sales tax) now tops with 146-1.9 meal
  credits.
- q029 itself: 146-2.1 ranks 14 for "How long must I keep payroll records?" (all of the top 6
  are 29 CFR 516). Asking "... in New York?" puts it at rank 1. So the document is in, but the
  question as written does not find it.
- App answer for q029 (vector-section, v2, one paid call): "at least 3 years" [516.5], 2 years
  for time cards [516.6], confidence high. No mention of New York. Not judged yet.

### City picker; the city is added to the search text (Dec 29)

Cause: the city filter already limited search to NYC + NY State + federal, but nothing in
"How long must I keep payroll records?" points at New York, so federal 29 CFR 516 ranked
first and the stricter NY rule (12 NYCRR 146-2.1) 14th. Change: the UI has a city picker
again (New York City only, the default) and sends its jurisdiction to `/ask`. The search
then embeds the question with the city added when the question does not name it
(`rag/retrieval.py search_text`: "... payroll records in New York City?"). One search, one
answer; the prompt still gets the question as typed. The eval (`run_eval`), the judge and
`python -m rag.chain` use the same rule; `run_eval --no-city` turns it off for comparison.

Search-only eval, vector-section, 54 questions, 48 scored (runs `*_city-off-vector-section`
and `*_city-on-vector-section`):

| | hit@1 | hit@5 | hit@10 | MRR | recall@5 |
|---|---|---|---|---|---|
| question as typed | 0.46 | 0.85 | 0.90 | 0.62 | 0.73 |
| city added | 0.56 | 0.75 | 0.79 | 0.65 | 0.66 |

- Gained (first gold rank before -> after): q001 3->1, q005 4->1, q006 2->1, q012 2->1,
  q017 5->2, q021 3->2, q050 5->1, q052 none->1, q053 3->1, q038 6->5.
- Lost: q025 2->none ("under federal law": 12 NYCRR 146 tip sections fill the top 5),
  q027 2->none and q028 2->none (NY wage order sections crowd out 29 CFR 785), q014 2->none
  (grade score: Appendix 23-C and NY wage docs), q035 4->none and q036 3->none (NYC
  Article 81 crowds out the FDA Food Code), q034 1->3, q042 3->4, q051 9->8.
- q029: 146-2.1 moves from rank 14 to rank 1. The gold still lists only 29 CFR 516, so
  the metric shows q029 as 1->2 although this is the fix.
- Also tried, free: merging the two searches (as typed + with city, RRF) gave hit@5 0.81,
  MRR 0.63, but 146-2.1 only reached rank 8, so q029 stays unfixed. Not kept.
- App answer for q029 (vector-section, v2, one paid call, through the UI): "at least six
  years" [12 NYCRR 146-2.1], federal 3 years [516.5] and 2 years [516.6] noted as shorter,
  tip pool records six years [146-2.17], confidence high. Not judged yet.
- Display only: the page now numbers cited sources 1, 2, 3 in the order the answer cites
  them (they showed the chunk's place in the prompt, e.g. [3] [4] [1]). Traces, eval and
  judge keep the model's numbers.
- Also tried, free: keep the 5-chunk search on the question as typed and append the best
  1 or 2 new sections from the search with the city added (nothing found before is pushed
  out). Right section among what the model gets, 48 scored (section level, so plain is
  40/48 here):

  | | right section | sections sent (avg) | ~input tokens of sources (avg, chars/4) | q029 146-2.1 |
  |---|---|---|---|---|
  | as typed, k=5 / 6 / 7 | 40 / 40 / 40 | 3.6 / 4.2 / 4.8 | 4,400 / 5,100 / 5,700 | not found |
  | city added, k=5 / 6 / 7 | 35 / 36 / 36 | 3.3 / 3.7 / 4.2 | 4,900 / 5,500 / 6,300 | 1st |
  | as typed + 1 city section | 42 | 4.6 | 5,800 | 6th (last) |
  | as typed + 2 city sections | 42 | 5.4 | 7,000 | 6th |

  +1 gains q017 and q052 and loses nothing; +2 adds ~1,300 tokens for no further gain.
  Not built into the app yet (default still: city added). Untested: whether the model uses
  146-2.1 when it comes 6th rather than 1st (needs one paid q029 call).

### Dataset change: q029 expected answer (Dec 29)

Shruti approved a new q029 expected answer now that 12 NYCRR 146 is indexed: "Keep them 6
years. New York requires at least 6 for payroll records (12 NYCRR 146-2.1), stricter than
federal: 3 years for payroll records and 2 for time cards and wage rate tables." Gold now
adds `12 NYCRR 146` 146-2.1 (after 516.5, 516.6); tag `partial_coverage` replaced by
`needs_both`. Runs before this change scored q029 against the 3-year "partly covered" answer and
gold without 146-2.1, so q029's retrieval and correctness scores are not directly comparable
across it. q022 to q024 unchanged (adding 146 to their gold not confirmed).

### Parser: parts with no numbered headings get their own sections (Dec 29)

Cause: `ingest/parse.py` started a new section only at a numbered heading, so any text with
none was filed under the last heading before it. A thermometer answer cited "Annex 3
8-501.20, pp. 559-615": that section ran pp. 559-682 (293k chars) and held all of Annex 4, 5,
6 and most of Annex 7. Same pattern: Food Code 8-501.40 held the index (pp. 194-248), Annex 7
6-501.110 held the Summary of Changes (pp. 708-731), Annex 2 7-206.11 held "Supporting
Documents" (pp. 321-345), ADA 1010.1 held the ADA index (pp. 256-279). In Annex 7 the
"3-501.12 ..." lines are references listed under inspection-report items, so they became
fake sections ("Annex 7 3-501.12 ... Slacking"). Other documents had no such sections.

Change: a new part in the running header (Annex N, Index, Summary of Changes) starts a
section named after it (e.g. "Annex 5", heading "Conducting Risk-Based Inspections"). New
`parts:` option in `data/sources.yaml`: Annex 7 splits on its bold FORM / Guide / Chart titles
and Guide 3-B's items ("Annex 7 Guide 3-B item 36", "Thermometers provided and accurate."),
Annex 2 on its bold headings, the Food Code and ADA indexes are left out (page numbers, not
rules), Summary of Changes is one section. Tests: `tests/test_parse.py`. Only the Food Code
(896 -> 936 sections) and ADA (1,020, 1010.1 back to 1 page) changed; checked line by line,
no text lost except the two indexes and three blank FORM 1-D fields. Known gap: Guide 3-B
item 7 starts mid-line in the PDF, so it stays inside item 6. Re-indexed both: chunks
3,314 in total (Food Code 1,501, ADA 1,066).

Search-only eval, vector-section, 54 questions, 48 scored. Before runs `20261229-121407` /
`121428`, after `121748` / `121817`. run_eval.py changed in between (the default now scores
the question as typed and adds `hit@sent`, 1 city section on top), so only the city-off rows
are like for like; the old index is gone, so the before cannot be rerun on the new script.

| | hit@1 | hit@5 | hit@10 | MRR | recall@5 | hit@sent |
|---|---|---|---|---|---|---|
| city off, before | 0.46 | 0.85 | 0.90 | 0.62 | 0.73 | - |
| city off, after | 0.48 | 0.85 | 0.90 | 0.63 | 0.72 | - |
| default, after (as typed + 1 city section) | 0.48 | 0.85 | 0.90 | 0.63 | 0.72 | 0.88 |

- q006 2->1, q051 9->8, q035 4->5. recall@5 drop is q029 only (gold gained 146-2.1 between
  the runs, see the dataset change above), not the parser.
- The swallowed "Annex 3 8-501.20" chunk was in the top 5 of 7 questions (q006, q007, q036,
  q037, q051, q052, q053). Those places now go to "Annex 5" or the matching Guide 3-B item,
  e.g. q051 (thermometers) gets "Annex 7 Guide 3-B item 36", so citations name the real part.
- Every eval gold section still exists under the same name (run_eval reported no missing gold).

### Default changed: question as typed + 1 city section (Dec 29)

Chosen by Shruti over "city added" because it pushes nothing out. `rag/retrieval.py
answer_search`: the top 5 for the question as typed (vector-section), then the best section
a second vector search with the city named finds that is not already there, expanded to its
section and sent 6th. Nothing is added when the question names its city. Chain, judge,
`rag.chain` and `run_eval` all use it. `run_eval` now scores hit@k and MRR on the question
as typed and adds hit@sent: a gold section among what the app sends (top 5 + city section).

Measured after the section-name re-index was final (3,314 chunks), runs
`*_city-section-on` and `*_city-section-off`, 48 scored:

| | hit@1 | hit@5 | hit@10 | MRR | hit@sent |
|---|---|---|---|---|---|
| top 5 only (`--no-city`) | 0.48 | 0.85 | 0.90 | 0.63 | 0.83 |
| top 5 + city section (default) | 0.48 | 0.85 | 0.90 | 0.63 | 0.88 |

Agrees with the section-name session's run `20261229-121817` (hit@sent 0.875). q029's gold
now includes 146-2.1 (dataset updated by Shruti's approval).

App answer for q029 (one paid call, sources 516.5, 516.6, 516.7, 516.24, 516.2, then
146-2.1 sixth; 5,259 input tokens): "Keep weekly payroll records for **at least six years**
under New York's wage rules [146-2.1]. This is longer than the federal minimum of 3 years
[516.5], so the New York period is the one to follow." Confidence high. So the NY rule is
used although it comes last. It no longer mentions the 2-year time card rule. Not judged.

UI, same day: bullet markers are now set explicitly in CSS (Shruti saw a list with no
bullets in a dark page; the same saved answer showed bullets in Chromium light and dark),
and named sections are no longer labelled with § ("FDA Food Code, Annex 5", not "§Annex 5").

## Holdout set (Dec 29)

11 questions written by Shruti (`eval/holdout.jsonl`, h01 to h11), kept out of the 54 and never
used for tuning. Expected answers drafted from the rule text and reviewed by Shruti before the run.
Run `20261229-123005_judge_holdout`: defaults (`RETRIEVER=vector-section`, `ANSWER_PROMPT=v2`),
answers by Sonnet 5.5, Opus 5.6 judge. Run with
`python -m eval.judge --dataset eval/holdout.jsonl --label holdout`.

| Set | Faithfulness | Cited support | Correctness | Relevance | Citation precision | Citation recall |
|---|---|---|---|---|---|---|
| 7 answerable | 0.94 | 0.98 | 0.57 | 0.64 | 0.36 | 0.31 |

Not covered (h01, h03, h04, h06): 4 of 4 declined, all judged correct. Answerable: h02, h07, h11
correct; h05, h10 partial; h08, h09 incorrect. No confident wrong answers: both incorrect
answers were wrong refusals. Cost: judge 96k in / 6k out (about $0.51), answers about $0.17
(estimated, not logged), so about $0.70.

| Cause | Questions |
|---|---|
| Neighbouring section missing (208.1 found, the Table 208.2 numbers not) | h05 |
| Annex commentary ranked above the rule (Annex 3 3-201.11, not 3-201.11(B) or §81.17) | h10 |
| Question words differ from the rules ("benefits"; no wage-order pay section retrieved) | h09 |
| Model refused although it had part of the answer (146-1.7 and 146-1.8 retrieved) | h08 |

The not-covered answers gave none of the closest related rules (h03: §81.15 certificate holder
on site; h06: ADA 226.1), which the judge did not penalise. 54-question scores are above, not
comparable: this set has 4 not-covered questions out of 11 and was not seen before.
- Later the same question was answered with one sentence citing [1] while citation_ids was
  [1, 3, 6] (trace 17:29 UTC), so the page listed three sources and no bullets. The model
  wrote no bullets; nothing was dropped. Display fix: Sources lists only sources whose [n]
  is in the text. Prompt unchanged.

## Free analysis: which general fixes could lift both sets (Dec 29)

Goal from Shruti: correctness >= 0.85 on every question set, not only the 54. Search-only, no
answers or judge. Metric: of each question's gold sections, how many are among the sources the
app would send the model (section level). "any" = at least one gold sent, "all" = every gold
sent, recall = share of gold sent. Script and outputs kept outside the repo (scratchpad
`exp.py`, `exp2.py`, `rewrite.py`); nothing in `rag/` changed yet.

Baseline = today's default (top 5 as typed + 1 city section, vector-section).

| Variant | 54: any / all / recall | holdout (7): any / all / recall | ~tokens of sources |
|---|---|---|---|
| default | 42 / 30 / 0.75 | 5 / 1 / 0.38 | 5,350 / 4,330 |
| A. send the rule instead of its Annex commentary | 44 / 32 / 0.78 | 6 / 2 / 0.50 | 4,560 / 3,750 |
| A'. send the rule as well as the commentary | 44 / 32 / 0.78 | 6 / 2 / 0.50 | 5,600 / 4,630 |
| B. follow references in the sources (up to 2) | 44 / 33 / 0.80 | 5 / 1 / 0.43 | 6,620 / 5,530 |
| A + B | 45 / 33 / 0.80 | 6 / 2 / 0.55 | 5,760 / 4,860 |
| C. small-model rewrite, +1 section (v2 prompt) | 45 / 32 / 0.81 | 5 / 1 / 0.38 | 6,320 / 4,910 |
| A + B + C | 46 / 35 / 0.84 | 6 / 2 / 0.55 | 6,720 / 5,440 |
| A + B + C, +2 rewrite sections | 46 / 36 / 0.85 | 6 / 2 / 0.55 | 7,450 / 5,860 |
| rewrite only (replaces the question) | 38 / 28 / 0.69 | 2 / 1 / 0.21 | worse, not kept |

What each fix does, and what it changed (no question lost a gold section under A, B or C):

- **A. Rule, not commentary.** The FDA Food Code repeats most section numbers in Annex 3
  ("Annex 3 3-201.11"), which explains why a rule exists but does not state it. Its wording is
  close to plain questions, so it often outranks the rule. Fix: when an "Annex N X" section is
  picked and section X exists in the same document, send X in its place. Gains: q001, q037,
  q050, q051, h07, h10. Also sends ~15% fewer tokens. Sending both (A') finds the same gold for
  ~1,000 more tokens.
- **B. Follow references.** Rules point at each other ("in accordance with Table 208.2",
  "§81.09"). Fix: if a sent section names another section of the same document that exists,
  send it too (at most 2). Gains: q001, q021, q036, q037, q038, h05 (208.2 is the parking
  table). +~1,200 tokens.
- **C. Rewrite into rule wording.** Haiku 5.5 rewrites the question in formal terms ("lunch
  break" -> "bona fide meal period"); the search as typed keeps its places and the best new
  section from the rewritten search is added. First prompt (v1) let Haiku add section numbers
  from its own memory (q026 rewrite named "29 CFR 785.19"), which is not a fair test, so v2
  forbids section numbers. v2 gains on top of A + B: q025, q026, q038 (v1 also had q033).
  Holdout: no gain (h09 "benefits" stays vague after rewriting). Cost of both rewrite runs for
  all 65 questions: $0.0063 (27k in, 7k out).
- Not fixable by search: h08 (146-1.7 and 146-1.8 were sent, the model still declined) and
  q049, q033, q026 declines. This needs fix D, a prompt line: answer the part the sources
  support and say what is missing. Testing it needs paid answer calls.

Ranked by questions each could help (search level only; correctness still to be judged):

| Fix | Could help | Cost per question | Risk |
|---|---|---|---|
| A. rule instead of commentary | 6 (q001, q037, q050, q051, h07, h10) | free, fewer tokens | loses Annex "why" text |
| B. follow references | 6 (q001, q021, q036, q037, q038, h05) | free, +~1,200 tokens | noise on not-covered |
| D. answer the supported part | 4 to 5 (h08, q049, q033, q026, h09) | free at run time | confident partial answers |
| C. rewrite | 3 (q025, q026, q038) on the 54, 0 holdout | ~$0.0001 + one extra call | tuned on the 54's misses |

Caveats: the 54-question 0.85 was judged before the parser fix and the city section, so
today's default has not been judged on the 54. Gold sent is necessary, not sufficient: q036,
q052, q053 already had a gold section and still scored 0.5. Tests spent so far: $0.0063 of the
$1.50 Shruti approved.

### Fix A built: rules in place of annex commentary (Dec 29)

`rag/retrieval.py rules_not_commentary`: a chunk from "Annex N X" (FDA Food Code) is swapped
for the first chunk of rule X in the same document, when X exists, before the chunks are
expanded to sections. Applied to the top 5 and to the city section; annex parts with no rule
of the same number (Annex 5, Annex 7 Guide 3-B items) stay. `run_eval` gained `--dataset`.

Search-only, vector-section, default (top 5 + city section). Runs `*_beforeA-*` /
`*_fixA-rules-*` (before = same code with the swap turned off):

| Set | hit@1 | hit@5 | MRR | recall@5 | hit@sent |
|---|---|---|---|---|---|
| 54, before | 0.48 | 0.85 | 0.63 | 0.72 | 0.88 |
| 54, after | 0.54 | 0.92 | 0.69 | 0.76 | 0.92 |
| holdout, before | 0.14 | 0.71 | 0.39 | 0.38 | 0.71 |
| holdout, after | 0.14 | 0.86 | 0.43 | 0.50 | 0.86 |

- First gold rank, before -> after: q001 3->2, q005 4->3, q017 5->4, q036 3->1, q037 none->1,
  q038 6->5, q050 5->4, q051 8->1, h07 1->1 (second gold added), h10 none->4. Nothing got worse.
- q038: 3-501.16 is 5th but not sent (hit@sent 0): the section budget runs out before it.

### Fix B built: follow references in the sources (Dec 29)

`rag/retrieval.py with_references`, called at the end of `answer_search` for section
retrievers: a section named in the sent text ("Table 208.2", "§81.09", "Section 5-04", "in
accordance with 3-501.16") that exists in the same document is sent too, in order of
appearance, at most 2 (`MAX_REFERENCES`). Before = fix A only (runs `*_beforeB-*`), after =
A + B (`*_fixB-refs-*`). hit@k and MRR are unchanged by design (B only adds after the
search); recall@sent = share of each question's gold sections among the sources sent.

| Set | recall@sent | all gold sent | sources sent (avg) |
|---|---|---|---|
| 54, A only | 0.78 | 32 / 48 | 4.4 |
| 54, A + B | 0.80 | 33 / 48 | 5.5 |
| holdout, A only | 0.50 | 2 / 7 | 5.5 |
| holdout, A + B | 0.55 | 2 / 7 | 6.5 |

- Gains: q021 (5-04 term), q038 (81.09), h05 (208.2, the parking table). Nothing lost. In the
  free analysis B also helped q001, q036, q037, which A now covers.
- Fix A alone, by the same measure: 54 0.75 -> 0.78 (all gold 30 -> 32), holdout 0.38 -> 0.50.
- Not-covered questions got extra, unrelated sections in 5 of 10 (q046, q048, h04, h06); the
  graded run must check they are still declined.

### Fix D: answer the part the sources support (prompt v3, Dec 29)

`rag/prompts.py ANSWER_SYSTEM_V3` = v2 with the "not covered" bullet replaced (`PARTIAL_RULE`):
if the sources answer part of the question, or set rules for the thing asked about that settle
it, answer from them with confidence "partial" and say in one sentence what is not covered;
decline only when no source helps. Not the default: `ANSWER_PROMPT=v2` in .env stays.

Graded holdout with A + B + v3 (run `20261229-140310_judge_holdout-AB-v3`):

| Holdout | Faithfulness | Correctness | Relevance | Citation precision | Declined (not covered) |
|---|---|---|---|---|---|
| before (`123005`, default, v2) | 0.94 | 0.57 | 0.64 | 0.36 | 4 / 4 |
| A + B + v3 | 0.99 | 0.71 | 0.64 | 0.50 | 3 / 4 |

- Correctness per question, before -> after: h08 0 -> 0.5 (D: now gives the uniform pay
  rules; still misses the clean outer garments rule, which is not sent), h10 0.5 -> 1.0 (A: rule
  3-201.11 sent in place of its annex), h02, h07, h11 stay 1.0, h05 stays 0.5 (B sent Table
  208.2 and the answer now gives the counts, but the van-space rule 208.2.4 is missing),
  h09 stays 0 (still declined: no wage-order pay section is found for "benefits").
- Got worse: h01 ("5 C's of food safety") was answered with the FDA's five risk factors as
  the "closest match", confidence partial. The judge scored it correct, but it breaks the rule
  that not-covered questions are declined. Cause: fix D. Change: one more clause in
  PARTIAL_RULE, "do not offer a different list, term or rule as a stand-in for the one asked
  about". With it, all 10 not-covered questions (q043 to q048, h01, h03, h04, h06) were
  declined (answers only, not judged; scratchpad `notcovered_v3.json`). h08 and h10 were
  graded before that clause was added.
- Still at 0.71, under 0.85. The remaining gaps are h05 (one more section), h08 (food code
  clothing rule not found) and h09 (wording).
- 54-question set, 5 questions graded with A + B + v3 (run `20261229-140650_judge_54-affected-AB-v3`,
  before = `110950`, which predates the parser fix and city section):

  | Q | correctness | relevance | confidence | input tokens |
  |---|---|---|---|---|
  | q033 | 0 -> 0 | 1.0 -> 0 | not_found -> partial | 8,839 -> 11,678 |
  | q036 | 0.5 -> 0.5 | 0.5 -> 0 | high -> partial | 7,448 -> 10,490 |
  | q038 | 0.5 -> 0.5 | 1.0 -> 0.5 | partial -> partial | 4,669 -> 11,386 |
  | q049 | 0 -> 0.5 | 1.0 -> 0.5 | not_found -> partial | 9,975 -> 15,818 |
  | q051 | 0.5 -> 0.5 | 0.5 -> 0.5 | partial -> partial | 6,475 -> 6,464 |

  Only q049 gained (fix D: now says HACCP records are the ones to keep). Got worse:
  relevance on q033, q036, q038, q049. Cause: mostly fix D. Instead of declining, the model
  now writes a "partial" answer padded with nearby rules (q033: accessible-route rules, no 5%
  figure; q036: reduced-oxygen and sous vide limits, not the 7-day rule). A and B also send
  more text (q038 +6,700 tokens). q036: 3-501.18 points to "¶ 3-501.17(A)", which the
  reference pattern does not catch, so B missed it; q033's 226.1 is still not found.

Cost of this work (list prices; answer output tokens estimated): rewrite trials $0.006;
holdout graded pass $0.80 (judge 110k in / 7k out = $0.58, answers 100k in = $0.20 plus
output); not-covered answers $0.22 (106k in); 5 questions of the 54 graded $0.45 (judge 60k
in / 5k out, answers 56k in). Total about $1.48 of the $1.50.
A full graded run now costs more than before because sources grew: about $4.90 for the 54
and $1.00 for the holdout (~$0.09 a question).

Where this leaves the goal: holdout correctness 0.57 -> 0.71, not 0.85. Fixes A and B (search)
showed no losses anywhere. Fix D lifted h08 and q049 but costs relevance (scorecard needs
>= 0.67) and needed an extra clause to keep declines; keep it off the default until reworked.

## Larger embedding model: bge-base-en-v1.5 (Dec 29, search only, free)

Cause tested: the remaining misses (h09 "benefits", q033 "tables", q026 "lunch break", q049)
are wording gaps, and the app embeds with bge-small-en-v1.5 (384 dims), the smallest of its
family. `scripts/embed_alt.py BAAI/bge-base-en-v1.5` embedded the same 3,314 chunks
(`chunks.content`, exactly what the app's index embedded) into a separate table,
`chunk_vectors_bge_base` (768 dims, HNSW cosine); the app's index is untouched.
`scripts/compare_embeddings.py` runs the app's own `answer_search` (vector-section, fixes A
and B, city section) with only the model and table swapped. Fair setup: bge-base v1.5 uses the
same query instruction as bge-small ("Represent this sentence for searching relevant
passages: ", queries only), vectors normalized, cosine distance, hnsw.ef_search 200, chunks
within its 512-token limit (same tokenizer).

| Model | 54: any / all / recall | holdout: any / all / recall | search per question (median) |
|---|---|---|---|
| bge-small (app) | 45 / 33 / 0.80 | 6 / 2 / 0.55 | 185 ms / 192 ms |
| bge-base | 43 / 32 / 0.80 | 6 / 1 / 0.48 | 206 ms / 249 ms |

- Gained: q026 (785.19, meal periods), q025, q028, q051, q053, h11.
- Lost: q014 and q037 (no gold sent any more), q001, q007, q021, h05 (208.1), h07.
- Of the four wording targets only q026 is found; h09, q033 and q049 are still missed.
- Cost: model download 419 MB (Hugging Face cache), re-embedding 9 min 20 s on the CPU
  (169 ms a chunk), HNSW index 1 s, table 26 MB, peak memory 1.6 GB.
- Not promising, so bge-large (1,024 dims, ~1.3 GB, ~3x slower to embed) was not tried. The
  app is not switched; the table can be dropped with `DROP TABLE chunk_vectors_bge_base`.

### Reference matcher: Food Code paragraph signs (Dec 29)

Cause: q036's sent rule 3-501.18 points to "¶ 3-501.17(A)" (the 7-day limit), and the
pattern did not know "¶". The Food Code cites other sections with "¶" (185 times), "¶¶"
(48), "§§" (40) and "Subparagraph" (41). Change: `REFERENCE` in `rag/retrieval.py` accepts
those too. Still at most 2 references per answer. Search only, bge-small, fixes A and B:

| | 54: any / all / recall | holdout: any / all / recall |
|---|---|---|
| before | 45 / 33 / 0.80 | 6 / 2 / 0.55 |
| after | 45 / 34 / 0.81 | 6 / 2 / 0.55 |

- Gained: q036 (3-501.17 now sent). No gold section lost. With the 2-reference limit, a "¶"
  reference earlier in the text can take the place of a later one: other sections sent
  changed for q005, q006, q007, q035, q049, q052, q053 (none of them gold). Not-covered
  questions unchanged. Search time +20 ms.

## Haiku as a cheaper judge (Dec 29)

Re-graded saved answers with `--judge-model claude-haiku-5-5` (same prompt and scales, no new /ask calls):
holdout `20261229-123005` -> `20261229-141949_judge_haiku-holdout`, vector baseline `20261228-162310` ->
`20261229-142107_judge_haiku-baseline-vector`. 65 answers, judge cost about $0.08 (Opus on the same 65: $2.43).

| measure (answerable) | Opus | Haiku | mean gap per answer |
|---|---|---|---|
| faithfulness | 0.97 | 0.96 | 0.04 |
| cited_support | 0.97 | 0.97 | 0.03 |
| correctness | 0.74 | 0.72 | 0.07 |
| relevance | 0.66 | 0.60 | 0.08 |

- Correctness label matches Opus on 57 of 65. Haiku stricter on 5 (h11, q005, q020, q021 correct -> partial; q029 partial -> incorrect),
  more generous on 3 (q036 partial -> correct; q050, q054 incorrect -> partial). No incorrect answer was called correct.
- Hand grades: 7 of 8 match (q029: hand partial, Haiku incorrect). Note the hand grades were of earlier answers to the same questions.
- Haiku applies the subtler rubric rules less reliably: q050 it listed a contradiction yet said partial; q054 it counted
  background (what the duty is) as a usable answer; q036 it listed a missing fact yet said correct.

## Small-model rewrite, retested with fixes A and B (Dec 29, search only)

Same rewrites as the free analysis (Haiku 5.5, prompt v2 that forbids section numbers, cached
in the scratchpad `rewrites_v2.json`, so no new rewrite calls). Each question's rewrite is
searched once more (vector, annex swap) and the best section not already sent is added after
everything else. Compared with today's defaults (A, B incl. "¶", city section):

| Set | any gold | all gold | recall@sent | ~tokens of sources (avg) |
|---|---|---|---|---|
| 54, defaults | 45 / 48 | 34 / 48 | 0.81 | 6,230 |
| 54, + rewrite section | 46 / 48 | 36 / 48 | 0.86 | 7,070 |
| holdout, defaults | 6 / 7 | 2 / 7 | 0.55 | 5,110 |
| holdout, + rewrite section | 6 / 7 | 2 / 7 | 0.60 | 5,680 |

- Gained: q025 (531.56), q026 (785.19), q038 (3-501.16), q052 (3-501.16), h11 (2-201.12).
  Lost: none (it only adds a section).
- Wording targets: q026 found; q033 (226.1), q049 (81.06, 8-103.12, 8-201.14) and h09
  (146-1.4 to 146-1.7) still not found.
- Not-covered questions: 8 of 10 get one more section (q044 21 CFR 101.11, q045 81.03, q046
  101.10, q047 Appendix 23-C, q048 81.17, h03 785.5, h04 146-2.10, h06 206.2.5), +90 to
  +2,150 tokens; q043 and h01 unchanged. Whether they are still declined is untested (no
  graded run).
- Added time: one Haiku call, 0.87 to 1.14 s (3 timed calls), plus one vector search (~30 ms).
  Cost: about $0.00005 a question (3 timed calls: 676 in / 179 out = $0.00016).
- Not built into the app. It loses no question, but finds only 1 of the 4 wording targets,
  adds an API call and a second of wait to every question, and sends more unrelated text to
  not-covered questions. Shruti decides.

## State at the end of the search work (Dec 29)

Defaults (`.env`, `app/config.py`): `RETRIEVER=vector-section`, `ANSWER_PROMPT=v2`,
embedding bge-small-en-v1.5, answers `claude-sonnet-5-5`, judge `claude-opus-5-6`.
`answer_search` = top 5 for the question as typed, annex commentary swapped for its rule (A),
expanded to sections, + 1 city section, + up to 2 referenced sections (B, incl. "¶", "§§",
"Subparagraph"). Not on by default: prompt v3, the rewrite, bge-base (table dropped).

Search only (runs `*_final-defaults-*`): 54 questions hit@5 0.92, MRR 0.69, hit@sent 0.94;
holdout hit@5 0.86, MRR 0.43, hit@sent 0.86.

Graded: 54 questions 0.85 (`110950`, before the parser fix, city section, A and B);
holdout 0.71 with A + B + v3 (`140310`); no graded run of the defaults as they are now
(A + B + v2). Tests: 12 passed (new `tests/test_references.py`). Spent on tests today: about
$1.48 of the $1.50.

## Holdout set 2 (Dec 29)

`eval/holdout2.jsonl`, 20 new questions from Shruti (h12-h31), expected answers approved by her before the run.
**h29 (pet dogs in outdoor dining) was left out before the run**: NYC Health Code Chapter 32 "Dining with Dogs" allows
it under conditions, but that chapter is not loaded and §81.25 does not refer to it, so the expected answer could only
say "no". Re-add h29 once Chapter 32 is loaded. Run `20261229-144707_judge_holdout2` (19 questions, Opus judge,
vector-section, answer prompt v2, nothing tuned). Cost about $1.50 (judge 197k in / 12k out = $1.03; answers 180k
input tokens ≈ $0.36 plus output, estimated).

| set | answerable | C / P / I | faith | c.sup | corr | relev | c.pre | c.rec |
|---|---|---|---|---|---|---|---|---|
| all | 14 | 3 / 4 / 7 | 0.95 | 0.95 | 0.36 | 0.61 | 0.18 | 0.24 |
| overlap with earlier questions (tag `overlap`) | 9 | 3 / 3 / 3 | 0.96 | 0.97 | 0.50 | 0.50 | 0.26 | 0.34 |
| new topics (tag `new_topic`) | 5 | 0 / 1 / 4 | 0.90 | 0.89 | 0.10 | 0.80 | 0.04 | 0.07 |

Not covered (h24, h26, h27, h28, h30): 5 of 5 judged correct (4 declined outright, h30 said "not required, here is how to
store one"). No confident wrong answer: every "high" confidence answer was graded correct or partial.

Failures by cause:
- Rule never retrieved, app declined (wrong refusal): h13 overtime (146-1.4, 146-3.2; h09 missed 146-1.4 too),
  h15 raw meat (3-302.11, 81.07), h20 inspector documents (list spread over 5 sections; only 3 chunks came back).
- Rule partly retrieved, model still declined: h23 (146-1.8 retrieved, 146-2.7 deductions not), h25 (ADA 405.1 ramps
  retrieved, 303.4 / 206.4.1 not).
- Wrong section retrieved, answer hedged with no usable yes/no: h18 chemicals (81.17(g), 7-201.11 missing),
  h21 A grade and fine (23-05 missing; got 23-07 grading).
- Partial, one needed source missing: h16 (81.43(b) notify, 8-404.11), h17 (81.03(ii) definition: definition
  chunk missed again, like q054), h19 (FC 2-201.11 cover-plus-glove), h14 (no caveat that NYC's Article 11 is not loaded).
- Grades worth a second look: h18 (answer gave §81.07 "not stored under or near contamination", may deserve partial),
  h21 (correctly says NOVs can still be heard after an A; may deserve partial), h31 (correct, but "a cashier who helps
  prepare food is acting as a food employee" was marked unsupported).

## Search diagnostics after holdout2 (Dec 29, free, no API calls)

Holdout2 (`eval/holdout2.jsonl`, run `20261229-144707_judge_holdout2`) scored correctness 0.36
on its 14 covered questions. All three sets now count as development questions (54, 11, and 19
without h29). Script: `scripts/search_diagnostics.py basics | ranks | sizes | no_annex | budget`;
per-question ranks in `eval/runs/search_diagnostics.json`. App defaults unchanged.

### Basics: no mistake found

- Every chunk has an embedding (3,314); every vector has norm 1.0000.
- Re-embedding all chunks now gives the stored vectors (lowest cosine 1.0000): nothing stale
  after today's re-indexing.
- Documents are embedded without the bge query instruction, questions with it ("Represent this
  sentence for searching relevant passages: "), as bge v1.5 expects.
- No chunk exceeds bge-small's 512 tokens (max 501 including the 2 special tokens; median 182).
- HNSW (ef_search 200) with the jurisdiction filter returns exactly the exact-search top 10 on
  all 84 questions.
- Every gold source is indexed.
- What is embedded: `chunks.content` already starts with the document, section number and
  heading ("FDA Food Code 3-302.11 Packaged and Unpackaged Food - Separation ..."), so adding
  them is not a change to test.

### Where the missed gold sections rank (exact search, default jurisdiction filter)

61 gold sections are not sent today (default: top 5 + city section + references). Rank of
their best chunk among all chunks in the question's layers:

| Chunk rank | Gold sections | Examples |
|---|---|---|
| 6 to 30 | 19 | q026 785.19 (14), q033 226.1 (11), h13 146-1.4 (14), h05 208.2.4 (23), h23 146-2.7 (7) |
| 31 to 100 | 22 | h15 3-302.11 (51), h18 7-201.11 (36), h08 2-304.11 (74), h22 23-06 (65) |
| over 100 | 20 | q049 8-103.12 (948), h09 146-1.4 (3,231), h16 81.43 (898), h20 81.04 (1,359) |
| not indexed | 0 | |

What ranks above them, most often: FDA Food Code annex text (Annex 3 commentary, Annex 5
inspection guidance, Annex 7 Guide 3-B items and forms) for Food Code and NYC health
questions, and 29 CFR 531 / 516 sections for NY wage questions (h13 overtime: 531.60, 531.27,
516.21 above 146-1.4). The deep misses are questions that need several rules from different
documents (h20 "documents for an inspector" needs 5 NYC sections) or whose words do not
appear in the rule (h09 "benefits").

### Sending more results (fixes A and B and the city section on)

"all" = questions with every gold section sent; tokens = average sources per question
(chars / 4). The 9,000-token section budget caps growth after k=10.

| Option | 54 (48) all | holdout (7) all | holdout2 (14) all | tokens (54 / h / h2) |
|---|---|---|---|---|
| vector, k=5 (today) | 34 | 2 | 2 | 6,230 / 5,110 / 5,450 |
| vector, k=10 | 35 | 2 | 3 | 9,270 / 8,000 / 8,140 |
| vector, k=15 | 38 | 2 | 4 | 10,570 / 9,490 / 10,200 |
| vector, k=20 | 38 | 2 | 4 | 11,150 / 10,650 / 11,400 |
| hybrid, k=5 | 33 | 2 | 1 | 6,550 / 4,890 / 6,310 |
| hybrid, k=10 | 38 | 2 | 5 | 9,450 / 8,410 / 8,850 |
| hybrid, k=15 | 39 | 2 | 5 | 10,620 / 10,060 / 10,470 |
| hybrid, k=20 | 41 | 2 | 5 | 11,260 / 11,420 / 11,240 |
| vector without annex chunks, k=5 | 35 | 1 | 2 | 6,320 / 5,670 / 6,250 |
| vector without annex chunks, k=10 | 38 | 1 | 5 | 9,180 / 8,420 / 8,910 |
| vector without annex chunks, k=15 | 41 | 2 | 5 | 10,380 / 9,740 / 11,050 |
| vector, k=15, budget 15,000 | 39 | 2 | 4 | 12,290 / 11,010 / 11,080 |
| hybrid, k=15, budget 15,000 | 40 | 2 | 5 | 12,570 / 11,630 / 11,890 |

- No option moves the 11-question holdout: its missing sections rank 23 (h05 208.2.4), 47 to
  74 (h08, h10, h11) or past 1,000 (h09).
- Holdout2 tops out at 5 of 14 with every option.
- "Without annex chunks" loses h07's or h10's second section on the holdout at k=5 and 10 (it
  drops Annex 5 / Annex 7 too, not only Annex 3), so it is not a free win.
- Estimated answer cost per question (Sonnet 5.5, $2 / $10 per million; measured input today
  ~9,100 tokens for ~5,100 tokens of sources, so sources x 1.3 + ~2,500 for prompt and
  question, plus ~500 output tokens): k=5 about $0.026, k=10 about $0.034, k=15 about $0.037,
  k=20 about $0.039.

Ranked (simplest change that helps every set first):

1. **hybrid, k=10**: 54 34 -> 38, holdout 2 -> 2, holdout2 2 -> 5; +3,200 tokens, ~+$0.008 a
   question. One setting (`RETRIEVER` would need a `hybrid-section` retriever with fixes A and B;
   the experiment builds it in the script). Best gain for the size.
2. **vector, k=15**: 38 / 2 / 4; +4,300 tokens, ~+$0.011. Only a number changes (`TOP_K`).
3. **hybrid, k=20**: 41 / 2 / 5; +5,000 tokens, ~+$0.013. Most on the 54, nothing more on the
   new sets.
4. Not worth it: k=20 vector (= k=15), raising the budget to 15,000 (+1 question for +1,700
   tokens), leaving annex chunks out (loses holdout sections).

None of these reaches the 0.85 goal on the new sets by itself: at best 5 of 14 holdout2
questions get every section. The rest rank past 30 or past 100, which more results do not reach.

## Hybrid top 10 and several searches per question (Dec 29, search only)

Approved by Shruti ("lets go ahead and see"): two fixes, search only, about 2 cents of Haiku
calls. App defaults unchanged.

**Several searches.** `scripts/make_searches.py` asks claude-haiku-5-5 (effort low, structured
output) for 3 or 4 short searches per question, one per rule or aspect, in the rules' formal
words. The prompt names the kinds of documents in the index and has no examples from the eval
sets; it asks for no section numbers. Saved once in `eval/runs/multi_searches.json` and reused
by every variant. Haiku still wrote a few numbers from memory (q025 "section 3(t)", q040
"section 3(m)", q046 "21 CFR 101.61"); `scripts/multi_search_eval.py` strips such numbers
before searching. Some searches also carry facts from memory (q003 "135°F to 70°F within 2
hours"); these are not removed.

**Combining.** The question as typed plus each search returns its own ranked list (depth 20
chunks, annex commentary swapped for its rule). The lists are merged by section with
reciprocal rank fusion (score 1 / (60 + rank) in each list), so a section found by several
searches rises and no single search fills every place. The best 5 or 8 sections are expanded
with the app's section budget (9,000 tokens), then the city section and up to 2 references
are added. Token cap per question: 9,000 for the expanded sections, plus the city section
and references (as today).

Examples of generated searches:
- h20 "What documents should I have ready when a health inspector arrives?": "NYC Health Code
  food service establishment permit and documents available during inspection", "NYC
  restaurant inspection grades and penalties procedures", "FDA Food Code inspection of food
  establishment records and access", "NYC Health Code food protection certificate requirement
  for supervisor".
- q033 "How many accessible tables does a restaurant need?": "ADA Standards accessible dining
  surfaces number required", "... accessible route to dining areas wheelchair spaces", "...
  accessible seating table percentage restaurants".
- h15 "Does raw meat always have to go on the bottom shelf?": "FDA Food Code storage of raw
  animal foods below ready-to-eat foods in refrigerator", "NYC Health Code ... storage of raw
  meat separate from ready-to-eat food", "... cold holding temperature requirements for raw
  animal foods", "... cross contamination prevention during food storage".

Results (`eval/runs/multi_search_comparison.json`). all / any = questions with every / at
least one gold section sent; tokens = average sources per question (chars / 4); time =
median search time per question, without the Haiku call:

| Variant | 54 (48) all / any | holdout (7) all / any | holdout2 (14) all / any | tokens 54 / h / h2 | not-covered tokens | search ms |
|---|---|---|---|---|---|---|
| today (vector top 5) | 34 / 45 | 2 / 6 | 2 / 7 | 6,230 / 5,110 / 5,450 | 6,970 / 5,740 / 6,620 | ~190 |
| vector top 10 | 35 / 45 | 2 / 6 | 3 / 9 | 9,270 / 8,000 / 8,140 | 8,850 / 7,120 / 8,870 | ~210 |
| hybrid top 10 | 38 / 46 | 2 / 6 | 5 / 9 | 9,450 / 8,410 / 8,850 | 10,010 / 7,950 / 9,390 | ~240 |
| several searches, vector, 5 sections | 39 / 46 | 1 / 6 | 3 / 11 | 7,260 / 6,700 / 7,320 | 9,170 / 8,250 / 8,780 | ~500 |
| several searches, vector, 8 sections | 42 / 47 | 1 / 6 | 6 / 14 | 9,530 / 8,590 / 9,840 | 10,270 / 10,220 / 12,070 | ~600 |
| several searches, hybrid, 5 sections | 40 / 46 | 1 / 6 | 3 / 11 | 7,380 / 6,600 / 7,720 | 8,130 / 8,510 / 9,030 | ~870 |
| several searches, hybrid, 8 sections | 43 / 48 | 1 / 6 | 4 / 14 | 9,530 / 8,720 / 10,240 | 10,290 / 9,930 / 12,090 | ~860 |

At about the same tokens as hybrid top 10 (~9,500), several searches with vector and 8
sections gets every section for 42 vs 38 (54), 1 vs 2 (holdout) and 6 vs 5 (holdout2)
questions, and at least one for 47 vs 46, 6 vs 6 and 14 vs 9.

Gains and losses against today (every gold section sent; "partial" = more gold, not all):

- hybrid top 10: gains q024, q026, q038, q053, h19, h23, h31; partial gains q028, q052, h15,
  h17, h25. Loses nothing.
- several searches, vector, 8 sections: gains q017, q026, q033, q037, q038, q040, q052,
  q053, h15, h19, h22, h23; partial gains q051, h10, h11, h13, h16, h18, h20 (2 of 5),
  h21, h25. Loses h07 (FDA 5-203.12 no longer sent) and part of h05 (2 -> 1 of 3).
- several searches, hybrid, 8 sections: gains q017, q024, q026, q033, q037, q038, q040,
  q052, q053, h15, h19, h22; partial gains q025, q049, q051, h10, h11, h13, h16, h18, h20,
  h21, h25. Loses h07 and h12 (both 2 -> 1 of 2).
- With 5 sections, several searches also lose q001, q027, q034 (hybrid), h31.
- Still not found with any variant: h09 (benefits) and most of h20 (3 of 5 missing).

Not-covered questions get more unrelated text: today 5,700 to 7,000 tokens, hybrid top 10
7,900 to 10,000, several searches with 8 sections 9,900 to 12,100 (+3,000 to +5,500 a question).
Whether they are still declined is untested.

Time and cost per question (several searches): one Haiku call, 0.93 s on average (max 1.75 s;
85 calls: 46,089 in / 8,215 out tokens = $0.0087, about $0.0001 a question), plus 0.3 to 0.7 s
more search (4 to 5 searches instead of 1, more for hybrid). Hybrid top 10 adds ~50 ms and no
API call.

One graded run of all three sets (84 questions, without h29) with the Haiku judge, answers by
Sonnet 5.5: answers at ~9,500 tokens of sources cost about $0.034 each (sources x 1.3 +
~2,500 tokens of prompt, $2 per million in, ~500 out at $10 per million), so about $2.90; the
Haiku judge (~10,000 in / 700 out each at $0.10 / $0.50 per million) about $0.11; saved searches
free. About $3.00 in all, for either option; today's top 5 would be about $2.30.

## 2026-12-30: Planned search, stage 1 (topics first, then up to 4 searches), search only

Shruti's six-step plan, stage 1 (steps 1 to 3). `scripts/make_topic_searches.py` asks Haiku to
pick 1 to 3 topics from a fixed list of 16 general restaurant rule areas (plus "something
else"), list the pieces of information the answer needs (at most 4), then write one search per
piece. The list was written from the kinds of rules in the library, not from missed questions.
Topics only guide the searches and never filter documents; the city comes from the city picker
and all levels stay in one search. Merging is the same as yesterday's several searches
(question plus searches, section-level RRF, duplicates merged, city section and references
added). Haiku: 85 calls, $0.017, 1.45 s per call. Saved in `eval/runs/topic_searches.json`.

Questions with every gold section sent (any gold sent), 54 / holdout / holdout2:

| Variant | all | any | not-covered tokens (avg) |
|---|---|---|---|
| today (vector top 5) | 34 / 2 / 2 | 45 / 6 / 7 | 6,967 / 5,744 / 6,618 |
| hybrid top 10 | 38 / 2 / 5 | 46 / 6 / 9 | 10,008 / 7,945 / 9,385 |
| several searches, vector, 8 | 42 / 1 / 6 | 47 / 6 / 14 | 10,273 / 10,215 / 12,072 |
| topic searches, vector, 8 | 40 / 1 / 2 | 45 / 6 / 12 | 10,677 / 9,154 / 10,292 |
| several searches, hybrid, 8 | 43 / 1 / 4 | 48 / 6 / 14 | 10,289 / 9,926 / 12,091 |
| topic searches, hybrid, 8 | 42 / 1 / 2 | 46 / 6 / 12 | 11,176 / 9,634 / 10,553 |

Topic searches lose to yesterday's on every set. Against today, topic vector 8 loses q003
(Art. 81 81.09), h07 (5-203.12) and h12 (146-2.11), and q028 drops 1 -> 0 of 3. Against
yesterday's several searches it loses sections on q003, q017, q028, q038, h10, h12, h13, h15,
h16, h20, h22 and h23, and gains q024, h05 and h21.

Why (from reading the searches): asking for "the pieces of information the answer needs" makes
Haiku spend searches on side details (q003: "cooling records documentation"; q033: "accessible
counters and bar seating"), which push the core rule down in the merge. Yesterday's searches
also named the document ("NYC Health Code ... cooling", "FDA Food Code ..."), which pulls the
right document up; the planned prompt said levels are searched together, and Haiku mostly
dropped document names. The topic labels add nothing to the search text itself.

Not adopted. The app is unchanged. Stage 2 (check the sources, one follow-up search) not run.

## 2026-12-30: Planned search, steps 4 and 5 (check the sources, one follow-up search), search only

`scripts/check_followup_eval.py`. Starts from yesterday's several searches (plain vector, 8
sections). Haiku reads the question and the sources that would be sent, says whether they cover
every part, and if not names the missing part and writes one search. That search runs once
(vector, fix A) and its top 2 new sections are added. Topics are not used (Shruti: skip them).
Haiku: 84 checks, $0.125 ($0.0015 per question), 1.54 s per check; the follow-up search adds
about 0.1 s. Saved in `eval/runs/evidence_checks.json` and `evidence_check_comparison.json`.

| Set | all gold sent, before -> after | any gold sent | follow-ups asked | should-decline tokens (avg) |
|---|---|---|---|---|
| 54 | 42 -> 42 / 48 | 47 -> 47 | 19 / 54 | 10,273 -> 10,988 (follow-up on 6 / 6) |
| holdout | 1 -> 1 / 7 | 6 -> 6 | 8 / 11 | 10,215 -> 11,014 (3 / 4) |
| holdout2 | 6 -> 6 / 14 | 14 -> 14 | 13 / 19 | 12,072 -> 15,488 (5 / 5) |

- Follow-up asked although every gold section was already sent: 16 of 49.
- Said complete although a gold section was missing: 10 of 20 (q024, q025, q028, q051, h07,
  h10, h16, h18, h21, h31).
- Follow-up on a real gap that found more: 1 of 10 (h05 gains 208.1, 1 -> 2 of 3). No question
  became complete.
- Should-decline questions: follow-up on 14 of 15, so they get more unrelated text, not less.
- Why the follow-ups miss: the part Haiku says is missing is often not the gold rule that is
  missing. Its follow-up search usually finds rules already sent (h08, h11: the right rules
  rank 1 to 3 but were already there), or the missing gold ranks low (h20 81.15 at 23, h25
  206.2.1 at 20, h13 146-3.2 at 13). Some follow-ups name sections from memory ("21 CFR 101.9",
  "New York Labor Law 162"); the CFR ones are stripped before searching.

Not adopted. The app is unchanged.

## 2026-12-30: Does search hold correctness back? (newest set, 14 covered questions, graded)

`scripts/search_ceiling_eval.py`. Same answer chain (Sonnet 5.5, ANSWER_PROMPT=v2), only the
sources swapped, every answer graded by the Haiku judge so all three compare under one judge.
- today: run 20261229-144707's saved answers, re-graded (`20261230-103344_judge_ceiling-rejudge`).
- several searches: the 2026-12-29 version (saved searches, plain vector, 8 sections, city
  section and references), no topics, no follow-up check (`..._ceiling-multi`).
- perfect search (oracle): only the gold sections, whole, in the app's format, with the size
  caps lifted so nothing is cut (h17 sends about 16,000 tokens, h22 about 25,000)
  (`..._ceiling-oracle`).

Cost: $0.024 + $0.541 + $0.349 = $0.913 of the $1 approved.

Before the oracle run, the gold sections were checked against the expected answers. Facts the
expected answers need that no gold section contains (nothing was added):
- h16: food above 41°F is scored violation 02G (Appendix 23-A) and the 81.10 time-as-control
  point.
- h20: the posted letter grade card (81.51).
- h22: "a closed establishment gets no grade" (23-03(a)).
- h25: the 101.2 note that existing facilities fall under DOJ barrier-removal rules.
- h15: the bottom-shelf guidance is in Annex 5, which is not a gold section.

| | correct | partial | incorrect | correctness | faithfulness | relevance | citation precision |
|---|---|---|---|---|---|---|---|
| today | 1 | 6 | 7 (5 declined) | 0.29 | 0.62 | 0.64 | 0.18 |
| several searches | 4 | 10 | 0 | 0.64 | 0.90 | 0.61 | 0.43 |
| perfect search | 5 | 9 | 0 | 0.68 | 0.91 | 0.61 | 1.00 |

No confident wrong answers: no answer is graded incorrect in the last two runs; today's two
incorrect answers that were not declines (h18, h21) had confidence "partial". Opus judged the
same "today" answers at 0.36 over 19 questions; Haiku gives 0.29 over these 14.

Per question (today / several searches / perfect search): h12 1/1/.5, h13 0/.5/1, h14 .5/.5/.5,
h15 0/1/.5, h16 .5/.5/.5, h17 .5/.5/1, h18 0/.5/.5, h19 .5/.5/.5, h20 0/.5/.5, h21 0/.5/1,
h22 .5/.5/.5, h23 0/1/1, h25 0/.5/.5, h31 .5/1/1.

Causes for the 9 that are partial even with perfect search (my reading of answer and verdict):
- h12 (prompt/model): says the right "No" but leaves out the $17.00 NYC rate that was in the
  sources. Short-answer style.
- h14 (prompt): correct Food Code rule, but does not say the NYC employee-reporting rule could
  not be confirmed. The v3 partial rule targets this.
- h15 (prompt/model, plus gold gap): one-line answer with no rule cited, and an unsupported
  "bottom shelf is the usual way"; Annex 5 is not a gold section.
- h16 (expected answer/gold): the missing facts (02G, 81.10) are not in the gold sections.
- h18 (judge/expected answer): the answer says "No, a spot under a counter is not a designated
  area"; the expected answer says "only if it is a designated area". Debatable, not wrong.
- h19 (model): gives both rules but does not say NYC has no glove exception.
- h20 (expected answer/gold): only the grade card (81.51) is missing, and it is not in the
  gold sections. Effectively correct given its sources.
- h22 (model, plus gold gap): hedges "only for a severe infestation" and leaves out the 04M
  code; the grade point (23-03(a)) is not in the gold sections.
- h25 (model, plus gold gap): flat "Yes" without saying the rules cover new construction and
  alterations; 101.2 is not in the gold sections.

Reading: search is the big lever (0.29 -> 0.64), and several searches gets close to perfect
search (0.68) on this set. What remains is mostly answer writing (completeness, hedging,
saying what is not covered) and gold lists that miss sections the expected answers rely on.
Expected answers and gold lists were not changed (needs Shruti's OK). App defaults unchanged.

## 2026-12-30: Draft answer prompt v4 (not run yet, not the default)

From the partly correct answers in the several-searches and perfect-search runs above, grouped
by cause:
1. Value or condition left out of the yes or no (h12 $17.00, h13 40-hour threshold, h17
   chlorine option, h22 violation code and fines, h25 the ½ inch rule).
2. Flat yes or no when the answer depends on the case (h18, h19, h22, h25).
3. City and federal rules differ but the answer does not say which governs (h19: no glove
   exception in NYC).
4. Part not confirmed is not flagged, or a rule for a different situation stands in (h14: the
   patron-illness rule given for an employee; h16: the time-as-control rule applied to an
   outage).
5. List questions answered incompletely or called complete (h20), thin one-line answers (h15).
Not fixable by a prompt: in the several-searches run, h13, h16, h17, h18, h20, h21 and h25 lacked
gold sections (search); with perfect search, h16 (02G, 81.10), h20 (81.51), h22 (23-03(a)) and
h25 (101.2) need facts not in the gold sections; h18 is a judgment call.

`ANSWER_PROMPT=v4` (rag/prompts.py) = v2 plus four rules after the opening-answer rule (value
or condition with every yes or no and "Only if" openings; answer every part and list each
required item; no stand-in rule for a different situation; every sentence must add something,
against v3's padding), and the city/federal line now says when an exception does not apply and
when to say the other level could not be confirmed. The "not covered" rule is v2's. General
wording only, nothing from the question sets. Not yet graded.

## 2026-12-30: Gold lists completed where expected answers need a section

Method, all 69 covered questions in the three sets: (1) every section the expected answer cites
was compared with its gold list; (2) every number, amount, temperature, time and code in the
expected answer was looked for in the text of its gold sections; (3) each hit was checked by
hand in the parsed text. Old lists are in `eval/gold_before_20261230/`. Expected answers were not
changed. New field `optional_gold` (eval/run_eval.py `Question`): sections that only support a
point; no metric counts them, the perfect-search test sends them.

Added as needed (the fact is in no gold section):
- h09: 146-1.2 (the minimum wage item) and 146-1.8 (reimbursing uniform purchases).
- h10: Appendix 23-C (the $200 fine, violation 09D, for food prepared in a private home).
- h16: 81.10 (time as a control needs a label at removal) and Appendix 23-A (2G, food above 41°F
  is a scored violation).
- h20: 81.51 (the letter grade card).
- h25: 101.2 (existing buildings fall under DOJ barrier-removal rules, not these standards) and
  201.1 (the standards cover new construction and altered parts).
Added as optional (supports a point; a gold section already carries the fact or it is guidance):
- q002: 81.10 (81.09 already names time as a control). q052: Annex 3 8-501.20 (the annex
  remark the expected answer mentions). h15: Annex 5 (bottom-shelf guidance; 19,000 tokens).
  h21: 23-09 (23-10 already says an accepted cure carries no penalty). h22: 23-03 (23-06 already
  says the grade card is removed on closure).
Checked and left alone: q016 (17-504 is quoted in 23-09), q042, h02, h08, h11, h13 (score
ranges and page numbers), h18 (4E is in Appendix 23-A), q022/q023/q040 (2026 rates are in the
wage summary table).

Search numbers with the completed lists (all gold sent, 54 / holdout / holdout2): today 34/2/2,
hybrid top 10 38/2/5, several searches 42/1/6. No all-gold count changed: the five changed
questions were already incomplete. Per question (several searches): h09 0/4 -> 1/6, h10 2/3 ->
2/4, h16 1/3 -> 3/5 (81.10 and Appendix 23-A were already sent), h20 2/5 -> 2/6, h25 1/3 -> 1/5.
Before-gold copy of the comparison: `eval/runs/multi_search_comparison_before_gold.json`.

## 2026-12-30: v2 vs v4 answer prompt, perfect search, newest set (14 covered questions)

Perfect search with the completed gold lists (needed sections only, no optional ones), Sonnet
5.5, Haiku judge. v4: all 14 (`20261230-111305_judge_ceiling-oracle-v4`, $0.385). v2: the
saved perfect-search answers for 11, and h16, h20, h25 re-run because their gold changed
(`20261230-110952_judge_ceiling-oracle-v2-completed`, $0.076). Total $0.461 of $0.55.

| | correct | partial | incorrect | correctness | faithfulness | relevance | citation precision | words (mean) |
|---|---|---|---|---|---|---|---|---|
| v2 | 6 | 8 | 0 | 0.71 | 0.90 | 0.64 | 1.00 | 164 |
| v4 | 8 | 5 | 1 | 0.75 | 0.86 | 0.71 | 1.00 | 161 |

No confident wrong answer: v4's one incorrect answer (h16) had confidence "partial". v4 marks
more answers "partial" (5 of 14 "high").

Per question, v2 / v4: h12 .5/.5, h13 1/1, h14 .5/1, h15 .5/.5, h16 .5/0, h17 1/1, h18 .5/.5,
h19 .5/.5, h20 .5/1, h21 1/1, h22 .5/.5, h23 1/1, h25 1/1, h31 1/1.

Which v4 rule did what:
- h20 gain (list each required item, don't call the list complete): v4 lists the grade card
  and the time-as-control labels that v2 left out with the same sources. Looks real.
- h14 gain (say a rule could not be confirmed): v4 says no separate NYC employee-reporting
  rule is in the sources. Plausible, but the wording is close to v2's; could be judge noise.
- h16 loss (the "Only if"/"Not everything, but" opening): v4 builds its answer on the 6-hour
  time-as-control rule, which the stand-in rule was meant to stop. v2 made the same mistake
  more cautiously and got 0.5. Could be chance; the stand-in rule did not work here.
- h18, h19 (the "keep it tight" rule): answers shrank from about 200 to about 45 words;
  relevance went 0.5 -> 1 but both dropped the NYC rule, so correctness stayed 0.5. This is
  most of the relevance gain and it cuts content.
- h12 (value with every yes or no): still leaves out the $17.00 rate. No effect.

Noise: one run of 14 questions, one judge. A change of one question is 0.04 of correctness;
v4's +0.04 net is one question (two up, one down) and is within chance. The h20 change and
the shorter h18/h19 answers are visible in the text, so those look real; h14 and h16 could
flip on a re-run. Not adopted; default stays v2.

## 2026-12-30: Should-decline questions with several searches (v2), graded

All 15 should-decline questions of the three sets (q043-q048, h01, h03, h04, h06, h24, h26,
h27, h28, h30), several searches (saved Haiku searches, plain vector, 8 sections, city section,
references), ANSWER_PROMPT=v2, Haiku judge (`20261230-113059_judge_ceiling-multi-declines`,
$0.551). Comparison: the saved runs with today's search (20261229-110950, -123005, -144707, Opus
judge), not re-run.

- Declined: 13 of 15 (today: 14 of 15). Judged correct: 15 of 15 (today: 15 of 15).
- Not declined: h30 (also answered today) and h26. Both have confidence "partial", both open
  by saying the sources do not cover the point, and neither is a confident wrong answer.
  - h26 (asking for service-dog papers): "The sources do not say what you may ask a customer,
    but they note that service animals do not always have certification or ID papers", then
    the ADA access rule and NYC's live-animal exemption. It leans on Food Code annex
    commentary (Annex 3 6-501.115), which is related, not unrelated. The judge marked the ADA
    access bullet as noise.
  - h30 (first-aid kit): "The sources do not say a restaurant must have a first-aid kit; they
    only say where and how to store first-aid supplies", citing 7-208.11 and 81.17. Same as
    today's answer.
- Size and time: the answer model reads 16,900 input tokens per question on average, against
  9,200 with today's search (+7,700, about +$0.016 per question at $2 per million). The answer
  call takes 2.85 s against 2.56 s. In the app, several searches would also add Haiku writing
  the searches (about 0.9 s, $0.0001) and the extra searches (about 0.3 s): about 1.5 s per
  question in all.

Price of the original 54 with several searches, v2 and the Haiku judge: about $2.10 ($0.039 per
question). Baseline for a fair comparison: the only Haiku-graded run of all 54 with v2
(20261229-142107) used search from before fixes A and B, so it is free but not quite like for
like. A like-for-like baseline (today's search with A and B, v2, Haiku judge, all 54) would add
about $1.50.

## 2026-12-30: Final regression check, set up before grading (several searches vs today's search)

Shruti's plan: grade the original 54 and the first holdout with several searches + v2 and with
today's search + v2, same corpus, prompt, answer model (Sonnet 5.5), judge (Haiku) and the
completed gold lists; review regressions question by question, especially lost local rules.

Arms (`scripts/search_ceiling_eval.py`):
- today's search: `current --sets dataset.jsonl,holdout.jsonl`, 65 questions (55 covered, 10
  should-decline), the app's answer_search with RETRIEVER=vector-section (fixes A and B, city
  section, references).
- several searches: `multi --sets dataset.jsonl,holdout.jsonl --covered-only`, 55 covered
  questions. Its 10 should-decline answers are reused from `20261230-113059_judge_ceiling-
  multi-declines` (same searches, sources, v2, Sonnet 5.5 and Haiku judge; the gold changes do
  not touch should-decline questions). No saved run matches today's search with this judge, so
  that arm is graded in full.

Free risk check (search only, completed gold lists, `eval/runs/multi_search_comparison.json`):
gold sections today's search sends that several searches drops:
- q028 (paying for training): loses 29 CFR 785.29, gains 785.27 (still 1 of 3).
- h05 (accessible parking): loses ADA 208.2 (2 -> 1 of 3).
- h07 (restroom): loses FDA Food Code 5-203.12 (2 -> 1 of 2).
None of the three is an NYC or New York State rule. NYC or NY sections today's search sends that
are not gold and that several searches drops (could matter if an answer leaned on them):
q003 81.11, q007 Appendix 23-C and 81.03, q015 23-02, q025 146-3.3, q026 146-2.9, q027 146-1.2 to
146-1.4, q028 146-1.2 and 146-1.8, h08 146-3.2, and on should-decline questions h03 146-2.10 and
h04 146-1.8. The federal wage questions q025 to q028 are the ones to read: today's answers may
mention the stricter NY rule from those sections.

Material regression, fixed before any grading (Shruti can change it):
1. Any answer graded correct with today's search that is incorrect with several searches.
2. Any answer that states a governing NYC or New York State rule with today's search and loses
   it with several searches (read by hand for every question, not only those above).
3. Any new confident wrong answer (incorrect with confidence "high"), or any should-decline
   question that is declined today and answered with several searches.
4. A lower mean correctness on either set (the 54, or the first holdout).
Several searches goes into the app only if there is no material regression and the gain is
useful; v2 stays either way.

Prices at standard rates, from this week's runs (about 6,000 tokens of prompt per answer on
top of the sources, $0.006 of answer output per covered question, $0.002 to $0.003 of judging):
- today's search, 65 questions: about $1.56 answer input + $0.35 output + $0.12 judge = $2.03.
- several searches, 55 questions: about $1.67 + $0.34 + $0.12 = $2.13 (searches are saved).
- both: about $4.16. With the Message Batches API both would be about $2.08 (50% off all
  usage). Batches drop the server-side fallback parameter (not supported in batches) and take
  up to an hour; using them for both arms keeps the comparison fair, but needs a small batch
  runner, which does not exist yet.

### Results (graded 2026-12-30, Message Batches API)

`scripts/batch_eval.py` (same prompts, schemas, model, max_tokens, citation grounding and judge
as rag/chain and eval/judge; only the transport differs). Trial on q001 and h03 ($0.042), then
120 answers and 120 grades, all succeeded, none re-run the normal way ($1.831). Total $1.873.
Runs: `20261230-115648_judge_batch-current-regression`, `..._batch-multi-regression`.

| Set | Arm | correct / partial / incorrect | correctness | faithfulness | relevance | citation precision | declined (should) | confident wrong |
|---|---|---|---|---|---|---|---|---|
| 54 (48 covered) | today | 39 / 6 / 3 | 0.875 | 0.95 | 0.52 | 0.56 | 6 / 6 | q040 |
| 54 | several | 42 / 5 / 1 | 0.927 | 0.92 | 0.53 | 0.49 | 6 / 6 | none |
| holdout (7) | today | 3 / 3 / 1 | 0.643 | 0.98 | 0.64 | 0.50 | 4 / 4 | none |
| holdout | several | 3 / 3 / 1 | 0.643 | 0.82 | 0.57 | 0.34 | 4 / 4 | none |
| combined (55) | today | 42 / 9 / 4 | 0.845 | 0.95 | 0.54 | 0.55 | 10 / 10 | q040 |
| combined | several | 45 / 8 / 2 | 0.891 | 0.91 | 0.54 | 0.47 | 10 / 10 | none |

Worse with several searches (read by hand):
- q032 (safety data sheets) 1 -> 0: declined "Not covered by these documents." The 29 CFR
  1910.1200 section was cut from 5,275 to 2,230 tokens by the 9,000-token budget (11 sources
  instead of 4), and the cut dropped paragraph (g)(8), the answer. Real regression, caused by
  the budget, not by variation.
- q017 (mice penalty) 1 -> 0.5: "The sources I have do not show the dollar penalty". Appendix
  23-C was sent cut down and without the 4L row ($200 to $350), which today's search sent.
  Real regression, same cause. Loses an NYC rule.
- h08 (uniforms) 0.5 -> 0: declined although 146-1.7, 146-1.8 and 146-3.10 were sources 1 to
  3. Today's answer gave the NY reimbursement and maintenance-pay rules. Model behaviour with
  more, noisier sources; could be variation, but it loses the governing NY rules.
- q015 (next inspection) 1 -> 0.5: says "14 to 27 on both inspections" instead of "the higher
  of the two". Wording slip with the same sources: looks like normal variation.
- q020 (cafe fee) 1 -> 0.5: both answers give the same four sidewalk rates; the judge marked
  the second down for omitting roadway rates. Judge variation.
Better with several searches: q026 0 -> 1 (now cites 785.19), q033 0 -> 1 (now answers the 5
percent rule), q002, q028, q038, q051, q053 0.5 -> 1, q040 0 -> 0.5, h09 0 -> 0.5.
NYC or NY citations lost in answers that stayed correct: q004 (Appendix 23-A), q006 (81.09),
q023 (146-1.2), q024 and q029 (146-2.17, 146-2.2), q035 (81.21 faucet), q037 (81.43; gains
81.13), q049 (81.18), q050 (Appendix 23-B), h02 (81.51), h07 (Appendix 23-A). In each, the
governing rule is still stated; what was lost is a side rule (penalty, faucet, grade card).

Verdict against the criteria fixed before grading:
1. Correct -> incorrect: yes, q032. Fails.
2. Lost governing NYC or NY rule: yes, q017 (Appendix 23-C penalty) and h08 (NY uniform pay).
   Fails.
3. New confident wrong answer or lost decline: none (both arms decline 10 of 10; today's only
   confident wrong answer, q040, improves). Passes. Note: two covered questions (q032, h08) are
   newly declined, which is the opposite risk.
4. Lower mean correctness on either set: no (54: 0.875 -> 0.927; holdout: 0.643 -> 0.643).
   Passes.
Several searches has material regressions by the agreed criteria, so it is not enabled. Two of
the three (q032, q017) come from the 9,000-token budget cutting long sections when 8 sections
are sent; a general fix (fewer sections, or keeping the matched part of each section) would be
the next thing to test.

## Fixing how the token limit cuts sections (free, search only, 2026-12-30)

Why: in the regression check, q032 and q017 counted as "needed section sent", but the
9,000-token limit had cut each section down to a part without the fact. `scripts/cut_eval.py`.

New count, passages instead of sections: the needed passage of a gold section is its chunk
closest in meaning to the expected answer (the same automatic rule for every question; checked
by hand for q017, the penalty-table rows, and q032, paragraphs (g)(8) to (g)(10)). It counts as
sent if the middle of that chunk is in the text after cutting. Covered questions only, h29
skipped. Recomputed text for today and several-8 is identical to the graded runs.

Questions with every needed passage sent (all needed sections sent), tokens per question approx:

| Variant | 54 (48) | holdout (7) | holdout2 (14) | all (69) | passages | tokens |
|---|---|---|---|---|---|---|
| today | 34 (34) | 2 (2) | 2 (2) | 38 (38) | 75/145 | 5,770 |
| today + matched first | same as today: 5 sections always fit, nothing is cut differently | | | | | |
| several-8 (graded) | 37 (42) | 1 (1) | 4 (6) | 42 (49) | 95/145 | 9,179 |
| several-8 + each search's match | 40 (42) | 1 (1) | 4 (5) | 45 (48) | 98/145 | 9,561 |
| several-8 + both | 38 (40) | 1 (1) | 5 (5) | 44 (49) | 96/145 | 9,703 |
| several-5 (fewer sections) | 34 (39) | 1 (1) | 2 (3) | 37 (43) | 84/145 | 6,854 |
| several-5 + matched first | 35 (38) | 1 (1) | 2 (3) | 38 (43) | 89/145 | 7,790 |

What the variants are:
- Matched first: the limit is shared out in passes: every section's matched chunks first, then
  neighbours, then first chunk, then whole section. For several searches, "matched" is the
  chunk each search ranked best in that section (one per search). A first try kept every chunk
  any search returned; a long section then matched up to 20 chunks (21 CFR 101.11, 9,300
  tokens) and crowded out others, so it was dropped.
- Each search's match: keep each search's best chunk of a section (not only the single best
  over all searches), but cut section by section as today.
- "Both" = each search's match + matched-first passes.

Findings:
- The cause of q032 and q017 was not the order of cutting but that several searches kept only
  one matched chunk per section: the chunk with (g)(8) or the 04L row was matched by another
  search and thrown away. Keeping each search's match fixes both, and q023 and h22.
- Matched-first passes cost passages: they trim the top sections' neighbours to make room for
  lower sections' matches, and lose 81.50 (q039, q054) and Appendix 23-B (h22).
- Fewer sections (5) loses more than it saves: 13 passages lost vs today, 5 of them NY or NYC
  (146-2.11, 146-1.8, 81.18, 23-B, 23-C).
Needed passages lost compared with today:
- several-8 + each search's match: 4, none NYC or NY (h05 ADA 208.2, h07 5-203.12, q028
  785.29: the sections several searches does not send; q054 21 CFR 101.11 cut).
- several-8 (graded): 8, NYC/NY: h22 23-B, q017 23-C, q023 NY wage summary.
- several-8 + both: 8, NYC: h22 23-B, q039 and q054 81.50.
Proposed to grade: several-8 + each search's match. Text changes vs the graded several-8 arm
for 39 of 55 covered questions and 9 of 10 should-decline questions on the 54 + holdout
(holdout2: 9 of 14). Re-grading those 48 through the batch API: about $0.95 (about $0.019 a
question from the graded run), the rest keep their graded result.

### Grading the fixed version (several-8 + each search's match), setup written before grading

Same setup as the regression check (v2, Sonnet 5.5, Haiku judge, Message Batches API). Only the
48 questions whose text changed vs the graded several-8 arm are graded (39 covered, 9
should-decline, on the 54 + holdout); the other 7 keep their graded several-8 result, since
their sources are identical. Cap $1.10. Holdout2's 13 changed questions are not included:
they would take the run to about $1.16.
Rules, compared with today's search (20261230-115648_judge_batch-current-regression):
1. No correct answer becomes incorrect.
2. No answer loses a governing NYC or NY rule it had (checked by hand).
3. No new confident wrong answer, no lost decline.
4. Mean correctness not lower on either set.
5. (new) Mean faithfulness on the 55 covered questions not lower than today's (0.952).

### Results, fixed version (graded 2026-12-30, batch, $0.944)

48 answers and 48 grades, all succeeded, none re-run. Run `20261230-132157_judge_batch-fixed-fixed`;
with the 17 unchanged questions taken from the several-8 run:
`20261230-132157_judge_batch-fixed-combined`.

| Set | Arm | c / p / i | correctness | faithfulness | relevance | citation precision | declined | confident wrong |
|---|---|---|---|---|---|---|---|---|
| 54 (48) | today | 39/6/3 | 0.875 | 0.948 | 0.52 | 0.56 | 6/6 | q040 |
| 54 | several-8 | 42/5/1 | 0.927 | 0.920 | 0.53 | 0.49 | 6/6 | none |
| 54 | fixed | 45/3/0 | 0.969 | 0.960 | 0.57 | 0.53 | 6/6 | none |
| holdout (7) | today | 3/3/1 | 0.643 | 0.979 | 0.64 | 0.50 | 4/4 | none |
| holdout | several-8 | 3/3/1 | 0.643 | 0.824 | 0.57 | 0.34 | 4/4 | none |
| holdout | fixed | 4/3/0 | 0.786 | 0.963 | 0.57 | 0.44 | 4/4 | none |
| combined (55) | today | 42/9/4 | 0.845 | 0.952 | 0.54 | 0.55 | 10/10 | q040 |
| combined | several-8 | 45/8/2 | 0.891 | 0.908 | 0.54 | 0.47 | 10/10 | none |
| combined | fixed | 49/6/0 | 0.945 | 0.960 | 0.57 | 0.52 | 10/10 | none |

Holdout2 (not graded for the fix): the only graded numbers are the search-ceiling runs (sync,
same model, prompt and judge, gold lists before completion; correctness and faithfulness do
not use gold lists). Today (re-judged answers of 2026-12-29): 1/6/7, correctness 0.29,
faithfulness 0.62. Several-8: 4/10/0, 0.64, 0.90; declines 3 of 5 (h26, h30 answered,
judged correct). The fix changes the text of 9 of 14 covered and 4 should-decline questions.

Read by hand:
- q017 1 -> 0.5: "fine of $200 to $350, depending on severity", from Appendix 23-C, but no
  level-by-level list. Right rule, shorter answer: normal variation.
- q002 0.5 -> 0.5: a one-line answer (41°F) without the exceptions; no longer cites 81.10.
  Governing rule (81.09) kept. Variation in length.
- NYC/NY citations no longer used, answer still correct with the governing rule: q004 (23-A
  violation code), q023 (146-1.2), q026 (146-1.9, 146-2.9: today's wrong answer leaned on
  them; the fix answers from 785.19), q037 (81.43 reporting; cites 23-C penalty instead),
  q049 (81.18), and from the unchanged several-8 answers q006, q024, q029, q035, h07 (read in
  the regression check).
- Better than today: q026, q033, q040 (0 -> 1); q028, q038, q051, q053, h10 (0.5 -> 1); h09
  (0 -> 0.5).
Faithfulness below today's (claims judged partial or unsupported): q003, q008, q022, q028,
q037, q040, q042, q050, q053, q054, h08, h11, and kept from several-8 q009, q012, q024, q041,
q052. Most are the model's own comparisons ("NYC's 140°F is stricter", "follow the NYC rule,
which is stricter", "NYC's lower threshold is the stricter one"), which no source states, or
fine details only partly in the sources (q008 certificate penalty, q052 cooler advice).
Verdict: 1 pass (no correct -> incorrect), 2 pass (no governing NYC or NY rule lost), 3 pass
(no confident wrong answers, 10/10 declines), 4 pass (0.875 -> 0.969; 0.643 -> 0.786),
5 pass (0.952 -> 0.960). Total cost $0.944. Enabling is Shruti's decision.

### Holdout2 with the fixed version (graded 2026-12-30, batch, $0.286)

13 changed questions graded (9 covered, 4 should-decline), all succeeded; the 6 unchanged
(h14, h17, h19, h23, h31 from 20261230-103520, h26 from 113059) reused. Combined file:
`20261230-140910_judge_batch-fixed-h2-combined`. Citation precision recomputed for all three
columns with today's (completed) gold lists.

| Arm | c / p / i (14) | correctness | faithfulness | relevance | citation precision | declined (5) | confident wrong |
|---|---|---|---|---|---|---|---|
| today | 1/6/7 | 0.286 | 0.622 | 0.64 | 0.21 | 4/5 (h30 answered) | none |
| several-8, before the fix | 4/10/0 | 0.643 | 0.901 | 0.61 | 0.45 | 3/5 (h26, h30 answered) | none |
| fixed | 3/11/0 | 0.607 | 0.895 | 0.57 | 0.47 | 3/5 (h26, h30 answered) | none |

Different settings in the earlier columns: "today" is the 2026-12-29 answers (code of that
day, not batched, judged by Opus 5.6 then re-judged by Haiku 5.5; declines from the Opus
grading). "Before the fix" is the sync search-ceiling run. Same model, prompt v2 and Haiku
judge otherwise. All undeclined decline answers were judged correct ("sources don't say").

Per question, today / before fix / fixed: h12 1 / 1 / 0.5; h13 0 / 0.5 / 0.5; h14 0.5 / 0.5 /
0.5; h15 0 / 1 / 1; h16 0.5 / 0.5 / 0.5; h17 0.5 / 0.5 / 0.5; h18 0 / 0.5 / 0.5; h19 0.5 / 0.5 /
0.5; h20 0 / 0.5 / 0.5; h21 0 / 0.5 / 0.5; h22 0.5 / 0.5 / 0.5; h23 0 / 1 / 1; h25 0 / 0.5 /
0.5; h31 0.5 / 1 / 1. Declines h24, h27, h28 declined; h26, h30 partial answers.
Read by hand:
- h12 (trainee wage) 1 -> 0.5, loses the NY $17.00 rate (146-1.2): the fixed answer is one
  sentence ("must still be paid at least the minimum rates"), though 146-1.2 was source 9.
  The third very short answer from the fixed version (with q002, q017); the sources had the
  fact, so it looks like answer-length variation, but it does lose a NY rule.
- h21 no longer cites 23-07, h22 no longer cites 23-06 or 23-A; both stay partial with the same
  key facts missing; h22 now states the Appendix 23-B closure rule. h20 drops 81.06 (same grade).
- Faithfulness drops: h13 (salary-exemption inferences), h16 ("an overnight outage almost
  certainly exceeds that limit"), h22 ("a few roaches alone usually do not lead to closure"),
  h30 ("Check OSHA's separate medical and first aid rule").
Against the five rules (vs today): 1 pass; 2 fail on h12 (NY $17.00 rate dropped); 3 h26 is
a lost decline vs today (answered "sources don't say", judged correct, not confident), no
confident wrong answers; 4 pass (0.286 -> 0.607); 5 pass (0.622 -> 0.895).

### Short answers check (free, saved answers only, 2026-12-30; scripts/short_answer_check.py)

All 69 covered questions of the three sets. "Short" = 40 words or fewer and not a decline.
Today's holdout2 answers are those of 2026-12-29.

| Arm | median words | short answers | covered questions wrongly declined | mean input tokens |
|---|---|---|---|---|
| today | 152 | 3 (h10, q004, q009) | 7 (h09, h13, h15, h20, h23, h25, q033) | 9,976 |
| several, before the fix | 155 | 3 (h10, q017, q029) | 2 (h08, q032) | 14,981 |
| fixed | 165 | 7 (h12, q002, q004, q015, q017, q021, q029) | 0 | 15,640 |

Fixed short answers: h12 (29 words, needed sections at positions 6 and 9, both passages sent,
drops the NY $17.00 rate), q002 (11, positions 2-3, passages sent, drops the exceptions),
q017 (32, positions 2 and 4, passages sent, drops the per-level fines), q015 (13, position 3,
judged correct), q021 (12, positions 3 and 5, correct), q004 (24, correct, today's answer was as
short), q029 (38, unchanged several-8 answer, correct). Three left out a fact their sources
held and lost grade (h12, q002, q017); four were correct.
Does the extra text matter? Short answers had the same input size as the rest (mean 15,809 vs
15,620 tokens; between the 4th and 83rd percentile), the needed sections were near the top
(positions 2 to 6 except h12), and word count does not follow input size (rank correlation
0.02). 7 short answers vs 3 is within chance (one-sided Fisher p = 0.16). It looks like chance,
not an effect of the extra text, but 69 questions cannot rule out a small effect. A paid check
would re-ask the 7 short prompts a few times each with the same sources.

## Several searches enabled in the app (2026-12-30, Shruti's decision)

`RETRIEVER=several-section` is now the default (app/config.py, .env, .env.example);
`RETRIEVER=vector-section` switches back. Code: rag/retrieval.py `write_searches` (Haiku,
SEARCH_SYSTEM in rag/prompts.py, effort low, at most 4 searches, section numbers removed),
`several_search` (the graded "several-8 + each search's match"), `several_or_fallback` (any
error writing the searches -> vector-section). The searches appear in Langfuse as the
`write-searches` step. Checks: 15 tests pass (3 new, tests/test_several_searches.py, including
the fallback); with the saved searches, the app code sends exactly the graded text for all 84
questions of the three sets. End to end, "Can I pay a new employee a lower wage during their
training period?" (h12) answered "**No.** ... must still be paid at least the minimum rates"
and cited 146-1.2 without stating $17.00: the same short answer as in the graded run.
The batch_eval and cut_eval "today" arms are pinned to vector-section so they still mean the
old search.

## Why answers are still partly correct (free, fixed several searches, 2026-12-30)

All 17 partly correct answers of the fixed version (54: 3, holdout: 3, holdout2: 11; none
incorrect), read by hand with the judge's missing facts and the needed-passage count
(scripts/cut_eval.py), sorted by main cause:

| Main cause | Count | Questions |
|---|---|---|
| Needed passage did not reach the model | 10 | q049, h05, h08, h09, h16, h17, h18, h20, h21, h25 |
| Passage was there, the model left the fact out | 6 | q002, q017, h12, h13, h19, h22 |
| The rule is not in our documents (and the answer did not say so) | 1 | h14 |
| Grade or expected answer debatable (main cause) | 0 | |

- Not reached: mostly questions that need 3 to 6 rules (h09 6 wage rules, h20 6 documents,
  h25 5 ADA rules, h16 5); the answer used what it got. h05 got 208.1 but not the Table
  208.2 counts, and said so.
- Left out: q002 gives 41°F without the fish, egg and time exceptions; q017 gives "$200 to
  $350" without the levels; h12 says "at least the minimum rates" without $17.00; h13 says
  the sources do not state the overtime rate though 29 CFR 531.37 says 1.5 times; h19 omits
  the NYC infected-wound bar (81.13 was sent); h22 omits the 04M fines ($200-$350, sent).
- Not in documents: h14 cites 81.43 (patron illness) as the NYC rule for an employee's
  diagnosis instead of saying the NYC reporting rule could not be confirmed.
- Debatable, secondary: h08's expected answer gives the uniform maintenance rates for outside
  NYC ($19.85/$15.80/$9.55); the answer's NYC rates ($21.10/$16.75/$10.10) match the source.
  Fixing the expected answer needs Shruti's OK. h18: the judge marked a flat "No" as inference.
So search still causes most partial answers (10 of 17), almost all on multi-rule questions;
a prompt can reach at most the 6 + 1.

## Prompt v5 draft (2026-12-30, not graded, not the default)

rag/prompts.py ANSWER_SYSTEM_V5 = v2 with these changes (no wording from eval questions):
1. New bullet: "State the governing facts the sources hold, not a description of them: the
   number itself (amount, rate, temperature, time, count) rather than "the minimum rate" or
   "the required temperature"; the condition it depends on; and the city or state rule that
   applies to this reader when one exists, next to any federal rule. When the value differs
   by level, category, size or date, give the value for each one that can apply to the
   reader. Keep every exception and stricter limit in the rule that answers the question."
2. v4's list rule: "Answer every part of the question. When the question asks what to keep,
   bring, post or do, list each item the sources require, one bullet each, and do not say the
   list is complete unless the sources say so."
3. Layout: "a simple answer is a few sentences" (was "one to three sentences"), plus "Length
   follows the facts: never drop a value, exception or condition to make the answer shorter."
4. "Use "partial" when the sources answer only part of the question: give the part they
   answer, then say in one sentence what could not be confirmed from them."
5. v4's "only one level" wording (mention a missing level only when the sources show it has
   its own rule, and say it could not be confirmed).
6. Last line "Keep it practical" (was "Keep it short and practical"). v4's "Keep it tight" and
   "different situation" rules are not included. The "Not covered by these documents." rule
   is v2's, unchanged.
Targets: q002, q017, h12, h13, h19, h22 (left out), h14 (could not be confirmed), and the
short correct answers q004, q015, q021.
Test, fixed search with the saved searches, batch, Haiku judge, about $0.020 a question:
- Full: all 69 covered + 15 should-decline = 84 questions, about $1.75 (cap $2.00). Gives
  per-set numbers for the same five rules and catches padding (word counts, relevance).
- Smaller: the 9 targets + 25 already-correct ones spread over the three sets + the 15
  should-decline = 49, about $1.00 (cap $1.20).
- Optional control: the 7 left-out/h14 targets again with v2, about $0.15, to tell the
  prompt's effect from answer-to-answer variation.

### h08 expected answer corrected (2026-12-30, Shruti's OK)

The uniform maintenance rates in h08's expected answer were the "Remainder of state" row of
12 NYCRR 146-1.7(a) ($19.85 / $15.80 / $9.55). Replaced, in that bracket only, with the NYC
row (large and small employers): $21.10 over 30 hours a week, $16.75 for more than 20 but
fewer than 30, $10.10 for 20 or fewer. The notes field records the change and the old
figures. Earlier h08 grades were made against the old wording; the judge's "contradiction" on
h08 came from it. h08's needed sections are unchanged.

### Prompt v5, small test (2026-12-30, batch, $0.350)

Fixed several searches with the saved searches, Haiku judge. v5 on the 7 targets and 3 short
correct answers (`20261230-144742_judge_batch-fixed-v5-small`); v2 again on the 7 targets
(`20261230-144743_judge_batch-fixed-v2-repeat`). Grade / faithfulness / relevance / words /
targeted fact stated:

| Q | saved v2 | v2 again | v5 |
|---|---|---|---|
| q002 (fish, egg exceptions) | 0.5 / 1 / 1 / 11 / no | 1 / 1 / 0.5 / 194 / yes | 1 / 1 / 0.5 / 273 / yes |
| q017 (fine per level) | 0.5 / 1 / 0.5 / 32 / no | 1 / 1 / 0.5 / 168 / yes | 1 / 1 / 0 / 288 / yes |
| h12 ($17.00) | 0.5 / 1 / 1 / 29 / no | 0.5 / 1 / 1 / 26 / no | 1 / 0.8 / 0.5 / 168 / yes |
| h13 (1.5 times) | 0.5 / 0.79 / 0.5 / 240 / no | 0.5 / 0.78 / 0.5 / 200 / no | 0.5 / 0.95 / 0.5 / 293 / yes |
| h14 (NYC rule not confirmed) | 0.5 / 1 / 0.5 / 178 / no | 1 / 1 / 0.5 / 170 / no | 1 / 1 / 0.5 / 226 / yes |
| h19 (NYC infected-wound bar) | 0.5 / 0.5 / 1 / 57 / yes | 0.5 / 0.95 / 0.5 / 240 / yes | 0.5 / 0.89 / 0.5 / 250 / yes |
| h22 (roach fines) | 0.5 / 0.79 / 0.5 / 213 / no | 0.5 / 0.67 / 1 / 39 / no | 0.5 / 0.67 / 1 / 32 / no |
| q004 (short, correct) | 1 / 1 / 1 / 24 | | 1 / 0.93 / 0.5 / 152 |
| q015 (short, correct) | 1 / 1 / 1 / 13 | | 1 / 1 / 0.5 / 181 |
| q021 (short, correct) | 1 / 1 / 1 / 12 | | 1 / 1 / 0.5 / 88 |

- Targets correct: saved v2 0 of 7, v2 again 3 of 7 (q002, q017, h14), v5 4 of 7 (+h12).
  Much of the "left out" group is answer-to-answer variation: v2 alone fixed 3 of 7.
- Targeted fact stated: v2 again 3 of 7, v5 6 of 7 (all but h22, which v5 answered in 32
  words). h12 is the clearest prompt effect: v2 left out $17.00 three times (graded, repeat,
  live check), v5 stated it.
- Padding: on the 10, mean words 81 (saved v2) -> 195 (v5), mean relevance 0.80 -> 0.50; the
  three short correct answers stay correct but go from 12-24 words to 88-181 and from
  relevance 1 to 0.5 (judge: thermometer, scoring and procedure details not asked for).
- Faithfulness: h12 v5 0.8 ("training time is generally working time" not in the sources).

### Prompt v6 draft (2026-12-30, not graded, not the default)

v2 plus two changes, nothing else (layout and "Keep it short and practical" stay):
1. New bullet, before "Cite every factual claim": "When the rule that answers the question
   states a number (amount, rate, temperature, time, count), give the number itself, not a
   description of it such as "the minimum rate", with the condition it depends on and the
   city or state version of that rule when the sources hold one. If the number differs by
   level, category or size, give each value that can apply to the reader. Take these only
   from the rule that answers the question, not from rules next to it."
2. "Use "partial" when the sources answer only part of the question: give the part they
   answer, then say in one sentence what could not be confirmed from them."
Planned test (listed before any run): the 7 targets (q002, q017, h12, h13, h14, h19, h22), the
3 short correct answers (q004, q015, q021), and 10 already-correct answers drawn at random
(seed 20261230) from the 49 correct answers of the fixed version not already listed: q006,
q008, q011, q028, q034, q035, q050, q051, q052, q053 (the pool is mostly the first set, and so
is the draw). v6 and v2 on all 20, fixed search with saved searches, batch, Haiku judge:
40 answers, about $0.80 (cap $0.95). Needs Shruti's yes.
Decision rule (written before grading, last prompt experiment): v6 becomes the default only
if, against the fresh v2 run on the same 20 questions, (1) mean correctness is higher, (2) no
answer correct with v2 becomes incorrect, (3) no governing NYC or NY rule is lost (read by
hand), (4) mean relevance is at most 0.03 lower, (5) mean faithfulness is not lower.
Otherwise v2 stays.

### v6 result (graded 2026-12-30, batch, $0.792)

v6 (`20261230-152252_judge_batch-fixed-v6-test`) and a fresh v2 (`..._152255_..._v2-test`) on the
20 listed questions, all 80 requests succeeded.

| | correct / partial / incorrect | correctness | faithfulness | relevance | mean words |
|---|---|---|---|---|---|
| v2 (fresh) | 14 / 6 / 0 | 0.850 | 0.940 | 0.550 | 162 |
| v6 | 15 / 5 / 0 | 0.875 | 0.957 | 0.500 | 170 |

Per question, v2 -> v6 correctness (relevance): only h12 changed grade, 0.5 -> 1 ($17.00
stated; relevance 1 -> 0.5). Relevance also fell on q021 (1 -> 0.5) and q028 (0.5 -> 0) and
rose on q053 (0.5 -> 1). All other questions: same grade and relevance. Note the fresh v2
answered q002, q017, q004, q015 in 130-200 words, unlike the saved run's 11-32: answer
length itself varies from run to run.
NYC/NY citations dropped: q004 and h22 no longer cite Appendix 23-A (scoring table); q004
still gives 81.09's 165°F rule and h22 the 23-B closure rule, so no governing rule is lost.
Rule: (1) correctness higher, 0.850 -> 0.875: pass. (2) no correct -> incorrect: pass.
(3) no governing NYC/NY rule lost: pass. (4) relevance at most 0.03 lower: 0.550 -> 0.500,
-0.05: FAIL. (5) faithfulness not lower, 0.940 -> 0.957: pass.
v6 fails rule 4, so v2 stays the default. The difference is one question's grade (h12) and
small, noisy relevance moves on four questions.

## Where the evals stand (2026-12-30, evals closed)

**What the app uses now:** search `RETRIEVER=several-section` (Haiku writes 3-4 searches; the
question and each search are vector searches merged by rank fusion; top 8 sections, each with
every search's best chunk; city section; references; falls back to `vector-section` if
writing the searches fails), answer prompt `ANSWER_PROMPT=v2`, answers by Sonnet 5.5.
Switching back is one line each in `.env` (docs/running-the-app.md).

**Latest scores** (several searches + v2, graded 2026-12-30 with the Haiku 5.5 judge through
the batch API; holdout2 partly sync; runs `..._132157_..._fixed-combined` and
`..._140910_..._fixed-h2-combined`):

| Set | covered: c / p / i | correctness | faithfulness | relevance | citation precision | should-decline declined |
|---|---|---|---|---|---|---|
| original 54 | 48: 45 / 3 / 0 | 0.969 | 0.96 | 0.57 | 0.53 | 6 / 6 |
| holdout | 7: 4 / 3 / 0 | 0.786 | 0.96 | 0.57 | 0.44 | 4 / 4 |
| holdout2 (h29 skipped) | 14: 3 / 11 / 0 | 0.607 | 0.90 | 0.57 | 0.47 | 3 / 5 (h26, h30 got "the sources don't say" answers, judged correct) |

No confident wrong answers on any set. Against the targets: correctness 0.85 is met on the
original 54 only; faithfulness 0.95 on the first two sets, not holdout2; relevance 0.67 and
citation precision 0.59 are not met on any set. With the old search the same sets scored
0.875, 0.643 and 0.286 (holdout2 from the 2026-12-29 answers).

**Still partly correct, and why** (17 answers): 10 the needed passage did not reach the
model (multi-rule questions needing 3-6 rules: q049, h05, h08, h09, h16, h17, h18, h20, h21,
h25); 6 the passage was there and the answer left the fact out (q002, q017, h12, h13, h19,
h22), largely run-to-run variation (a fresh v2 run fixed 3 of 7, v5 4, v6 changed only h12);
1 the NYC rule is not in the documents (h14). h08's expected answer was corrected after its
last grading (NYC uniform rates), so its grade there is against the old key.

**Not tested:**
- No fresh, unseen question set on this version: all three sets were used to develop it, so
  the scores are optimistic. A new set written by someone who has not seen the answers is
  the honest next measure.
- Graded with the saved searches, not live ones; the app writes searches fresh each time
  (checked identical code path; searches themselves vary).
- One grading per answer with a cheaper judge (Haiku, not the original Opus judge): grades,
  relevance most, move between runs by about the size of the differences above.
- The UI and API end to end with the new search beyond one question; latency under load;
  the city section and references with other cities (only NYC is loaded).
