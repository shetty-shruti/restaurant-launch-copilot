# Architecture

```
            ingestion path (weeks 5 to 6)
 NYC Open Data ──> Go poller ──> Kafka: inspections.new ──> Python worker ──> Postgres + pgvector
 (inspections)                                                  │                      ▲
                                                                └─> inspections.indexed │
                                                                                        │
            query path                                                                  │
 Streamlit ──> FastAPI /ask ──> RAG chain (weeks 1 to 3) ───────────────────────────────┤
                            └─> LangGraph agent (week 4) ──> tools ─────────────────────┘
                                   planner → tool loop → writer → verifier
                                                    │
                                                    └─> Langfuse traces, audit_log
```

Rule documents (FDA Food Code, NYC Health Code Article 81, eCFR) change rarely, so
`make ingest` loads them in a batch. Every document and chunk carries a jurisdiction
(`federal`, `us-ny-nyc`, ...), and each city's inspection data has its own adapter, so
adding a city (Chicago next) means new documents and one new adapter.

Until the Kafka path exists, `make ingest` runs `ingest/pipeline.py` and writes to Postgres directly.

## What runs today (local, weeks 0 to 1)

The diagram above is the full plan. What is built so far runs entirely on one PC:

| Program | Port | Started with | Role |
|---|---|---|---|
| FastAPI app in Uvicorn | 8000 | `make api` | The backend. All RAG work happens behind `POST /ask`. Uvicorn is the web server and FastAPI the app inside it (like Tomcat running a Spring Boot app). |
| Streamlit | 8501 | `make ui` | The web page: question box and answer. No RAG logic; it only calls the API over HTTP (`API_URL`, default `http://localhost:8000`). |
| Postgres + pgvector (Docker) | 5432 | `docker compose -f infra/docker-compose.yml up -d db` | Documents, chunks with their embeddings, inspection rows. |
| Langfuse (Docker, separate install) | 3000 | `docker compose up -d` in the Langfuse folder | Records a trace of each question. Optional: tracing is off when its keys are not set. |

The API and UI are separate programs so either can change on its own: the UI can be
replaced, or `/ask` called from a script or the eval, without touching the RAG code, and
later each can be deployed and scaled separately. With Streamlit stopped,
http://localhost:8000/docs (FastAPI's built-in test page) can still call `/ask`.

Only the Claude call (Anthropic API) leaves the PC. Embeddings (bge-small) run locally.
Loading documents (`make download`, `make parse`, `make index`) is a separate batch step,
run when the documents change, not on every question.

Not built yet: the Go poller and Kafka (weeks 5 to 6), the LangGraph agent and verifier
(week 4), and any cloud deployment. On AWS the plan is the API as a container (for example
on ECS Fargate) with Postgres on RDS; the UI would need its own container.

## How a question flows through `/ask`

```
Browser ──> Streamlit :8501 ──> FastAPI :8000  POST /ask
app/main.py          ask(req)                    the "controller"
  └─ rag/chain.py    answer(req)                 the "service"
       1. rag/retrieval.py   vector_search()
            ├─ rag/embeddings.py   embed_query()   (bge-small, local)
            └─ app/db.py           connect()       (Postgres + pgvector)
       2. chain.py           build_prompt()
            └─ rag/prompts.py      ANSWER_SYSTEM, ANSWER_USER, SOURCE_BLOCK
       3. rag/llm.py         complete_json()  ──> Claude (Anthropic API)
       4. chain.py           keep valid citation ids, build Citation objects
  <── AskResponse as JSON
```

`app/main.py` only does the web part, like a `@PostMapping("/ask")` method in a Spring
controller: it receives the request, validates the JSON against `AskRequest` in
`app/schemas.py`, calls `rag.chain.answer()`, and returns an `AskResponse` (a model error
becomes HTTP 502). The RAG work is plain Python in `rag/`, which is why the eval can test
retrieval directly without going through the API.

1. **Retrieve** (`rag/retrieval.py answer_search`, default `RETRIEVER=vector-section`).
   The question is embedded with bge's query prefix, and one SQL query returns the 5
   closest chunks by cosine distance (`<=>`, HNSW index with `hnsw.ef_search = 200`). The
   jurisdiction filter is layered: a `us-ny-nyc` question (the default) searches
   `us-ny-nyc`, `us-ny` and `federal`. Then, in order:
   - a chunk from FDA Food Code annex commentary ("Annex 3 3-201.11") is swapped for the
     rule it discusses (3-201.11), when that section exists (`rules_not_commentary`);
   - each chunk is expanded to its whole section (up to 3,000 tokens a section, 9,000 in all);
   - a second search with the city named adds the best section not found yet (city section);
   - up to 2 sections that the sent text refers to ("Table 208.2", "§81.09",
     "¶ 3-501.17(A)") are added (`with_references`).
2. **Augment (build the prompt).** The chunks are numbered [1] to [5] inside `<sources>`
   tags, above the question. The system prompt says to use only those sources, cite them
   by number, bold the direct answer, say which rule is stricter when city and federal
   differ, and reply "Not covered by these documents." when they do not answer it. The
   tags also mark the chunks as data, not instructions.
3. **Generate.** Claude (`LLM_MODEL_LARGE`) replies through structured outputs, so the
   reply always matches `LLMAnswer`: answer, citation_ids and confidence
   (`high`, `partial`, `not_found`).
4. **Ground the citations.** Citation ids that do not match a retrieved chunk are dropped,
   and the rest become `Citation` objects with a link to the official document (the eCFR
   section page, or `#page=N` for PDFs). The response also carries all 5 retrieved chunks
   with their scores (`retrieved`), the model name and the Langfuse trace URL.

Steps 1 to 3 are the R, A and G of RAG. Claude sees only those 5 chunks, so if step 1
misses the right one the answer cannot be right; that is why the eval measures retrieval
first. To watch a question go through, set a breakpoint in `answer()` in `rag/chain.py`,
run `python -m rag.chain "your question"`, or open the question's trace in Langfuse, which
shows the vector search and the Claude call as separate steps.

## Known limitations of the data load (week 1)

Inspections (`ingest/inspections.py`, NYC Open Data `43nn-pn8j`):

- The city's dataset only covers restaurants that are active today, over a rolling window
  of up to 3 years before each restaurant's latest inspection. It is not a full history.
- Loads are insert-only. Rows are deduplicated by `row_hash` (a hash of the row's content),
  so if the city edits a record, the edited row gets a new hash and is inserted as a new
  row, and the old version stays. Nothing is updated or deleted.
- Restaurants that close drop out of the city's dataset but stay in our table.
- Violations include citations not yet adjudicated, which may later be dismissed, and the
  city warns the data has some data-entry errors and missing values.

Rule documents (`ingest/download.py`):

- A new edition (a new eCFR amendment date or a new version label) adds a row to
  `documents`; the old row is not retired. Retrieval will need to pick the latest version
  once chunking exists.

Parsing (`ingest/parse.py`, output in `data/processed/`):

- PDF headings are found with one regex per document (in `data/sources.yaml`), so a new
  PDF needs its pattern checked by hand. eCFR XML needs no patterns.
- Tables are rebuilt only where `parse.tables` is on (wage order, Chapter 23). The Food
  Code's tables (e.g. cooking temperatures) still come out as loose lines.
- Chapter 23's inspection worksheet (Appendix 23-A) has merged multi-line cells and comes
  out messy; Appendix 23-B is one 77k-character section that could be split per
  violation code.
- Table header rows are not repeated on later pages, so a row like
  "15-01 | ... | $1,000 | $2,000" loses which column is which once it is chunked alone.
- The NY wage order summary has no section numbers: it is one section, page by page. The
  full order (`12 NYCRR 146`, added Dec 29) is split by its § headings into 42 sections;
  its rate sections list every year since 2016, so old rates sit next to the current ones.

Chunking and embedding (`rag/chunking.py`, `ingest/index.py`, check with `scripts/check_index.py`):

- Chunks are ~450 bge tokens with ~50 overlap, never crossing a section, plus a one-line
  header (source, section, heading). bge-small reads at most 512 tokens, so nothing larger
  can be embedded in full.
- Small sections are not merged: the ADA's many short subsections average ~120 tokens per
  chunk, while the eCFR parts average 400+.
- The header repeats the heading that the section's first line already contains.
- The Food Code's table of contents is indexed as unsectioned text and can show up in
  search results.
- Known retrieval miss: "accessible tables" does not find ADA 226.1, which says "dining
  surfaces". Hybrid search, a small-model question rewrite and bge-base did not fix it
  (eval/RESULTS.md).

Retrieve and answer (`rag/retrieval.py`, `rag/chain.py`, `POST /ask`):

- Top-5 vector search over all layers at once. A comparison question ("is NYC stricter
  than the Food Code?") can fill all 5 slots with NYC chunks and never see the federal rule;
  the model then says it cannot compare. Retrieving per layer is a weeks 2 to 3 experiment.
- Citation ids are checked against the retrieved chunks, but whether each claim is really
  supported by its chunk is not checked yet (the week 4 verifier does that).
- Nothing is written to `audit_log` yet (weeks 5 to 6).
