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
- The NY wage order summary has no section numbers: it is one section, page by page.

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
  surfaces". Query rewriting or hybrid search (weeks 2 to 3) should fix this.

Retrieve and answer (`rag/retrieval.py`, `rag/chain.py`, `POST /ask`):

- Top-5 vector search over all layers at once. A comparison question ("is NYC stricter
  than the Food Code?") can fill all 5 slots with NYC chunks and never see the federal rule;
  the model then says it cannot compare. Retrieving per layer is a weeks 2 to 3 experiment.
- Citation ids are checked against the retrieved chunks, but whether each claim is really
  supported by its chunk is not checked yet (the week 4 verifier does that).
- Nothing is written to `audit_log` yet (weeks 5 to 6).
