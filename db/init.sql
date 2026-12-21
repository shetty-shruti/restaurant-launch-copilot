-- Runs once when the Postgres container is first created (an empty data volume).
-- After editing this file, reset the database:  docker compose down -v; docker compose up -d db
CREATE EXTENSION IF NOT EXISTS vector;

-- Jurisdiction ids used across all tables:
--   'federal'    rules that apply everywhere in the US (FDA Food Code, eCFR, ADA)
--   'us-ny'      New York State rules that apply in every NY city (e.g. the hospitality wage order)
--   'us-ny-nyc'  New York City; a new city gets its own id, e.g. 'us-il-chicago'
-- A city question searches its own id, its state's id (the prefix: us-ny-nyc -> us-ny) and 'federal'.

-- ---------------------------------------------------------------------------
-- RAG side: rule documents and their chunks
-- ---------------------------------------------------------------------------

-- One row per source document (a PDF or eCFR part), e.g. "FDA Food Code 2022".
CREATE TABLE IF NOT EXISTS documents (
    id             SERIAL PRIMARY KEY,
    jurisdiction   TEXT NOT NULL,          -- 'federal', 'us-ny-nyc', ...
    source         TEXT NOT NULL,          -- short name shown in citations, e.g. 'NYC Health Code Article 81'
    title          TEXT NOT NULL,          -- full title from the document
    publisher      TEXT,                   -- 'FDA', 'NYC DOHMH', 'eCFR', ...
    doc_type       TEXT,                   -- 'code', 'regulation', 'guidance', 'guide'
    url            TEXT NOT NULL,          -- where it was downloaded from (citation link)
    local_path     TEXT,                   -- file under data/raw/ (kept out of git)
    version        TEXT NOT NULL DEFAULT '',  -- edition or amendment, e.g. '2022', 'amended 2024-03'
    effective_date DATE,                   -- when this version took effect, if known
    content_sha256 TEXT,                   -- hash of the downloaded file: skip re-ingest if unchanged
    page_count     INTEGER,
    retrieved_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (jurisdiction, source, version)
);

-- 384 dimensions matches BAAI/bge-small-en-v1.5; change if you switch models.
-- jurisdiction and source are copied from documents so search can filter without a join.
CREATE TABLE IF NOT EXISTS chunks (
    id           SERIAL PRIMARY KEY,
    document_id  INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index  INTEGER NOT NULL,         -- position within the document (0, 1, 2, ...)
    jurisdiction TEXT NOT NULL,
    source       TEXT NOT NULL,
    section      TEXT,                     -- e.g. '81.09', '3-501.16', '29 CFR 1910.22'
    heading      TEXT,                     -- section heading text, if the parser found one
    page_start   INTEGER,                  -- PDF pages the chunk came from (for citations)
    page_end     INTEGER,
    url          TEXT NOT NULL,            -- citation link (document url, plus #page=N if useful)
    content      TEXT NOT NULL,
    token_count  INTEGER,
    embedding    vector(384),
    tsv          tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (document_id, chunk_index)
);
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_filters ON chunks (jurisdiction, source, section);

-- ---------------------------------------------------------------------------
-- Exact-numbers side: restaurant inspection results from city open data
-- ---------------------------------------------------------------------------

-- One row per violation per inspection, the same grain as NYC Open Data dataset 43nn-pn8j
-- (an inspection with no violations is one row with violation_code NULL).
-- Common columns are filled by each city's adapter; anything city-specific stays in raw.
CREATE TABLE IF NOT EXISTS inspections (
    id                    BIGSERIAL PRIMARY KEY,
    jurisdiction          TEXT NOT NULL,   -- 'us-ny-nyc', ...
    restaurant_id         TEXT NOT NULL,   -- the city's permit/licence id (NYC: CAMIS)
    restaurant_name       TEXT,            -- NYC: DBA
    borough               TEXT,            -- NYC: BORO (other cities: district or ward)
    address               TEXT,            -- building + street
    zipcode               TEXT,
    cuisine               TEXT,
    latitude              DOUBLE PRECISION,
    longitude             DOUBLE PRECISION,
    inspection_date       DATE,            -- NYC uses 1900-01-01 for "not yet inspected": store NULL
    inspection_type       TEXT,            -- e.g. 'Cycle Inspection / Initial Inspection'
    action                TEXT,            -- e.g. 'Violations were cited in the following area(s).'
    violation_code        TEXT,            -- NYC codes like '04L' map to Health Code Article 81
    violation_description TEXT,
    critical              BOOLEAN,         -- NYC: CRITICAL FLAG = 'Critical'
    score                 INTEGER,         -- NYC: lower is better (0-13 = A)
    grade                 TEXT,            -- NYC: A, B, C, N, Z, P; NULL if not graded
    grade_date            DATE,
    record_date           DATE,            -- date the city extracted the row
    raw                   JSONB NOT NULL,  -- the original row, untouched
    row_hash              TEXT NOT NULL,   -- sha256 of the source row: rows have no id, so this dedupes reloads
    ingested_at           TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (jurisdiction, row_hash)
);
CREATE INDEX IF NOT EXISTS inspections_restaurant ON inspections (jurisdiction, restaurant_id, inspection_date);
CREATE INDEX IF NOT EXISTS inspections_violation ON inspections (jurisdiction, violation_code);
CREATE INDEX IF NOT EXISTS inspections_date ON inspections (jurisdiction, inspection_date);

-- ---------------------------------------------------------------------------
-- Audit trail for every question the app answers
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS audit_log (
    id                  BIGSERIAL PRIMARY KEY,
    user_id             TEXT,
    question            TEXT NOT NULL,
    jurisdiction        TEXT,              -- filter the user picked, if any
    retrieved_chunk_ids INTEGER[],
    tool_calls          JSONB,
    answer              TEXT,
    model               TEXT,
    cost_usd            NUMERIC(10, 6),
    low_confidence      BOOLEAN DEFAULT false,
    created_at          TIMESTAMPTZ DEFAULT now()
);
