# Running the app (Windows, PowerShell)

The steps to start, use and stop everything on this PC, plus the commands used most often.
For what each program does and how a question flows through `/ask`, see
[architecture.md](architecture.md) ("What runs today" and "How a question flows").

All commands run from the project folder unless a step says otherwise:

```powershell
cd C:\Shruti\MyProject\restaurant-launch-copilot
```

Keys and settings come from `.env` in the project folder (copy `.env.example` once and fill
it in). Never commit `.env`.

## Start everything (every day)

Order matters: Docker first, then the database, then the API, then the UI.
The API and the UI each keep running in their own PowerShell window (or IntelliJ terminal tab).

### 1. Docker Desktop

Start Docker Desktop from the Start menu and wait until it says the engine is running.

Check: `docker ps` prints a table (possibly empty) instead of an error.

### 2. Langfuse (tracing, optional)

Langfuse has its own install, separate from the project:

```powershell
cd C:\Shruti\MyProject\langfuse
docker compose up -d
cd C:\Shruti\MyProject\restaurant-launch-copilot
```

Check: http://localhost:3000 shows the Langfuse login page (it can take a minute after
start). Project: `my-sec-llm-project`.

The app runs without it: tracing is simply off when the Langfuse keys are not set or
Langfuse is down.

### 3. Project database (Postgres + pgvector)

Start only the `db` service from the project's compose file:

```powershell
docker compose -f infra/docker-compose.yml up -d db
```

Check: `docker compose -f infra/docker-compose.yml ps` shows `db` as running, with port
5432. To look inside:

```powershell
docker compose -f infra/docker-compose.yml exec db psql -U copilot -c "SELECT count(*) FROM chunks;"
```

Do not use `make up` or `docker compose -f infra/docker-compose.yml up -d` without `db`:
the project's compose file still contains an old Langfuse v2 that also wants port 3000 and
clashes with the real Langfuse from step 2. (Langfuse's own Postgres is on 5433, so the
project database keeps 5432.)

### 4. Python environment

In every new PowerShell window:

```powershell
.\.venv\Scripts\Activate.ps1
```

Check: the prompt starts with `(.venv)`, and `python --version` shows 3.14.

If PowerShell refuses to run the script, allow local scripts once:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

Only after `pyproject.toml` changes (new dependencies), reinstall:

```powershell
python -m pip install -e .
python -m pip install --group dev    # ruff, mypy, pytest, pre-commit (needs pip >= 25.1)
```

### 5. API (FastAPI, port 8000)

In its own window, with the venv active:

```powershell
uvicorn app.main:app --reload
```

Check: http://localhost:8000/health returns `{"status":"ok"}`.
http://localhost:8000/docs is FastAPI's test page, where `POST /ask` can be tried without the UI.

`--reload` restarts the API whenever a `.py` file changes. The first question after a start
is slower because the embedding model (bge-small) loads then.

### 6. UI (Streamlit, port 8501)

In another window, with the venv active:

```powershell
streamlit run ui/streamlit_app.py
```

It usually opens the browser by itself. Check: http://localhost:8501 shows
"Restaurant Launch Copilot". The UI needs the API from step 5; if a question fails
with a connection error, the API is not running.

## Stop everything

1. In the API and UI windows, press `Ctrl+C`.
2. Stop the project database (the data is kept):

   ```powershell
   docker compose -f infra/docker-compose.yml stop db
   ```

3. Stop Langfuse (its data is kept too):

   ```powershell
   cd C:\Shruti\MyProject\langfuse
   docker compose stop
   ```

4. Quit Docker Desktop if you like.

Never add `-v` to `docker compose down`: it deletes the volumes, which means the whole
database (all chunks and the 295k inspection rows) or all Langfuse traces.

## Everyday commands

All need the venv active and the database running (step 3). The ones marked "Claude"
call the Anthropic API and cost money.

### Smoke test (does every part work?)

```powershell
python scripts/smoke_test.py
```

Six checks in order (config, embedding, database, retrieval, llm, langfuse), each
PASS, FAIL with the reason, or SKIP when an earlier check failed. Ends with `6/6 checks passed`.
One Claude call.

### Ask one question from the terminal (no API, no UI)

```powershell
python -m rag.chain "At what temperature must cold food be held in NYC?"
```

Runs the same chain as `/ask`. Handy with a breakpoint in `answer()` in `rag/chain.py`. Claude.

### Retrieval eval (no LLM, free)

```powershell
python -m eval.run_eval                              # all questions, saves eval/runs/<time>_baseline.json
python -m eval.run_eval --label my-experiment        # name the run file after the experiment
python -m eval.run_eval --show q017                  # what came back for one question (* = gold)
python -m eval.run_eval --retriever vector-exact     # exact search: use when comparing experiments
python -m eval.run_eval --retriever hybrid           # keyword + vector search (also: keyword)
python -m eval.run_eval --no-save                    # print only, no run file
```

Prints hit@5 and MRR. Current baseline: hit@5 0.83, MRR 0.66 (see `eval/RESULTS.md`).

### Judge (answer quality, Claude)

```powershell
python -m eval.judge --ids q001,q033        # just these questions
python -m eval.judge --limit 5              # the first 5 questions
python -m eval.judge --ids q017 --retriever hybrid   # answers built on hybrid search
python -m eval.judge --rejudge eval/runs/<run>.json   # re-score saved answers, judge calls only
python -m eval.judge                        # all 53 questions (about $2 to 3)
```

Each question costs 2 Claude calls: one answer (Sonnet) and one judge verdict (Opus).
The API does not need to be running; the judge calls the chain directly. Results go to
`eval/runs/<time>_judge_<label>.json`. Details: [eval/README.md](../eval/README.md).

Columns in the printed table, each 0 to 1:

| Column | Score | Asks |
|---|---|---|
| faith | faithfulness | Is every claim backed by the retrieved chunks? |
| c.sup | cited support | Is each claim backed by the chunk it cites? |
| corr | correctness | Does it match the expected answer? |
| relev | relevance | Does it lead with what was asked, without history, side rules or disclaimers? |
| c.pre / c.rec | citation precision / recall | Do the citations point at the gold sections, and cover them? (plain code, no LLM) |

### Switch the app's search and answer prompt

Since 2026-12-29 `/ask` (and so the UI) uses `vector-section`: vector search for the top 5
chunks, then the whole sections they come from (up to 3,000 tokens a section, 9,000 in all),
with answer prompt `v2`. These two lines in `.env` choose them:

```
RETRIEVER=vector-section
ANSWER_PROMPT=v2
```

Other searches: `vector` (the old baseline: 5 chunks only), `hybrid` (keyword plus vector,
merged with reciprocal rank fusion), `vector-rerank` (top 30 reranked by bge-reranker-base;
adds ~8 s a question on a laptop CPU). `ANSWER_PROMPT=v1` is the original prompt, without the
rule that leaves out side rules. To go back to the old baseline set `RETRIEVER=vector` and
`ANSWER_PROMPT=v1`. Restart the API afterwards
(`Ctrl+C`, then `uvicorn app.main:app --reload` again): `--reload` only watches `.py`
files, not `.env`. The trace name in Langfuse shows which one ran (`vector-search` or
`hybrid-search`).

The evals don't need the `.env` change: `--retriever hybrid` picks the search for one run
(`eval.judge` without it uses `RETRIEVER` from `.env`). Results so far are in
`eval/RESULTS.md`.

### Re-parse and re-index documents

Run after changing `ingest/parse.py`, `rag/chunking.py` or a document's settings in
`data/sources.yaml`. One document (use its `source` name from `data/sources.yaml`, in quotes):

```powershell
python -m ingest.parse --only "NYC Rules Chapter 23 (Inspections)"
python -m ingest.index --only "NYC Rules Chapter 23 (Inspections)"
```

All 14 documents (leave out `--only`):

```powershell
python -m ingest.parse
python -m ingest.index
```

`ingest.parse` writes `data/processed/`, and `ingest.index` replaces that document's old
chunks in the database, so it is safe to re-run. Indexing everything takes a few minutes
(embedding runs on the CPU).

Then check the result and re-run the retrieval eval so the baseline is still right:

```powershell
python scripts/check_index.py                      # health checks and sample searches
python scripts/check_index.py "accessible tables"  # top 5 chunks for your own query
python -m eval.run_eval --label reindex
```

### Download documents or inspection data again (rarely)

```powershell
python -m ingest.download                    # fetch new documents from data/sources.yaml
python -m ingest.download --refresh          # re-download files already on disk
python -m ingest.download --only "FDA Food Code"
python -m ingest.inspections                 # NYC inspection rows (needs SOCRATA_APP_TOKEN)
python -m ingest.inspections --limit 1000    # a small test load
```

## Commit and push

Done by hand, from PowerShell in the project folder with the venv active (the pre-commit
hooks need it). The remote is `origin`, https://github.com/shetty-shruti/restaurant-launch-copilot.

### Once per checkout

```powershell
git config user.name "Shruti Shetty"
git config user.email "32474614+shetty-shruti@users.noreply.github.com"
git config core.autocrlf input
pre-commit install
```

- The no-reply email keeps your personal address out of the public history. `--author`
  alone is not enough, because the committer email comes from `user.email`.
- `core.autocrlf input` turns Windows line endings (CRLF), which editors on this PC
  sometimes save, back into LF when files are staged. The repository uses LF; without
  it, a file saved with CRLF shows every line as changed.
- `pre-commit install` only needs to run once. After that, ruff, ruff-format and mypy
  run on every `git commit`.

Check: `git config user.email` prints the no-reply address.

### Every commit

1. See what changed:

   ```powershell
   git status
   git diff --stat
   ```

   `.env`, `.venv/`, `data/raw/`, `data/processed/` and `eval/runs/` are git-ignored and
   must not show up. If `git diff --stat` shows hundreds of changed lines in a file you
   barely touched, it is line endings: check `core.autocrlf` above.

2. Optional, before committing: run the tests and the same checks the hooks run.

   ```powershell
   pytest
   ruff check .
   ruff format --check .
   mypy app rag agent ingest
   ```

3. Stage everything, then check the list once more:

   ```powershell
   git add -A
   git status
   ```

4. Commit:

   ```powershell
   git commit -m "Short summary of the change"
   ```

   If a hook fails, the commit is not made. If ruff or ruff-format fixed files themselves
   ("files were modified by this hook"), stage the fixes and run the same commit again:

   ```powershell
   git add -A
   git commit -m "Short summary of the change"
   ```

   If mypy fails, fix the type error it names, then stage and commit again.

5. Check the author, then push:

   ```powershell
   git log -1 --format="%an <%ae>"
   git push
   ```

   The log line must show the no-reply email. GitHub Actions then runs CI on the push:
   see the repository's Actions tab.

## When something does not start

| Symptom | Likely cause |
|---|---|
| `docker` errors with "cannot connect" or "pipe" | Docker Desktop is not running (step 1). |
| `port is already allocated` on 3000 | The project's old Langfuse was started (`make up`). Run `docker compose -f infra/docker-compose.yml stop langfuse langfuse-db`. |
| `port is already allocated` on 5432 | Another Postgres is running on the PC. |
| `connection refused` to port 5432 from Python | The project database is not running (step 3). |
| `ModuleNotFoundError` | The venv is not active in this window (step 4). |
| `/ask` returns 502 | The Claude call failed: see the API window (missing or expired `ANTHROPIC_API_KEY` in `.env`, or no credit). |
| No trace in Langfuse | Langfuse is down or its keys in `.env` are missing; answers still work. |
| UI shows a connection error | The API is not running (step 5), or `API_URL` points elsewhere. |
