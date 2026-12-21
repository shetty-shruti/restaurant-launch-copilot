COMPOSE = docker compose -f infra/docker-compose.yml

.PHONY: up down ingest download parse index check-index inspections eval test lint api ui smoke

up:      ## Start Postgres + pgvector and Langfuse
	$(COMPOSE) up -d

down:
	$(COMPOSE) down

ingest:  ## Load rule documents and inspection data (Python path)
	uv run python -m ingest.pipeline

download:     ## Download rule documents from data/sources.yaml and register them
	uv run python -m ingest.download

parse:        ## Split downloaded documents into sections (data/processed/)
	uv run python -m ingest.parse

index:        ## Chunk, embed and store parsed sections in the chunks table
	uv run python -m ingest.index

check-index:  ## Health checks and sample searches over the chunks table
	uv run python scripts/check_index.py

inspections:  ## Load city inspection results from open data
	uv run python -m ingest.inspections

eval:    ## Run the eval set and save a run under eval/runs/
	uv run python -m eval.run_eval

test:
	uv run pytest

lint:
	uv run ruff check . && uv run ruff format --check . && uv run mypy app rag agent ingest

api:
	uv run uvicorn app.main:app --reload

ui:
	uv run streamlit run ui/streamlit_app.py

smoke:   ## Week 0: embed, store, retrieve, call the LLM, check Langfuse
	uv run python scripts/smoke_test.py
