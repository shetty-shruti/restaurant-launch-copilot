"""Application settings, loaded from environment variables and .env."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: str = "azure_openai"
    llm_model_large: str = ""
    llm_model_small: str = ""
    anthropic_api_key: str = ""

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    # Which search /ask uses. Default since 2026-12-30: "several-section" (the small model
    # writes 3-4 searches, rag/retrieval.py several_search; falls back to "vector-section"
    # if that call fails). "vector-section" (one vector search, then whole sections) was the
    # default from 2026-12-29; any name in rag/retrieval.py RETRIEVERS also works.
    retriever: str = "several-section"
    # Answer prompt version: "v2" (default since 2026-12-29, adds a focus rule) or "v1".
    answer_prompt: str = "v2"

    database_url: str = "postgresql+psycopg://copilot:copilot@localhost:5432/copilot"

    langfuse_host: str = "http://localhost:3000"
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""

    # Cities to load, as jurisdiction ids. Federal rules are always loaded.
    cities: str = "us-ny-nyc"
    # Optional NYC Open Data (Socrata) app token: raises the anonymous rate limit.
    socrata_app_token: str = ""

    kafka_bootstrap_servers: str = "localhost:9092"
    kafka_topic_new: str = "inspections.new"
    kafka_topic_indexed: str = "inspections.indexed"
    kafka_topic_dlq: str = "inspections.dlq"

    # What /ask answers with: "agent" (the LangGraph agent in agent/: plans, uses the rules
    # search and the NYC inspection data, checks its answer) or "rag" (the plain
    # retrieve-then-answer chain in rag/chain.py, which the eval scores describe).
    # A request can pick one itself (AskRequest.mode).
    answer_mode: str = "agent"
    # Model calls: seconds per attempt, and retries (agent/limits.py sets its own per call).
    llm_timeout_s: float = 120.0
    llm_max_retries: int = 2

    agent_max_steps: int = 8
    # Tokens (in and out, every call) one agent question may use. A full run with a rewrite
    # is about 86,000: one rules answer alone reads about 20,000 (agent/limits.py).
    agent_token_budget: int = 90000

    @property
    def city_list(self) -> list[str]:
        return [c.strip() for c in self.cities.split(",") if c.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
