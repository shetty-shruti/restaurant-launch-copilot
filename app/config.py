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
    # Which search /ask uses: "vector" (meaning only) or "hybrid" (keyword + vector, RRF).
    # Set RETRIEVER=hybrid in .env to switch; see rag/retrieval.py and eval/RESULTS.md.
    retriever: str = "vector"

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

    agent_max_steps: int = 8
    agent_token_budget: int = 20000

    @property
    def city_list(self) -> list[str]:
        return [c.strip() for c in self.cities.split(",") if c.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
