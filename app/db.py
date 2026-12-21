"""Postgres connection shared by the API, the RAG code and the ingest scripts."""

import psycopg
from pgvector.psycopg import register_vector

from app.config import get_settings


def connect(autocommit: bool = False, vectors: bool = False) -> psycopg.Connection:
    # DATABASE_URL is in SQLAlchemy form (postgresql+psycopg://); psycopg wants postgresql://.
    url = get_settings().database_url.replace("postgresql+psycopg://", "postgresql://")
    conn = psycopg.connect(url, connect_timeout=5, autocommit=autocommit)
    if vectors:
        register_vector(conn)  # lets psycopg send/receive numpy arrays as `vector` values
    return conn
