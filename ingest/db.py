"""Postgres connection for the ingest scripts (the shared helper lives in app/db.py)."""

from app.db import connect

__all__ = ["connect"]
