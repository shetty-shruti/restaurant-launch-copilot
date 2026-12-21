"""Load city restaurant inspection results into the `inspections` table.
The NYC Health Department (DOHMH) inspectors record these results when they visit actual
restaurants,and the city publishes them daily. Each row is one violation from a real
inspection, with the restaurant's name, address, grade

    python -m ingest.inspections                 # every city in CITIES (.env)
    python -m ingest.inspections --limit 1000    # quick test with the first 1,000 rows

This is the "exact numbers" side of the app, not RAG: the agent will answer questions
like "most common critical violations in Queens" with SQL over this table (week 4), and
use the rule documents to explain what each violation means.

Each city has an adapter that knows its open data API and how to map its columns to our
common ones. NYC is the only one so far. Adding a city = one new adapter in ADAPTERS.

How the NYC load works:

1. Page through the Socrata API (NYC Open Data runs on Socrata) 50,000 rows at a time,
   ordered by the internal row id (:id) so pages never overlap or skip rows.
2. Map each row to our columns, keep the original row untouched in `raw` (JSONB), and
   compute row_hash. Rows have no id of their own, so the hash of the row's content is
   what lets a reload skip rows we already have.
3. COPY each page into a temporary staging table (COPY is Postgres's bulk loader, much
   faster than one INSERT per row), then INSERT ... ON CONFLICT DO NOTHING into
   `inspections`. Reloading is therefore safe: existing rows are skipped.

Fetch: it calls the NYC Open Data (Socrata) API one page at a time, using your app token,
until there are no rows left. Hash: it computes a row_hash from the contents of each row.
It maps the common fields into normal columns and keeps the full original record in raw (JSONB).
Load: it bulk-loads the rows with Postgres COPY, which is much faster than inserting rows one by one
Dedupe: the table has a unique key on (jurisdiction, row_hash). A row whose hash is already in the
table is skipped, and a row with a new hash gets added.

One catch: if the city edits an existing record (for example, updates a grade), that row's hash
changes, so it comes in as a new row and the old version stays. Nothing is ever updated or deleted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Callable, Iterator
from datetime import date
from typing import Any

import httpx
from psycopg.types.json import Jsonb

from app.config import get_settings
from ingest.db import connect

COLUMNS = [
    "jurisdiction", "restaurant_id", "restaurant_name", "borough", "address", "zipcode",
    "cuisine", "latitude", "longitude", "inspection_date", "inspection_type", "action",
    "violation_code", "violation_description", "critical", "score", "grade", "grade_date",
    "record_date", "raw", "row_hash",
]  # fmt: skip


# --------------------------------------------------------------------------- helpers


def to_date(value: str | None) -> date | None:
    """'2024-04-22T00:00:00.000' -> date(2024, 4, 22). NYC uses 1900-01-01 for 'none yet'."""
    if not value:
        return None
    d = date.fromisoformat(value[:10])
    return None if d.year == 1900 else d


def to_int(value: str | None) -> int | None:
    return int(value) if value else None


def to_coord(value: str | None) -> float | None:
    """Some rows have 0 for unknown coordinates; store NULL instead."""
    return float(value) if value else None


def row_hash(row: dict[str, Any], ignore: set[str]) -> str:
    """SHA-256 of the row's content, minus fields that change without the facts changing."""
    stable = {k: v for k, v in row.items() if k not in ignore and not k.startswith(":")}
    return hashlib.sha256(json.dumps(stable, sort_keys=True).encode()).hexdigest()


# --------------------------------------------------------------------------- NYC adapter


class NycInspections:
    """NYC DOHMH Restaurant Inspection Results, NYC Open Data dataset 43nn-pn8j.

    Grain: one row per violation per inspection. An inspection with no violations is
    one row with violation_code empty.
    """

    jurisdiction = "us-ny-nyc"
    url = "https://data.cityofnewyork.us/resource/43nn-pn8j.json"
    page_size = 50_000  # the most Socrata returns in one request
    # record_date is the date of the city's daily extract: it changes on every row every
    # day, so it must not be part of the dedupe hash.
    hash_ignore = {"record_date"}

    def __init__(self, client: httpx.Client, app_token: str) -> None:
        self.client = client
        # The app token raises Socrata's rate limit; requests work without it, just slower.
        self.headers = {"X-App-Token": app_token} if app_token else {}

    def _get(self, params: dict[str, Any]) -> Any:
        for attempt in range(5):
            response = self.client.get(self.url, params=params, headers=self.headers)
            if response.status_code == 429 or response.status_code >= 500:
                time.sleep(2**attempt)
                continue
            response.raise_for_status()
            return response.json()
        response.raise_for_status()

    def count(self) -> int:
        return int(self._get({"$select": "count(*)"})[0]["count"])

    def fetch(self, limit: int | None = None) -> Iterator[list[dict[str, Any]]]:
        """Yield pages of raw rows, oldest Socrata row id first."""
        offset = 0
        while limit is None or offset < limit:
            size = self.page_size if limit is None else min(self.page_size, limit - offset)
            page = self._get({"$limit": size, "$offset": offset, "$order": ":id"})
            if not page:
                return
            yield page
            offset += len(page)

    def to_row(self, r: dict[str, Any]) -> tuple[Any, ...]:
        """Map one Socrata row to the columns in COLUMNS (same order)."""
        address = " ".join(p for p in (r.get("building"), r.get("street")) if p) or None
        flag = r.get("critical_flag")  # 'Critical', 'Not Critical' or 'Not Applicable'
        critical = {"Critical": True, "Not Critical": False}.get(flag) if flag else None
        return (
            self.jurisdiction,
            r["camis"],
            r.get("dba"),
            r.get("boro"),
            address,
            r.get("zipcode"),
            r.get("cuisine_description"),
            to_coord(r.get("latitude")),
            to_coord(r.get("longitude")),
            to_date(r.get("inspection_date")),
            r.get("inspection_type"),
            r.get("action"),
            r.get("violation_code"),
            r.get("violation_description"),
            critical,
            to_int(r.get("score")),
            r.get("grade"),
            to_date(r.get("grade_date")),
            to_date(r.get("record_date")),
            Jsonb(r),
            row_hash(r, self.hash_ignore),
        )


ADAPTERS: dict[str, Callable[[httpx.Client, str], NycInspections]] = {
    "us-ny-nyc": NycInspections,
}


# --------------------------------------------------------------------------- loading


def load_city(jurisdiction: str, limit: int | None = None) -> None:
    settings = get_settings()
    cols = ", ".join(COLUMNS)
    with httpx.Client(timeout=300.0) as client, connect() as conn:
        adapter = ADAPTERS[jurisdiction](client, settings.socrata_app_token)
        total = adapter.count()
        print(f"{jurisdiction}: {total:,} rows in the source dataset")

        # Staging table with the same column types as inspections, dropped on commit.
        conn.execute(
            f"CREATE TEMP TABLE stage ON COMMIT DROP AS SELECT {cols} FROM inspections WITH NO DATA"
        )
        fetched = inserted = 0
        t0 = time.perf_counter()
        for page in adapter.fetch(limit):
            with conn.cursor() as cur:
                with cur.copy(f"COPY stage ({cols}) FROM STDIN") as copy:
                    for r in page:
                        copy.write_row(adapter.to_row(r))
                cur.execute(
                    f"INSERT INTO inspections ({cols}) SELECT {cols} FROM stage "
                    "ON CONFLICT (jurisdiction, row_hash) DO NOTHING"
                )
                inserted += cur.rowcount
                cur.execute("TRUNCATE stage")
            fetched += len(page)
            print(f"  {fetched:>9,} fetched, {inserted:>9,} new  ({time.perf_counter() - t0:.0f}s)")
        conn.commit()

        (stored,) = conn.execute(
            "SELECT count(*) FROM inspections WHERE jurisdiction = %s", (jurisdiction,)
        ).fetchone() or (0,)
    skipped = fetched - inserted
    print(
        f"done: {inserted:,} new rows, {skipped:,} already stored or exact duplicates; "
        f"{stored:,} rows for {jurisdiction} in the table"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Load city inspection results into Postgres")
    parser.add_argument("cities", nargs="*", help="jurisdiction ids; defaults to CITIES in .env")
    parser.add_argument("--limit", type=int, help="stop after this many rows (for testing)")
    args = parser.parse_args()
    for city in args.cities or get_settings().city_list:
        load_city(city, args.limit)


if __name__ == "__main__":
    main()
