"""Inspection data tool: exact numbers from the `inspections` table through fixed SQL templates.

Why templates and not SQL written by the model: the model only picks a template name and
fills in a few checked parameters (borough, date, code). The SQL itself never changes, runs
read-only with a timeout, and every parameter is sent as a bound value, so the model cannot
write a wrong join, forget the duplicate rule below, or touch anything it shouldn't.

Two facts about the table that every count has to respect:

1. One row = one violation, not one inspection. An inspection that cited 5 violations is 5
   rows (and an inspection with no violations is 1 row with violation_code NULL). So
   "inspections" below always means distinct (restaurant_id, inspection_date,
   inspection_type), never COUNT(*) of raw rows.
2. The city sometimes edits a row (for example, a grade goes from Z "pending" to B). The
   loader keeps both versions (about 1,450 rows from the 2026-11-20 load are edits of
   2026-11-19 rows). CURRENT_ROWS keeps only the newest version of each violation, by
   record_date, so an edited violation is never counted twice.

Inspections with no date (NYC's 1900-01-01 "not inspected yet", stored as NULL) are left out.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from typing import Any

from app.db import connect

BOROUGHS = ("Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island")
# NYC codes are a number and a letter ('04L', Health Code Article 81) or two numbers
# ('20-06', other parts of the Health Code and city laws).
CODE_FORMAT = re.compile(r"\d{2}[A-Z]|\d{2}-\d{2}")

# Every template starts from this CTE: newest version of each violation row, one city.
CURRENT_ROWS = """
WITH cur AS (
    SELECT DISTINCT ON (restaurant_id, inspection_date, inspection_type,
                        COALESCE(violation_code, ''))
           *
    FROM inspections
    WHERE jurisdiction = %(jurisdiction)s
      AND inspection_date IS NOT NULL
    ORDER BY restaurant_id, inspection_date, inspection_type,
             COALESCE(violation_code, ''), record_date DESC, id DESC
),
scope AS (   -- the user's filters: borough and start date (NULL = no filter)
    SELECT * FROM cur
    WHERE (%(borough)s::text IS NULL OR borough = %(borough)s::text)
      AND (%(since)s::date IS NULL OR inspection_date >= %(since)s::date)
)
"""

SQL = {
    # Most cited violations. After CURRENT_ROWS each (inspection, code) is one row, so
    # COUNT(*) per code = number of inspections that cited it.
    "top_violations": CURRENT_ROWS
    + """
SELECT violation_code,
       (ARRAY_AGG(violation_description ORDER BY inspection_date DESC))[1] AS description,
       BOOL_OR(critical)                                AS critical,
       COUNT(*)                                         AS inspections_citing,
       COUNT(DISTINCT restaurant_id)                    AS restaurants_citing,
       ROUND(100.0 * COUNT(*) / (SELECT COUNT(DISTINCT (restaurant_id, inspection_date,
                                                   inspection_type)) FROM scope), 1)
                                                        AS pct_of_inspections
FROM scope
WHERE violation_code IS NOT NULL
  AND (NOT %(critical_only)s OR critical)
GROUP BY violation_code
ORDER BY inspections_citing DESC, violation_code
LIMIT %(limit)s
""",
    # One violation code, broken down by borough, as a rate so big boroughs don't win by size.
    "violation_by_borough": CURRENT_ROWS
    + """
SELECT borough,
       COUNT(DISTINCT (restaurant_id, inspection_date, inspection_type))
           FILTER (WHERE violation_code = %(violation_code)s)          AS inspections_citing,
       COUNT(DISTINCT (restaurant_id, inspection_date, inspection_type)) AS inspections_total,
       ROUND(100.0 * COUNT(DISTINCT (restaurant_id, inspection_date, inspection_type))
                     FILTER (WHERE violation_code = %(violation_code)s)
             / COUNT(DISTINCT (restaurant_id, inspection_date, inspection_type)), 1)
                                                                       AS pct_of_inspections
FROM scope
WHERE borough IN ('Manhattan', 'Brooklyn', 'Queens', 'Bronx', 'Staten Island')
GROUP BY borough
ORDER BY pct_of_inspections DESC
""",
    # Each restaurant's latest letter grade (A/B/C only: N, Z and P mean not graded yet).
    "current_grades": CURRENT_ROWS
    + """
, latest AS (
    SELECT DISTINCT ON (restaurant_id) restaurant_id, grade
    FROM scope
    WHERE grade IN ('A', 'B', 'C') AND grade_date IS NOT NULL
    ORDER BY restaurant_id, grade_date DESC, inspection_date DESC
)
SELECT grade,
       COUNT(*)                                          AS restaurants,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS pct_of_graded_restaurants
FROM latest
GROUP BY grade
ORDER BY grade
""",
    # Inspections where DOHMH closed the restaurant on the spot.
    "closures": CURRENT_ROWS
    + """
SELECT COUNT(DISTINCT (restaurant_id, inspection_date, inspection_type))
           FILTER (WHERE action LIKE 'Establishment Closed by DOHMH%%')    AS closing_inspections,
       COUNT(DISTINCT restaurant_id)
           FILTER (WHERE action LIKE 'Establishment Closed by DOHMH%%')    AS restaurants_closed,
       COUNT(DISTINCT (restaurant_id, inspection_date, inspection_type))  AS inspections_total,
       MIN(inspection_date) AS first_inspection, MAX(inspection_date) AS last_inspection
FROM scope
""",
}

# The period the numbers cover, with the same borough and start-date filters. The city's
# file keeps each restaurant's recent inspections, so a few rows go back to 2007 while 99%
# are from 2023 on: the 1st percentile date says where the bulk of the data starts.
DATE_RANGE = """
SELECT MIN(inspection_date), PERCENTILE_DISC(0.01) WITHIN GROUP (ORDER BY inspection_date),
       MAX(inspection_date)
FROM inspections
WHERE jurisdiction = %(jurisdiction)s AND inspection_date IS NOT NULL
  AND (%(borough)s::text IS NULL OR borough = %(borough)s::text)
  AND (%(since)s::date IS NULL OR inspection_date >= %(since)s::date)
"""

DESCRIPTIONS = {
    "top_violations": "Most cited violation codes, counted per inspection. "
    "Params: borough, since, critical_only, limit.",
    "violation_by_borough": "How often one violation code is cited in each borough, as a "
    "share of inspections. Params: violation_code (required), since.",
    "current_grades": "Restaurants by their latest A/B/C grade. Params: borough, since.",
    "closures": "How many inspections ended with DOHMH closing the restaurant. "
    "Params: borough, since.",
}


@dataclass
class StatsResult:
    template: str
    params: dict[str, Any]
    columns: list[str]
    rows: list[tuple]
    first_date: date | None = None  # earliest and latest inspection the filters cover
    bulk_from: date | None = None  # 99% of those inspections are on or after this date
    last_date: date | None = None

    def as_dicts(self) -> list[dict[str, Any]]:
        return [dict(zip(self.columns, r, strict=True)) for r in self.rows]


def _check_params(
    template: str,
    borough: str | None,
    since: date | str | None,
    violation_code: str | None,
    critical_only: bool,
    limit: int,
) -> dict[str, Any]:
    """Validate everything the model can set. Bad input raises ValueError before any SQL."""
    if template not in SQL:
        raise ValueError(f"unknown template {template!r}; choose from {sorted(SQL)}")
    if borough is not None:
        match = [b for b in BOROUGHS if b.lower() == borough.strip().lower()]
        if not match:
            raise ValueError(f"unknown borough {borough!r}; choose from {BOROUGHS}")
        borough = match[0]
    if isinstance(since, str):
        since = date.fromisoformat(since)
    if template == "violation_by_borough":
        if not violation_code:
            raise ValueError("violation_by_borough needs violation_code, e.g. '04L'")
        violation_code = violation_code.strip().upper()
        if not CODE_FORMAT.fullmatch(violation_code):
            raise ValueError(
                f"violation_code {violation_code!r} doesn't look like '04L' or '20-06'"
            )
    if not 1 <= limit <= 50:
        raise ValueError("limit must be between 1 and 50")
    return {
        "borough": borough,
        "since": since,
        "violation_code": violation_code,
        "critical_only": bool(critical_only),
        "limit": limit,
    }


def get_inspection_stats(
    template: str,
    borough: str | None = None,
    since: date | str | None = None,
    violation_code: str | None = None,
    critical_only: bool = False,
    limit: int = 10,
    jurisdiction: str = "us-ny-nyc",
) -> StatsResult:
    """Run one fixed template, read-only, with a 15 second timeout."""
    params = _check_params(template, borough, since, violation_code, critical_only, limit)
    params["jurisdiction"] = jurisdiction
    with connect() as conn:
        conn.read_only = True  # Postgres itself refuses any write in this transaction
        with conn.cursor() as cur:
            cur.execute("SET LOCAL statement_timeout = '15s'")
            cur.execute(SQL[template], params)
            columns = [d.name for d in cur.description]
            rows = cur.fetchall()
            cur.execute(DATE_RANGE, params)  # so an answer can say which period it covers
            first_date, bulk_from, last_date = cur.fetchone()
    return StatsResult(template, params, columns, rows, first_date, bulk_from, last_date)


@lru_cache
def violation_codes(jurisdiction: str = "us-ny-nyc", min_rows: int = 50) -> dict[str, str]:
    """Code -> latest description, for codes cited at least `min_rows` times since 2024.

    The planner gets this list so it can turn "cold food" into '02G'; the graph also uses it
    to reject a code the model made up.
    """
    with connect() as conn:
        conn.read_only = True
        rows = conn.execute(
            """SELECT violation_code,
                      (ARRAY_AGG(violation_description ORDER BY inspection_date DESC))[1]
               FROM inspections
               WHERE jurisdiction = %s AND violation_code IS NOT NULL
                 AND inspection_date >= '2024-01-01'
               GROUP BY violation_code HAVING COUNT(*) >= %s
               ORDER BY violation_code""",
            (jurisdiction, min_rows),
        ).fetchall()
    # The city's file has some mis-encoded characters (degree signs, quotes): drop them.
    return {code: (desc or "").encode("ascii", "ignore").decode() for code, desc in rows}


if __name__ == "__main__":  # python -m agent.inspections
    for name in SQL:
        args: dict[str, Any] = {"violation_code": "04L"} if name == "violation_by_borough" else {}
        if name in ("top_violations", "current_grades", "closures"):
            args["borough"] = "Queens"
        res = get_inspection_stats(name, limit=5, **args)
        print(f"\n== {name} {args}")
        for row in res.as_dicts():
            print(row)
