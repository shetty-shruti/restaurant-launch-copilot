"""Checks the inspection templates against direct queries written a different way.

The direct queries dedupe with GROUP BY instead of DISTINCT ON, so a mistake in one style
doesn't hide in the other. Needs the local Postgres with the inspections loaded; skipped
otherwise. The validation tests at the bottom need no database.
"""

import pytest

from agent.inspections import get_inspection_stats


def _db():
    try:
        from app.db import connect

        conn = connect()
        conn.execute("SELECT 1 FROM inspections LIMIT 1")
        return conn
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"no inspections database: {exc}")


@pytest.fixture(scope="module")
def db():
    conn = _db()
    yield conn
    conn.close()


# One row per (inspection, violation code): the same rule as CURRENT_ROWS, written with GROUP BY.
DEDUPED = """
SELECT restaurant_id, inspection_date, inspection_type, violation_code, borough,
       BOOL_OR(critical) AS critical
FROM inspections
WHERE jurisdiction = 'us-ny-nyc' AND inspection_date IS NOT NULL
GROUP BY restaurant_id, inspection_date, inspection_type, violation_code, borough
"""


def test_top_violations_queens_matches_direct_query(db):
    direct = db.execute(
        f"""SELECT violation_code, COUNT(*) FROM ({DEDUPED}) d
            WHERE borough = 'Queens' AND violation_code IS NOT NULL
            GROUP BY 1 ORDER BY 2 DESC, 1 LIMIT 5"""
    ).fetchall()
    tool = get_inspection_stats("top_violations", borough="Queens", limit=5)
    assert [(r["violation_code"], r["inspections_citing"]) for r in tool.as_dicts()] == direct


def test_raw_row_count_overcounts(db):
    """COUNT(*) on raw rows counts edited violations twice; the tool must not."""
    raw = db.execute(
        "SELECT COUNT(*) FROM inspections WHERE borough = 'Queens' AND violation_code = '10F'"
    ).fetchone()[0]
    tool = get_inspection_stats("top_violations", borough="Queens", limit=1).as_dicts()[0]
    assert tool["violation_code"] == "10F"
    assert tool["inspections_citing"] < raw


def test_critical_only(db):
    direct = db.execute(
        f"""SELECT violation_code, COUNT(*) FROM ({DEDUPED}) d
            WHERE violation_code IS NOT NULL AND critical
            GROUP BY 1 ORDER BY 2 DESC, 1 LIMIT 3"""
    ).fetchall()
    tool = get_inspection_stats("top_violations", critical_only=True, limit=3)
    assert [(r["violation_code"], r["inspections_citing"]) for r in tool.as_dicts()] == direct
    assert all(r["critical"] for r in tool.as_dicts())


def test_violation_by_borough_matches_direct_query(db):
    direct = dict(
        db.execute(
            f"""SELECT borough, COUNT(*) FROM ({DEDUPED}) d
                WHERE violation_code = '04L' GROUP BY 1"""
        ).fetchall()
    )
    totals = dict(
        db.execute(
            """SELECT borough, COUNT(*) FROM (
                 SELECT DISTINCT restaurant_id, inspection_date, inspection_type, borough
                 FROM inspections WHERE inspection_date IS NOT NULL) i GROUP BY 1"""
        ).fetchall()
    )
    for r in get_inspection_stats("violation_by_borough", violation_code="04l").as_dicts():
        assert r["inspections_citing"] == direct[r["borough"]]
        assert r["inspections_total"] == totals[r["borough"]]


def test_closures_matches_direct_query(db):
    direct = db.execute(
        """SELECT COUNT(DISTINCT (restaurant_id, inspection_date, inspection_type))
           FROM inspections
           WHERE borough = 'Queens' AND inspection_date >= '2025-01-01'
             AND action LIKE 'Establishment Closed by DOHMH%'"""
    ).fetchone()[0]
    tool = get_inspection_stats("closures", borough="queens", since="2025-01-01").as_dicts()[0]
    assert tool["closing_inspections"] == direct


def test_current_grades_add_up(db):
    rows = get_inspection_stats("current_grades", borough="Queens").as_dicts()
    assert {r["grade"] for r in rows} <= {"A", "B", "C"}
    assert abs(sum(float(r["pct_of_graded_restaurants"]) for r in rows) - 100) < 0.5
    graded = db.execute(
        """SELECT COUNT(DISTINCT restaurant_id) FROM inspections
           WHERE borough = 'Queens' AND grade IN ('A','B','C') AND grade_date IS NOT NULL
             AND inspection_date IS NOT NULL"""
    ).fetchone()[0]
    assert sum(r["restaurants"] for r in rows) == graded


# ------------------------------------------------------------- validation, no database needed


@pytest.mark.parametrize(
    "kwargs",
    [
        {"template": "drop_table"},
        {"template": "top_violations", "borough": "Queens'; DROP TABLE inspections; --"},
        {"template": "top_violations", "limit": 500},
        {"template": "violation_by_borough"},
        {"template": "violation_by_borough", "violation_code": "04L OR 1=1"},
        {"template": "closures", "since": "last year"},
    ],
)
def test_bad_params_rejected_before_sql(kwargs):
    with pytest.raises(ValueError):
        get_inspection_stats(**kwargs)
