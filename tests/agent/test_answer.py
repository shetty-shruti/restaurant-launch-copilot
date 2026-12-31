"""The answer step's sources and its fallback: no model call."""

from datetime import date

import pytest

from agent.answer import ModelWriter, data_content, data_label, sources_for


@pytest.fixture(autouse=True)
def fake_codes(monkeypatch):
    # No database here (CI has none): the code's meaning comes from this fake list.
    monkeypatch.setattr("agent.inspections.violation_codes", lambda: {"02G": "Cold TCS food"})


DATA = {
    "tool": "get_inspection_stats",
    "step": {"kind": "data", "template": "violation_by_borough", "violation_code": "02G",
             "since": None},
    "rows": [{"borough": "Queens", "inspections_citing": 4561, "inspections_total": 22104,
              "pct_of_inspections": 20.6}],
    "first_date": date(2007, 8, 10), "bulk_from": date(2022, 7, 19),
    "last_date": date(2026, 11, 19),
}  # fmt: skip
HIT = {"source": "NYC Health Code", "section": "81.09", "heading": "h",
       "jurisdiction": "us-ny-nyc", "content": "41F", "url": "u"}  # fmt: skip
RULES = {"tool": "search_rules", "step": {}, "query": "q", "hits": [HIT, HIT]}


def test_data_label_names_filter_and_period():
    assert data_label(DATA) == (
        "NYC inspection data: violation_by_borough, code 02G, all boroughs, "
        "inspections from 2022-07-19 to 2026-11-19"
    )


def test_sources_number_rules_and_data_together_without_duplicates():
    sources = sources_for([DATA, RULES, RULES])
    assert [s["kind"] for s in sources] == ["data", "rules"]
    assert "4561 | 22104 | 20.6" in sources[0]["content"]


def test_writer_failure_keeps_the_sources(monkeypatch):
    import rag.llm

    class Broken:
        def complete_json(self, *a, **k):
            raise RuntimeError("API down")

    monkeypatch.setattr(rag.llm, "get_llm_client", lambda: Broken())
    result = ModelWriter(model="x").write("q", [DATA, RULES])
    assert "API down" in result.error and "[1] NYC inspection data" in result.answer


def test_data_table_says_what_the_code_means():
    assert "Code 02G means: Cold TCS food" in data_content(DATA)


def test_data_table_without_a_database_still_comes(monkeypatch):
    def down():
        raise OSError("connection refused")

    monkeypatch.setattr("agent.inspections.violation_codes", down)
    content = data_content(DATA)
    assert "means" not in content and "4561 | 22104 | 20.6" in content


def test_writer_asks_for_short_lists_with_plain_names(monkeypatch):
    from types import SimpleNamespace

    from agent import limits

    seen = []

    def fake_call(kind, system, user, schema, model, effort=None):
        seen.append(system)
        parsed = SimpleNamespace(answer="a [1]", citation_ids=[1], confidence="high")
        reply = SimpleNamespace(parsed=parsed, input_tokens=5, output_tokens=1)
        return limits.Call(reply, model, backed_up=False)

    monkeypatch.setattr(limits, "call_model", fake_call)
    ModelWriter(model="m").write("Most common violations in the Bronx?", [DATA])
    assert "top 5 rows" in seen[0] and "short plain name" in seen[0]
