"""The verifier's free number check, and how the claim check's reply becomes a verdict."""

from types import SimpleNamespace

from agent import verifier
from agent.verifier import ClaimCheck, ModelVerifier, NumberVerifier, numbers, unsourced_numbers

SOURCES = [
    {"label": "NYC inspection data: violation_by_borough, code 02G, all boroughs, "
     "inspections from 2022-07-19 to 2026-11-19",
     "content": "Queens | 4561 | 22104 | 20.6"},
    {"label": "NYC Health Code Article 81 81.09 (us-ny-nyc)",
     "content": "at or below 41 degrees Fahrenheit (5 degrees Celsius)"},
]  # fmt: skip


def test_numbers_ignore_citations_and_codes():
    text = "Code 02G [2] was cited in 4,561 inspections (20.6%) above 45F."
    assert numbers(text, {"02G"}) == {"4561", "20.6", "45"}


def test_numbers_that_match_pass():
    answer = "In Queens 4,561 of 22,104 inspections (20.6%) cited 02G [1]; hold at 41°F (5°C) [2]."
    assert NumberVerifier().check("q", answer, "high", SOURCES).passed


def test_a_changed_number_fails_with_feedback():
    v = NumberVerifier().check("q", "4,651 inspections [1]", "high", SOURCES)
    assert not v.passed and v.unsourced_numbers == ["4651"]
    assert "4651" in v.feedback


def fake_haiku(monkeypatch, check: ClaimCheck, seen: list):
    def complete_json(system, user, schema, model=None, effort=None):
        seen.append(user)
        return SimpleNamespace(parsed=check, input_tokens=100, output_tokens=20)

    import rag.llm

    monkeypatch.setattr(
        rag.llm, "get_llm_client", lambda: SimpleNamespace(complete_json=complete_json)
    )
    monkeypatch.setattr(
        verifier.ModelVerifier, "__init__", lambda self: setattr(self, "model", "m")
    )


def claim(verdict, problem=""):
    return {"claim": "c", "cited": [2], "verdict": verdict, "problem": problem}


def test_claim_check_reads_only_cited_sources(monkeypatch):
    seen = []
    fake_haiku(monkeypatch, ClaimCheck(claims=[claim("supported")], missed="ignored"), seen)
    v = ModelVerifier().check("q", "Hold at 41°F [2].", "high", SOURCES)
    assert v.passed and v.missed == ""  # missed only counts when the answer gave up
    assert "81.09" in seen[0] and "Queens | 4561" not in seen[0]


def test_unsupported_claim_fails(monkeypatch):
    fake_haiku(monkeypatch, ClaimCheck(claims=[claim("not_supported", "says 45")], missed=""), [])
    v = ModelVerifier().check("q", "Hold at 41°F [2].", "high", SOURCES)
    assert not v.passed and "says 45" in v.feedback


def test_answer_that_gave_up_reads_everything_and_fails_on_missed(monkeypatch):
    seen = []
    fake_haiku(monkeypatch, ClaimCheck(claims=[], missed="81.09 sets 41F [2]"), seen)
    v = ModelVerifier().check("q", "Not covered by these documents.", "not_found", SOURCES)
    assert "Queens | 4561" in seen[0] and "81.09" in seen[0]
    assert not v.passed and "81.09 sets 41F" in v.feedback


def test_model_failure_keeps_the_free_check(monkeypatch):
    import rag.llm

    def boom(*a, **k):
        raise RuntimeError("overloaded")

    monkeypatch.setattr(rag.llm, "get_llm_client", lambda: SimpleNamespace(complete_json=boom))
    monkeypatch.setattr(
        verifier.ModelVerifier, "__init__", lambda self: setattr(self, "model", "m")
    )
    v = ModelVerifier().check("q", "Hold at 41°F [2].", "high", SOURCES)
    assert v.passed and "overloaded" in v.error


TOP10 = {
    "label": "NYC inspection data: top_violations, Bronx, "
    "inspections from 2022-08-24 to 2026-11-18",
    "content": "violation_code | description | critical | inspections_citing | pct_of_inspections\n"
    + "\n".join(f"{c} | official wording {c} | True | {n} | {p}" for c, n, p in [
        ("10F", 4319, 50.3), ("08A", 2584, 30.1), ("10B", 2081, 24.2), ("02B", 1776, 20.7),
        ("02G", 1760, 20.5), ("04L", 1441, 16.8), ("06D", 1364, 15.9), ("06C", 1313, 15.3),
        ("04N", 1021, 11.9), ("04A", 873, 10.2)]),
}  # fmt: skip


def test_listing_5_of_10_rows_with_short_names_passes_the_number_check():
    answer = (
        "The most cited violation in the Bronx is **10F, dirty or unsuitable non-food "
        "surfaces**: 4,319 inspections (50.3%) [1]. The next four (10 codes in the table):\n"
        "- 08A, conditions that attract pests: 2,584 (30.1%)\n"
        "- 10B, plumbing and drainage problems: 2,081 (24.2%)\n"
        "- 02B, hot food not kept hot enough (critical): 1,776 (20.7%)\n"
        "- 02G, cold food not kept cold enough (critical): 1,760 (20.5%)"
    )
    assert NumberVerifier().check("q", answer, "high", [TOP10]).passed


def test_claim_check_accepts_short_names_and_partial_lists():
    assert "short" in verifier.SYSTEM and "only some of a table's rows" in verifier.SYSTEM


def test_list_counts_are_not_facts_to_check():
    # The Bronx run of 2026-12-31: "The top 5 by inspections..." failed on "5" and was rewritten.
    answer = (
        "The top 5 by inspections citing the code (10 codes in the table) [1]:\n"
        "- 10F, dirty or unsuitable non-food surfaces: 4,319 inspections (50.3%)\n"
        "The next 4 most cited follow."
    )
    assert unsourced_numbers(answer, [TOP10]) == []


def test_counts_with_or_without_thousands_commas_both_pass():
    assert unsourced_numbers("4,319 inspections (50.3%) [1]", [TOP10]) == []
    assert unsourced_numbers("4319 inspections (50.3%) [1]", [TOP10]) == []


def test_a_made_up_number_still_fails():
    assert unsourced_numbers("the top 5: 10F in 4,320 inspections [1]", [TOP10]) == ["4320"]
