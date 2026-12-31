import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ui"))

from notes import trust_note  # noqa: E402

PASSED = {"checked": True, "passed": True, "rewrites": 0, "errors": [], "skipped": []}


def test_nothing_shown_when_all_went_well():
    assert trust_note(PASSED, "high") is None
    assert trust_note({**PASSED, "rewrites": 1}, "high") is None  # rewritten, then passed


def test_nothing_shown_for_plain_rag_or_out_of_scope():
    assert trust_note(None, "high") is None
    assert trust_note({"checked": False}, "not_found") is None


def test_failed_check_after_rewrite_is_said():
    note = trust_note({**PASSED, "passed": False, "rewrites": 1}, "high")
    assert note and "couldn't confirm" in note


def test_skipped_check_is_said():
    assert "fully check" in trust_note({**PASSED, "checked": False, "passed": None}, "high")


def test_failed_lookup_is_said():
    assert "incomplete" in trust_note({**PASSED, "errors": ["database down"]}, "partial")
