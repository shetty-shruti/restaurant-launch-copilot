"""The answer page's controls, run headless with Streamlit's AppTest (no API, no browser)."""

from pathlib import Path

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

PAGE = str(Path(__file__).resolve().parents[1] / "ui" / "streamlit_app.py")


@pytest.fixture
def page():
    at = AppTest.from_file(PAGE, default_timeout=30)
    at.run()
    assert not at.exception
    return at


def test_city_picker_is_on_the_page(page):
    cities = [s for s in page.selectbox if s.label == "City"]
    assert cities, "the city picker is missing from the page"
    assert "New York City" in cities[0].options


def test_answer_with_switch_and_question_box_are_on_the_page(page):
    assert [r for r in page.sidebar.radio if r.label == "Answer with"]
    assert [c for c in page.sidebar.checkbox if c.label == "Show retrieved chunks"]
    assert len(page.text_area) == 1


@pytest.mark.parametrize("mode", ["agent", "rag"])
def test_picked_city_reaches_the_api_in_both_modes(page, mode, monkeypatch):
    import httpx

    sent = {}

    def fake_post(url, json, timeout):
        sent.update(json)
        raise httpx.ConnectError("no API in tests")

    monkeypatch.setattr(httpx, "post", fake_post)
    page.sidebar.radio[0].set_value(mode).run()
    page.text_area[0].input("At what temperature must cold food be held?")
    page.button[0].click().run()
    assert sent.get("jurisdiction") == "us-ny-nyc" and sent.get("mode") == mode
