from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health() -> None:
    assert client.get("/health").json() == {"status": "ok"}


def test_ask_validates_input() -> None:
    assert client.post("/ask", json={"question": ""}).status_code == 422


def test_jurisdiction_layers() -> None:
    from rag.retrieval import jurisdictions_for

    assert jurisdictions_for("us-ny-nyc") == ["us-ny-nyc", "us-ny", "federal"]
    assert jurisdictions_for("us-ny") == ["us-ny", "federal"]
    assert jurisdictions_for("federal") == ["federal"]
    assert jurisdictions_for(None) is None


def test_prompt_numbers_sources() -> None:
    from rag.chain import build_prompt
    from rag.retrieval import SearchHit

    hit = SearchHit(
        1,
        0.2,
        "us-ny-nyc",
        "NYC Health Code Article 81",
        "81.09",
        "Foods.",
        12,
        13,
        "https://example/a81.pdf#page=12",
        "header\nCold food at 41 F.",
    )
    prompt = build_prompt("cold food?", [hit])
    assert "[1] NYC Health Code Article 81 81.09 (us-ny-nyc, page 12-13)" in prompt
    assert prompt.index("<sources>") < prompt.index("Cold food") < prompt.index("</sources>")


def test_search_text_adds_the_city() -> None:
    from rag.retrieval import search_text

    q = "How long must I keep payroll records?"
    assert search_text(q, "us-ny-nyc") == "How long must I keep payroll records in New York City?"
    assert search_text("Tip rules in NYC?", "us-ny-nyc") == "Tip rules in NYC?"  # already named
    assert search_text(q, "federal") == q  # not a city
    assert search_text(q, None) == q
