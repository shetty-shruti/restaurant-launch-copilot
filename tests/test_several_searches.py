"""Several searches (rag.retrieval, RETRIEVER=several-section): no database or API needed."""

import rag.retrieval as r


def test_section_numbers_are_removed_from_searches():
    assert (
        r.clean_search("tip credit 12 NYCRR Part 146 rules") == "tip credit 12 NYCRR Part 146 rules"
    )
    assert r.clean_search("cooling under 21 CFR 101.11  limits") == "cooling under limits"
    assert r.clean_search("hold food per §81.09 cold") == "hold food per cold"


def test_falls_back_to_one_search_when_writing_searches_fails(monkeypatch):
    def broken(question):
        raise RuntimeError("provider down")

    calls = []

    def one_search(query, k=5, jurisdiction=None, retriever=None):
        calls.append(retriever)
        return ["hit"]

    monkeypatch.setattr(r, "write_searches", broken)
    monkeypatch.setattr(r, "search", one_search)
    monkeypatch.setattr(r, "with_references", lambda sources: sources)
    sources = r.answer_search("Can I fry with lard?", retriever=r.SEVERAL, city=False)
    assert sources == ["hit"]
    assert calls == [r.SEVERAL_FALLBACK]


def test_uses_written_searches(monkeypatch):
    seen = {}

    def several(question, searches, jurisdiction=None):
        seen["searches"] = searches
        return ["several"]

    monkeypatch.setattr(r, "write_searches", lambda q: ["search one", "search two"])
    monkeypatch.setattr(r, "several_search", several)
    assert r.answer_search("Q?", retriever=r.SEVERAL) == ["several"]
    assert seen["searches"] == ["search one", "search two"]
