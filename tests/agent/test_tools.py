"""The rules search's trim: long FDA annex commentary goes, nothing else does."""

from agent import tools


def hit(source, section, jurisdiction, chars):
    return {"source": source, "section": section, "jurisdiction": jurisdiction,
            "content": "x" * chars}  # fmt: skip


def test_drops_only_long_fda_annexes():
    assert tools.is_long_commentary(hit("FDA Food Code", "Annex 5", "federal", 13000))
    assert not tools.is_long_commentary(hit("FDA Food Code", "Annex 7 Chart 4-B", "federal", 1300))
    assert not tools.is_long_commentary(hit("FDA Food Code", "3-501.16", "federal", 13000))
    assert not tools.is_long_commentary(
        hit("NYC Health Code Article 81", "81.09", "us-ny-nyc", 13000)
    )


def test_search_rules_keeps_city_and_state(monkeypatch):
    from types import SimpleNamespace

    raw = [
        hit("NYC Health Code Article 81", "81.09", "us-ny-nyc", 10000),
        hit("12 NYCRR", "146-2.1", "us-ny", 9000),
        hit("FDA Food Code", "Annex 5", "federal", 13000),
        hit("FDA Food Code", "3-501.16", "federal", 1200),
    ]
    monkeypatch.setattr(tools, "asdict", lambda h: h.__dict__)
    monkeypatch.setattr(tools, "answer_search", lambda *a, **k: [SimpleNamespace(**h) for h in raw])
    got = [h["section"] for h in tools.search_rules("q")]
    assert got == ["81.09", "146-2.1", "3-501.16"]
    assert len(tools.search_rules("q", drop_long_commentary=False)) == 4
