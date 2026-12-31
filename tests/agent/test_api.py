"""/ask with the agent and with plain RAG: fake answers, no model call, no database."""

from datetime import date
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from agent import api, tools
from agent.graph import build_graph
from agent.inspections import StatsResult
from agent.planner import PlanResult
from app.main import app
from app.schemas import AskRequest, AskResponse

client = TestClient(app)

HIT = {"id": 1, "distance": 0.2, "jurisdiction": "us-ny-nyc",
       "source": "NYC Health Code Article 81", "section": "81.09", "heading": "Foods.",
       "page_start": 12, "page_end": 13, "url": "https://example/a81.pdf#page=12",
       "content": "header\nCold food at or below 41 degrees."}  # fmt: skip


@pytest.fixture
def mode(monkeypatch):
    """Which answerer /ask called, with ANSWER_MODE set to `default`."""
    called = []

    def use(default):
        monkeypatch.setattr("app.main.get_settings", lambda: SimpleNamespace(answer_mode=default))
        monkeypatch.setattr(
            "rag.chain.answer", lambda req: called.append("rag") or AskResponse(answer="r")
        )
        monkeypatch.setattr(
            api, "answer", lambda req: called.append("agent") or AskResponse(answer="a")
        )
        return called

    return use


def test_ask_uses_answer_mode(mode):
    called = mode("agent")
    assert client.post("/ask", json={"question": "cold food?"}).json()["answer"] == "a"
    assert called == ["agent"]


def test_rag_mode_is_the_plain_chain_and_says_so(mode):
    called = mode("rag")
    body = client.post("/ask", json={"question": "cold food?"}).json()
    assert called == ["rag"] and body["mode"] == "rag" and body["agent"] is None


def test_a_request_can_pick_its_mode(mode):
    called = mode("agent")
    client.post("/ask", json={"question": "cold food?", "mode": "rag"})
    assert called == ["rag"]


def test_a_bad_answer_mode_is_reported(mode):
    mode("chain")
    assert client.post("/ask", json={"question": "cold food?"}).status_code == 500


# ------------------------------------------------------------------- the agent's response


class FixedPlanner:
    def plan(self, question):
        steps = [
            {"kind": "data", "template": "violation_by_borough", "violation_code": "02G",
             "since": None},
            {"kind": "rules", "search": "cold holding temperature"},
        ]  # fmt: skip
        result = PlanResult(steps, False, "both")
        result.model = "claude-haiku-5-5"
        return result


class CitingWriter:
    def write(self, question, tool_results, feedback=None, max_input_tokens=None):
        from agent.answer import AnswerResult, sources_for

        sources = sources_for(tool_results)
        cites = [{"n": n, "label": s["label"], "url": s["url"]} for n, s in enumerate(sources, 1)]
        return AnswerResult("**41°F** [2]; 4,561 inspections [1].", citations=cites,
                            sources=sources, input_tokens=1000, output_tokens=100,
                            model="claude-sonnet-5-5")  # fmt: skip


@pytest.fixture
def fake_tools(monkeypatch):
    seen = []

    def rules(query, retriever=None, jurisdiction="us-ny-nyc"):
        seen.append(jurisdiction)
        return [HIT]

    def stats(**values):
        rows = [("Queens", 4561, 22104, 20.6)]
        cols = ["borough", "inspections_citing", "inspections_total", "pct_of_inspections"]
        return StatsResult(values["template"], values, cols, rows, date(2007, 8, 10),
                           date(2022, 7, 19), date(2026, 11, 19))  # fmt: skip

    monkeypatch.setattr(tools, "search_rules", rules)
    monkeypatch.setattr(tools, "get_inspection_stats", stats)
    monkeypatch.setattr("agent.inspections.violation_codes", lambda: {"02G": "Cold TCS food"})
    return seen


def test_agent_response_has_rules_and_data_as_citations(fake_tools):
    graph = build_graph(FixedPlanner(), CitingWriter())
    out = api.answer(AskRequest(question="Queens cold food?", jurisdiction="us-ny-nyc"), graph)
    assert out.mode == "agent" and out.answer.startswith("**41°F**")
    data, rule = out.citations
    assert data.source == "NYC inspection data" and data.url == api.DATASET_URL
    assert "violation by borough, code 02G" in data.heading
    assert "4561" in data.snippet
    assert (rule.source, rule.section, rule.page_start) == (
        "NYC Health Code Article 81",
        "81.09",
        12,
    )
    assert out.retrieved[0].score is None and out.retrieved[1].score == 0.8
    assert out.agent.steps == ["inspection data: violation by borough, 02G",
                               "rules: cold holding temperature"]  # fmt: skip
    assert out.agent.passed is True and out.agent.checked is False  # free check only
    # Haiku 0 tokens + Sonnet 1,000 in and 100 out + one search
    assert out.agent.cost_usd == round((1000 * 2 + 100 * 10) / 1e6 + api.SEARCH_COST, 4)


def test_the_picked_city_reaches_the_rules_search(fake_tools):
    graph = build_graph(FixedPlanner(), CitingWriter())
    api.answer(AskRequest(question="Queens cold food?", jurisdiction="us-ny"), graph)
    assert fake_tools == ["us-ny"]


def test_inspection_data_only_for_new_york_city(fake_tools):
    graph = build_graph(FixedPlanner(), CitingWriter())
    out = api.answer(AskRequest(question="Queens cold food?", jurisdiction="us-ny"), graph)
    assert [c.source for c in out.citations] == ["NYC Health Code Article 81"]
    assert "New York City" in out.agent.errors[0]


def test_out_of_scope_is_not_found():
    class Declines:
        def plan(self, question):
            return PlanResult([], True, "weather")

    out = api.answer(AskRequest(question="weather?"), build_graph(Declines()))
    assert out.confidence == "not_found" and out.citations == []


def test_unknown_model_leaves_cost_empty():
    state = {"plan_info": {"model": "other", "input_tokens": 5, "output_tokens": 1}}
    assert api.cost(state) is None
