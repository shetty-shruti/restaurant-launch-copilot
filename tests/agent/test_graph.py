"""The agent graph with fake tools and a fake planner: no database, no model."""

import pytest

from agent import graph, planner, tools
from agent.inspections import StatsResult
from agent.planner import KeywordPlanner, Plan, PlanResult, Step, check_plan


@pytest.fixture
def fake_tools(monkeypatch):
    calls = []

    def rules(query, retriever=None):
        calls.append(("rules", query))
        return [{"source": "NYC Health Code", "section": "81.09", "heading": "Temperature",
                 "jurisdiction": "us-ny-nyc", "content": "41F", "url": "u"}]  # fmt: skip

    monkeypatch.setattr(tools, "search_rules", rules)

    def stats(**values):
        calls.append(("data", values))
        return StatsResult(values["template"], values, ["n"], [(1,)], None, None, None)

    monkeypatch.setattr(tools, "get_inspection_stats", stats)
    return calls


@pytest.fixture(autouse=True)
def fake_codes(monkeypatch):
    codes = {"02G": "cold food", "04L": "mice"}
    monkeypatch.setattr(planner, "violation_codes", lambda: codes)
    monkeypatch.setattr("agent.inspections.violation_codes", lambda: codes)  # the answer step


class FixedPlanner:
    def __init__(self, result: PlanResult):
        self.result = result

    def plan(self, question):
        return self.result


def test_rules_question(fake_tools):
    state = graph.run("Do I need a handwashing sink?")
    assert fake_tools == [("rules", "Do I need a handwashing sink?")]
    # plan, search_rules, write_answer, verify: the reducer adds them up
    assert state["steps"] == 4
    assert state["verdict"]["passed"]


def test_data_question(fake_tools):
    graph.run("Most common critical violations in Queens?")
    assert fake_tools == [
        ("data", {"template": "top_violations", "borough": "Queens", "critical_only": True,
                  "limit": 5}),
    ]  # fmt: skip


def test_both_kinds_run_before_the_answer(fake_tools):
    both = PlanResult(
        [
            {"kind": "data", "template": "violation_by_borough", "violation_code": "02G"},
            {"kind": "rules", "search": "cold holding temperature"},
        ],
        False,
        "both",
    )
    state = graph.run("cold food in Queens?", FixedPlanner(both))
    # two steps: each searches its own text, not the question
    assert fake_tools[0][0] == "data" and fake_tools[1] == ("rules", "cold holding temperature")
    assert state["done"] == 2 and len(state["tool_results"]) == 2
    assert "NYC inspection data: violation_by_borough, code 02G" in state["answer"]
    assert "NYC Health Code 81.09" in state["answer"]


def test_out_of_scope_declines_without_tools(fake_tools):
    state = graph.run("Weather tomorrow?", FixedPlanner(PlanResult([], True, "weather")))
    assert fake_tools == []
    assert state["answer"].startswith("I can't answer")


def test_step_cap(fake_tools):
    many = PlanResult([{"kind": "rules", "search": f"s{i}"} for i in range(20)], False, "many")
    state = graph.run("q", FixedPlanner(many))
    assert state["steps"] == graph.MAX_STEPS  # plan + 5 searches + answer + verify
    assert len(fake_tools) == graph.MAX_STEPS - 3


# ------------------------------------------------------------------- check_plan


def test_check_plan_drops_bad_values_and_keeps_good_ones():
    plan = Plan(
        steps=[
            Step(kind="data", template="violation_by_borough", violation_code="99Z"),  # made up
            Step(kind="data", template="top_violations", since="last spring"),  # bad date
            Step(kind="rules", search="  "),  # empty
            Step(kind="rules", search="cold holding temperature"),
        ],
        out_of_scope=False,
        reason="r",
    )
    result = check_plan(plan, "q")
    assert result.steps == [{"kind": "rules", "search": "cold holding temperature"}]
    assert len(result.errors) == 3 and not result.fell_back


def test_check_plan_falls_back_when_nothing_is_valid():
    plan = Plan(steps=[Step(kind="data", template=None)], out_of_scope=False, reason="r")
    result = check_plan(plan, "my question")
    assert result.fell_back and result.steps == [{"kind": "rules", "search": "my question"}]


def test_model_failure_falls_back(monkeypatch):
    import rag.llm

    def broken():
        raise RuntimeError("API down")

    monkeypatch.setattr(rag.llm, "get_llm_client", broken)
    result = planner.ModelPlanner(model="x").plan("my question")
    assert result.fell_back and "API down" in result.errors[0]


@pytest.mark.parametrize(
    "question,template",
    [
        ("How often is 04L cited in each borough?", "violation_by_borough"),
        ("What share of Bronx restaurants have grade A?", "current_grades"),
        ("How many restaurants were closed in Brooklyn?", "closures"),
    ],
)
def test_keyword_planner_picks_template(question, template):
    assert KeywordPlanner().plan(question).steps[0]["template"] == template


# ------------------------------------------------------------------- verify and rewrite


class ScriptedWriter:
    """Returns the given answers in order and records the feedback it was sent."""

    def __init__(self, *answers):
        self.answers, self.feedback = list(answers), []

    def write(self, question, tool_results, feedback=None, max_input_tokens=None):
        from agent.answer import AnswerResult, sources_for

        self.feedback.append(feedback)
        return AnswerResult(self.answers.pop(0), sources=sources_for(tool_results))


def test_wrong_number_is_rewritten_once(fake_tools):
    writer = ScriptedWriter("Hold it at 45F [1].", "Hold it at 41F [1].")
    state = graph.run("Cold holding?", writer=writer)
    assert writer.feedback[0] is None
    assert "45" in writer.feedback[1]  # the problem goes back to the writer
    assert state["answer"] == "Hold it at 41F [1]."
    assert state["first_answer"] == "Hold it at 45F [1]."
    assert [v["passed"] for v in state["verdicts"]] == [False, True]
    assert state["rewrites"] == 1


def test_second_failure_ends_without_another_rewrite(fake_tools):
    writer = ScriptedWriter("45F [1].", "Still 45F [1].")
    state = graph.run("Cold holding?", writer=writer)
    assert state["answer"] == "Still 45F [1]."
    assert [v["passed"] for v in state["verdicts"]] == [False, False]
    assert state["rewrites"] == 1


def test_plan_without_a_database_drops_only_code_steps(monkeypatch):
    def down():
        raise OSError("connection refused")

    monkeypatch.setattr(planner, "violation_codes", down)
    plan = Plan(
        steps=[
            Step(kind="data", template="violation_by_borough", violation_code="02G"),
            Step(kind="data", template="top_violations", borough="Queens"),
        ],
        out_of_scope=False,
        reason="r",
    )
    result = check_plan(plan, "q")
    assert [s["template"] for s in result.steps] == ["top_violations"]
    assert "could not load violation codes" in result.errors[0]
