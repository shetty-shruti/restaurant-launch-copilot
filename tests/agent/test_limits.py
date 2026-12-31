"""The agent's limits, with fake clients and tools: no API calls, no database."""

from types import SimpleNamespace

import anthropic
import httpx2
import pytest

from agent import graph, limits, tools
from agent.answer import AnswerResult, ModelWriter, sources_for
from agent.planner import PlanResult
from agent.verifier import Verdict


def api_error(cls, status):
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    return cls("boom", response=httpx2.Response(status, request=request), body=None)


@pytest.fixture
def models(monkeypatch):
    settings = SimpleNamespace(llm_model_large="big", llm_model_small="small")
    monkeypatch.setattr("app.config.get_settings", lambda: settings)


class FakeClient:
    """Fails with the given errors in turn, then answers; records the models asked."""

    def __init__(self, *errors):
        self.errors, self.models = list(errors), []

    def complete_json(self, system, user, schema, model=None, effort=None):
        self.models.append(model)
        if self.errors:
            raise self.errors.pop(0)
        return SimpleNamespace(parsed="ok", input_tokens=10, output_tokens=2)


def use(monkeypatch, client):
    monkeypatch.setattr("rag.llm.get_llm_client", lambda: client)


# ------------------------------------------------------------------- call_model


def test_overloaded_goes_to_the_backup(monkeypatch, models):
    client = FakeClient(api_error(anthropic.OverloadedError, 529))
    use(monkeypatch, client)
    call = limits.call_model("answer", "s", "u", object, model="big")
    assert client.models == ["big", "small"]
    assert call.backed_up and call.model == "small" and "OverloadedError" in call.first_error


def test_timeout_goes_to_the_backup(monkeypatch, models):
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    client = FakeClient(anthropic.APITimeoutError(request=request))
    use(monkeypatch, client)
    assert limits.call_model("plan", "s", "u", object, model="small").model == "big"


@pytest.mark.parametrize(
    "error",
    [
        api_error(anthropic.BadRequestError, 400),
        api_error(anthropic.AuthenticationError, 401),
    ],
)
def test_errors_no_model_gets_past_are_raised(monkeypatch, models, error):
    client = FakeClient(error)
    use(monkeypatch, client)
    with pytest.raises(type(error)):
        limits.call_model("answer", "s", "u", object, model="big")
    assert client.models == ["big"]  # no backup tried


def test_spend_limit_is_not_backed_up():
    if not hasattr(anthropic, "EnforcedSpendLimitReachedError"):
        pytest.skip("SDK without this error class")
    error = api_error(anthropic.EnforcedSpendLimitReachedError, 429)
    assert not limits.can_back_up(error)
    assert limits.can_back_up(api_error(anthropic.RateLimitError, 429))


def test_backup_failing_too_is_raised(monkeypatch, models):
    client = FakeClient(*[api_error(anthropic.OverloadedError, 529)] * 2)
    use(monkeypatch, client)
    with pytest.raises(anthropic.OverloadedError):
        limits.call_model("answer", "s", "u", object, model="big")


def test_real_client_gets_the_timeout(monkeypatch):
    from rag.llm import AnthropicClient

    base = AnthropicClient("test-key", "small")
    monkeypatch.setattr("rag.llm.get_llm_client", lambda: base)
    copy = limits._client("plan")
    assert copy._client.timeout == limits.TIMEOUTS["plan"]
    assert copy._client.max_retries == limits.RETRIES
    assert base._client.timeout != limits.TIMEOUTS["plan"]  # the app's client is unchanged


# ------------------------------------------------------------------- the writer's budget


def rules_result(n, chars):
    hits = [{"source": "NYC Health Code", "section": f"81.{i:02d}", "jurisdiction": "us-ny-nyc",
             "content": "x" * chars, "url": None} for i in range(n)]  # fmt: skip
    return {"tool": "search_rules", "step": {}, "query": "q", "hits": hits}


def test_writer_leaves_out_the_last_sources_to_fit(monkeypatch):
    seen = []

    def fake_call(kind, system, user, schema, model, effort=None):
        seen.append(user)
        parsed = SimpleNamespace(answer="a [1]", citation_ids=[1], confidence="high")
        reply = SimpleNamespace(parsed=parsed, input_tokens=5, output_tokens=1)
        return limits.Call(reply, model, backed_up=False)

    monkeypatch.setattr(limits, "call_model", fake_call)
    writer = ModelWriter(model="big")
    result = writer.write("q", [rules_result(5, 2700)], max_input_tokens=3000)
    assert len(result.sources) < 5 and "81.00" in seen[0] and "81.04" not in seen[0]
    assert "left out" in result.error
    assert len(writer.write("q", [rules_result(5, 2700)]).sources) == 5  # no budget: all kept


# ------------------------------------------------------------------- the graph's limits


@pytest.fixture
def one_rule(monkeypatch):
    def rules(query, retriever=None):
        return rules_result(1, 30)["hits"]

    monkeypatch.setattr(tools, "search_rules", rules)


class TokenWriter:
    """Writes a fixed answer and reports a fixed token use."""

    def __init__(self, tokens_in):
        self.tokens_in, self.calls = tokens_in, 0

    def write(self, question, tool_results, feedback=None, max_input_tokens=None):
        self.calls += 1
        return AnswerResult("45F [1]", sources=sources_for(tool_results),
                            input_tokens=self.tokens_in)  # fmt: skip


class FailingChecker:
    def check(self, question, answer, confidence, sources):
        return Verdict(passed=False, feedback="- wrong", input_tokens=1000, output_tokens=100)


def test_a_failed_tool_is_noted_and_the_answer_still_comes(monkeypatch):
    def broken(query, retriever=None):
        raise RuntimeError("database down")

    monkeypatch.setattr(tools, "search_rules", broken)
    state = graph.run("Do I need a handwashing sink?")
    assert state["errors"] == ["rules search failed: database down"]
    assert state["answer"]


def test_no_rewrite_when_the_budget_has_no_room(monkeypatch, one_rule):
    monkeypatch.setattr(limits, "token_budget", lambda: 30_000)
    writer = TokenWriter(tokens_in=20_000)
    state = graph.build_graph(writer=writer, verifier=FailingChecker()).invoke({"question": "q"})
    assert writer.calls == 1
    assert state["skipped"][0].startswith("rewrite skipped: needs about")


def test_rewrite_when_the_budget_has_room(monkeypatch, one_rule):
    writer = TokenWriter(tokens_in=20_000)
    state = graph.build_graph(writer=writer, verifier=FailingChecker()).invoke({"question": "q"})
    assert writer.calls == 2 and state.get("skipped", []) == []


def test_claim_check_skipped_when_over_budget(monkeypatch, one_rule):
    monkeypatch.setattr(limits, "token_budget", lambda: 20_500)
    state = graph.build_graph(writer=TokenWriter(20_000), verifier=FailingChecker()).invoke(
        {"question": "q"}
    )
    assert state["verdict"]["skipped"].startswith("claim check skipped")
    assert state["verdict"]["model"] is None  # only the free number check ran


def test_past_the_deadline_answers_with_what_it_has(monkeypatch):
    calls = []
    monkeypatch.setattr(tools, "search_rules", lambda q, retriever=None: calls.append(q) or [])
    monkeypatch.setattr(limits, "DEADLINE_S", -1.0)
    plan = SimpleNamespace(
        plan=lambda q: PlanResult(
            [{"kind": "rules", "search": "a"}, {"kind": "rules", "search": "b"}], False, "two"
        )
    )
    state = graph.build_graph(planner=plan, verifier=FailingChecker()).invoke({"question": "q"})
    assert calls == []  # no tool ran
    assert state["answer"] and state["skipped"]
