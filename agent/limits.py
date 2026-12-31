"""The agent's limits: how long a model call may take, what happens when it fails, and how
many tokens one question may use.

Every model call in the agent (planner, answer writer, verifier) goes through call_model:

- Timeout. Each kind of call has its own (TIMEOUTS). The SDK's default is 10 minutes, far
  longer than anyone waits for an answer.
- Retries. The Anthropic SDK already retries a failed call twice (connection errors,
  timeouts, 408, 409, 429 and 5xx), waiting 0.5 to 8 seconds in between, and follows the
  API's retry-after and x-should-retry headers. RETRIES keeps that at 2.
- Backup model. If the call still fails with an error that another model could get past
  (the API overloaded or down, a timeout, a rate limit), the call is tried once on BACKUP.
  The writer's backup is Haiku: a weaker answer beats none, and the verifier still checks
  it. Errors no model gets past are raised at once: a bad request, a bad API key, or the
  spend limit reached.
- Token budget. TOKEN_BUDGET is how many tokens (in and out, all calls) one question may
  use. The planner and the first answer always run; the verifier and the rewrite run only
  while the budget has room for them (see graph.py). A full run, with a rewrite and its
  check, is about 86,000 tokens, almost all of it the 20,000-token rule text read 4 times.

The question also has a deadline (DEADLINE_S): past it, the graph skips the optional steps
(check and rewrite) and returns what it has.

rag/llm.py is not changed: call_model takes the app's client and, for the Anthropic one,
uses a copy of its SDK client with the agent's timeout and retries.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from rag.llm import StructuredReply

logger = logging.getLogger(__name__)

TIMEOUTS = {"plan": 30.0, "answer": 90.0, "verify": 60.0}  # seconds per attempt
RETRIES = 2
TOKEN_BUDGET = 90_000  # per question; app/config.py has agent_token_budget = 20000, see below
DEADLINE_S = 150.0  # per question
CHARS_PER_TOKEN = 2.7  # measured on this project's prompts (2.4 to 3.0)

# settings.agent_token_budget (20,000) is too small for the agent as built: one rules
# answer alone reads about 20,000 tokens. Changing it means editing app/config.py, which
# waits for the eval commit; until then the agent uses TOKEN_BUDGET.


def estimate_tokens(*texts: str) -> int:
    return int(sum(len(t) for t in texts) / CHARS_PER_TOKEN)


def backup_for(model: str) -> str | None:
    from app.config import get_settings

    s = get_settings()
    return {s.llm_model_large: s.llm_model_small, s.llm_model_small: s.llm_model_large}.get(model)


def can_back_up(exc: Exception) -> bool:
    """True for failures another model might get past."""
    import anthropic

    spend = tuple(
        getattr(anthropic, name)
        for name in ("EnforcedSpendLimitReachedError", "ContractSpendLimitReachedError")
        if hasattr(anthropic, name)
    )
    if isinstance(exc, spend):
        return False  # the whole account is stopped; any model fails the same way
    return isinstance(
        exc,
        anthropic.APIConnectionError  # includes our own timeout (APITimeoutError)
        | anthropic.InternalServerError  # 5xx, including 529 overloaded
        | anthropic.RateLimitError,
    )


@dataclass
class Call:
    reply: StructuredReply[Any]
    model: str  # the model that answered
    backed_up: bool
    first_error: str | None = None


def _client(kind: str):
    from rag.llm import AnthropicClient, get_llm_client

    base = get_llm_client()
    if not isinstance(base, AnthropicClient):
        return base  # another provider, or a test's fake client
    client = copy.copy(base)  # shallow: shares nothing we change
    client._client = base._client.with_options(timeout=TIMEOUTS[kind], max_retries=RETRIES)
    return client


def call_model(kind: str, system: str, user: str, schema, *, model: str, effort=None) -> Call:
    """complete_json with this kind's timeout and retries, then once on the backup model."""
    client = _client(kind)
    try:
        reply = client.complete_json(system, user, schema, model=model, effort=effort)
        return Call(reply, model, backed_up=False)
    except Exception as exc:  # noqa: BLE001
        backup = backup_for(model)
        if backup is None or not can_back_up(exc):
            raise
        logger.warning("%s call on %s failed (%s); trying %s", kind, model, exc, backup)
        reply = client.complete_json(system, user, schema, model=backup, effort=effort)
        return Call(reply, backup, backed_up=True, first_error=f"{type(exc).__name__}: {exc}")
