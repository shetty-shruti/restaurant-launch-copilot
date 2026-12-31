"""One small interface over the LLM provider, so switching provider is a one-file change."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Literal, Protocol, TypeVar

from pydantic import BaseModel

from app.config import get_settings

T = TypeVar("T", bound=BaseModel)


@dataclass
class StructuredReply[M: BaseModel]:
    parsed: M  # the reply, already validated against the Pydantic model
    model: str  # the model that actually answered (can differ after a fallback)
    input_tokens: int
    output_tokens: int


class LLMClient(Protocol):
    def complete(self, system: str, user: str, *, model: str | None = None) -> str: ...

    def complete_json(
        self,
        system: str,
        user: str,
        schema: type[T],
        *,
        model: str | None = None,
        effort: Literal["low", "medium", "high"] | None = None,
    ) -> StructuredReply[T]: ...


class AnthropicClient:
    """Calls the Anthropic Messages API directly (used until Bedrock access is approved)."""

    def __init__(
        self,
        api_key: str,
        default_model: str,
        max_tokens: int = 16000,
        timeout: float = 120.0,
        max_retries: int = 2,
    ) -> None:
        """`timeout`: seconds to wait for one attempt (the SDK's own default is 10 minutes).
        `max_retries`: the SDK retries connection errors, timeouts, 408, 409, 429 and 5xx
        this many times, waiting 0.5 to 8 seconds in between (2 is the SDK's default)."""
        import anthropic

        self._client = anthropic.Anthropic(
            api_key=api_key, timeout=timeout, max_retries=max_retries
        )
        self._default_model = default_model
        self._max_tokens = max_tokens

    def with_limits(self, timeout: float, max_retries: int) -> AnthropicClient:
        """A copy that waits `timeout` seconds per attempt and retries `max_retries` times.
        The agent gives each kind of call its own (agent/limits.py)."""
        import copy

        other = copy.copy(self)
        other._client = self._client.with_options(timeout=timeout, max_retries=max_retries)
        return other

    def complete(self, system: str, user: str, *, model: str | None = None) -> str:
        response = self._client.messages.create(
            model=model or self._default_model,
            max_tokens=self._max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        # The reply is a list of content blocks; join the text ones.
        return "".join(block.text for block in response.content if block.type == "text")

    def complete_json(
        self,
        system: str,
        user: str,
        schema: type[T],
        *,
        model: str | None = None,
        effort: Literal["low", "medium", "high"] | None = None,
    ) -> StructuredReply[T]:
        """Ask for a reply that matches `schema` (structured outputs).

        The API constrains the model to emit JSON matching the schema, and the SDK parses
        it into the Pydantic model, so we never hand-parse JSON or retry on bad output.

        `fallbacks="default"`: if the model declines for a safety reason, the API re-runs
        the request on a fallback model inside the same call (server-side fallback beta).
        `effort` (low, medium, high) sets how much the model thinks; None is the default.
        """
        from anthropic import omit

        response = self._client.beta.messages.parse(
            model=model or self._default_model,
            max_tokens=self._max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_format=schema,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            output_config={"effort": effort} if effort else omit,
        )
        if response.stop_reason == "refusal" or response.parsed_output is None:
            raise RuntimeError(f"The model returned no answer (stop_reason={response.stop_reason})")
        return StructuredReply(
            parsed=response.parsed_output,
            model=response.model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )


@lru_cache
def get_llm_client() -> LLMClient:
    """Return a client for settings.llm_provider. Bedrock comes later as a second provider."""
    settings = get_settings()
    if settings.llm_provider == "anthropic":
        if not settings.anthropic_api_key:
            raise RuntimeError("LLM_PROVIDER=anthropic but ANTHROPIC_API_KEY is not set in .env")
        return AnthropicClient(
            settings.anthropic_api_key,
            settings.llm_model_small,
            timeout=settings.llm_timeout_s,
            max_retries=settings.llm_max_retries,
        )
    raise NotImplementedError(f"LLM provider {settings.llm_provider!r} is not implemented yet")
