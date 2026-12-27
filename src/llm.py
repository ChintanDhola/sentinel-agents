"""LLM provider factory supporting OpenAI, Anthropic, automatic fallback, and MOCK_LLM mode."""

from __future__ import annotations

import logging
import re
from typing import Any, Literal, TypeVar

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from pydantic import BaseModel

from src.config import Settings, get_settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)
ProviderName = Literal["openai", "anthropic", "mock"]

MODEL_ALIASES: dict[str, str] = {
    "claude-3-5-sonnet": "claude-3-5-sonnet-20241022",
    "claude-3-haiku": "claude-3-haiku-20240307",
    "gpt-4o-mini": "gpt-4o-mini",
    "gpt-4o": "gpt-4o",
}

DEFAULT_MODELS: dict[str, str] = {
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-5-sonnet-20241022",
    "mock": "sentinel-mock-v1",
}

HIGH_RISK_KEYWORDS = (
    "delete",
    "purge",
    "drop",
    "refund",
    "wire",
    "payout",
    "transfer",
    "production",
    "prod",
    "deploy",
    "rollback",
    "terminate",
    "revoke",
    "disable",
    "billing",
    "email",
    "ticket",
    "notify",
    "incident",
)

LOW_CONFIDENCE_KEYWORDS = (
    "ambiguous",
    "unclear",
    "unsure",
    "contradictory",
    "estimate",
    "speculate",
    "unknown",
    "incomplete",
    "conflicting",
)

MATH_EXPR_RE = re.compile(r"(?<![A-Za-z0-9_])(\d+(?:\.\d+)?(?:\s*[+\-*/()]\s*\d+(?:\.\d+)?)+)")


def resolve_model_name(provider: str, model: str | None, settings: Settings) -> str:
    """Resolve friendly model aliases into canonical provider model identifiers."""
    if model and model.strip():
        candidate = model.strip()
        return MODEL_ALIASES.get(candidate, candidate)
    if provider == "openai":
        return MODEL_ALIASES.get(settings.openai_model, settings.openai_model)
    if provider == "anthropic":
        return MODEL_ALIASES.get(settings.anthropic_model, settings.anthropic_model)
    return DEFAULT_MODELS["mock"]


def is_high_risk_task(text: str) -> bool:
    lowered = text.lower()
    return any(re.search(rf"\b{re.escape(kw)}\b", lowered) for kw in HIGH_RISK_KEYWORDS)


def is_low_confidence_task(text: str) -> bool:
    lowered = text.lower()
    return any(re.search(rf"\b{re.escape(kw)}\b", lowered) for kw in LOW_CONFIDENCE_KEYWORDS)


def extract_math_expression(text: str) -> str | None:
    match = MATH_EXPR_RE.search(text)
    return match.group(1).strip() if match else None


def build_chat_model(
    provider: ProviderName,
    model: str | None = None,
    settings: Settings | None = None,
) -> BaseChatModel:
    """Instantiate a LangChain ChatModel for OpenAI or Anthropic."""
    cfg = settings or get_settings()
    resolved_model = resolve_model_name(provider, model, cfg)

    if provider == "openai":
        if not cfg.openai_api_key:
            raise ValueError("OPENAI_API_KEY is not configured.")
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=resolved_model,
            api_key=cfg.openai_api_key,
            temperature=cfg.llm_temperature,
            timeout=cfg.llm_timeout_seconds,
            max_retries=2,
        )

    if provider == "anthropic":
        if not cfg.anthropic_api_key:
            raise ValueError("ANTHROPIC_API_KEY is not configured.")
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=resolved_model,
            api_key=cfg.anthropic_api_key,
            temperature=cfg.llm_temperature,
            timeout=cfg.llm_timeout_seconds,
            max_retries=2,
        )

    raise ValueError(f"Cannot build live chat model for provider '{provider}'.")


class LLMRouter:
    """Provider-agnostic LLM client with automatic fallback and deterministic MOCK_LLM support."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def candidate_chain(
        self,
        preferred_provider: str | None = None,
    ) -> list[ProviderName]:
        """Compute ordered provider fallback list based on configuration and credentials."""
        if self.settings.mock_llm or preferred_provider == "mock":
            return ["mock"]

        primary = (preferred_provider or self.settings.default_llm_provider).lower()
        chain: list[ProviderName] = []

        def _has_creds(name: str) -> bool:
            if name == "openai":
                return bool(self.settings.openai_api_key)
            if name == "anthropic":
                return bool(self.settings.anthropic_api_key)
            return False

        if primary in ("openai", "anthropic") and _has_creds(primary):
            chain.append(primary)  # type: ignore[arg-type]

        for alt in ("openai", "anthropic"):
            if alt not in chain and _has_creds(alt):
                chain.append(alt)  # type: ignore[arg-type]

        if not chain or self.settings.allow_mock_fallback:
            if self.settings.allow_mock_fallback or self.settings.mock_llm:
                chain.append("mock")
            elif not chain:
                raise RuntimeError(
                    "No live LLM provider credentials configured. "
                    "Set OPENAI_API_KEY or ANTHROPIC_API_KEY, or enable MOCK_LLM=true."
                )

        return chain

    def invoke_structured(
        self,
        messages: list[BaseMessage],
        schema: type[T],
        *,
        provider: str | None = None,
        model: str | None = None,
        fallback_factory: Any | None = None,
    ) -> tuple[T, str, str]:
        """Invoke LLM with Pydantic structured output, falling back across providers on error.

        Returns tuple of (parsed_object, provider_used, model_used).
        """
        chain = self.candidate_chain(provider)
        errors: list[str] = []

        for candidate in chain:
            if candidate == "mock":
                if fallback_factory is None:
                    raise RuntimeError(
                        f"Mock fallback requested for {schema.__name__} without factory."
                    )
                return fallback_factory(), "mock", DEFAULT_MODELS["mock"]

            resolved_model = resolve_model_name(
                candidate,
                model if candidate == (provider or self.settings.default_llm_provider) else None,
                self.settings,
            )
            try:
                chat_model = build_chat_model(candidate, resolved_model, self.settings)
                runnable = chat_model.with_structured_output(schema)
                result = runnable.invoke(messages)
                parsed = result if isinstance(result, schema) else schema.model_validate(result)
                return parsed, candidate, resolved_model
            except Exception as exc:
                logger.warning(
                    "Structured LLM call failed on %s/%s: %s",
                    candidate,
                    resolved_model,
                    exc,
                )
                errors.append(f"{candidate}/{resolved_model}: {exc}")

        raise RuntimeError(f"All LLM providers failed for {schema.__name__}: {'; '.join(errors)}")

    def invoke_text(
        self,
        messages: list[BaseMessage],
        *,
        provider: str | None = None,
        model: str | None = None,
        fallback_factory: Any | None = None,
    ) -> tuple[str, str, str]:
        """Invoke LLM for plain text response with automatic provider fallback."""
        chain = self.candidate_chain(provider)
        errors: list[str] = []

        for candidate in chain:
            if candidate == "mock":
                if fallback_factory is None:
                    raise RuntimeError(
                        "Mock fallback requested for text invocation without factory."
                    )
                return str(fallback_factory()), "mock", DEFAULT_MODELS["mock"]

            resolved_model = resolve_model_name(
                candidate,
                model if candidate == (provider or self.settings.default_llm_provider) else None,
                self.settings,
            )
            try:
                chat_model = build_chat_model(candidate, resolved_model, self.settings)
                response = chat_model.invoke(messages)
                content = (
                    response.content if isinstance(response.content, str) else str(response.content)
                )
                return content, candidate, resolved_model
            except Exception as exc:
                logger.warning("Text LLM call failed on %s/%s: %s", candidate, resolved_model, exc)
                errors.append(f"{candidate}/{resolved_model}: {exc}")

        raise RuntimeError(f"All LLM providers failed for text generation: {'; '.join(errors)}")
