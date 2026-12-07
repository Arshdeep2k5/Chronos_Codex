"""Abstract interface and dynamic factory for Chronos LLM providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from chronos.core.telemetry import ExecutionTelemetry, LLMResponse

if TYPE_CHECKING:
    from chronos.config.models import ResolvedConfig

logger = logging.getLogger(__name__)


class LLMProvider(ABC):
    """Contract implemented by providers that extract and answer from memory."""

    last_telemetry: ExecutionTelemetry | None = None

    @abstractmethod
    def extract_memories(self, system_prompt: str, content: str) -> str:
        """Return a JSON string describing memories extracted from content."""

    @abstractmethod
    def answer_question(self, system_prompt: str, context: str, question: str) -> LLMResponse:
        """Return an answer to a question using the supplied engineering context."""


def get_llm_provider(
    provider_name: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    config: ResolvedConfig | None = None,
    repo_path: Path | None = None,
) -> LLMProvider:
    """Return an instantiated LLMProvider resolved across config tiers and manual overrides.

    Resolution order:
    1. Explicit function arguments (`provider_name`, `model`, `api_key`).
    2. Supplied `config` instance (`ResolvedConfig`).
    3. Resolved configuration via `chronos.config.get_config(repo_path)`.
    """
    from chronos.config import get_config
    from chronos.config.models import SUPPORTED_PROVIDERS

    resolved = config or get_config(repo_path=repo_path)

    req_provider = provider_name if provider_name is not None else resolved.active_provider
    effective_provider = req_provider.lower().strip()

    if effective_provider not in SUPPORTED_PROVIDERS:
        raise ValueError(
            f"Unsupported LLM provider: '{effective_provider}'. "
            f"Supported providers: {SUPPORTED_PROVIDERS}"
        )

    # Resolve model
    provider_settings = resolved.providers.get(effective_provider)
    effective_model = model or (
        provider_settings.model
        if provider_settings and provider_settings.model
        else (resolved.active_model if effective_provider == resolved.active_provider else None)
    )

    # Resolve API key
    raw_key = api_key if api_key is not None else (
        provider_settings.api_key
        if provider_settings and provider_settings.api_key
        else (resolved.active_api_key if effective_provider == resolved.active_provider else None)
    )
    effective_key = raw_key.strip() if raw_key and raw_key.strip() else None

    # When provider is explicitly specified, instantiate directly (raising ValueError if keys missing)
    if provider_name is not None:
        if effective_provider == "gemini":
            if not effective_key:
                raise ValueError("GEMINI_API_KEY must be set to use GeminiProvider")
            from .gemini_impl import GeminiProvider

            return GeminiProvider(model=effective_model, api_key=effective_key)

        if effective_provider == "groq":
            if not effective_key:
                raise ValueError("GROQ_API_KEY must be set to use GroqProvider")
            from .groq_impl import GroqProvider

            return GroqProvider(model=effective_model, api_key=effective_key)

        if effective_provider == "openai":
            if not effective_key:
                raise ValueError("OPENAI_API_KEY must be set to use OpenAIProvider")
            from .openai_impl import OpenAIProvider

            return OpenAIProvider(model=effective_model, api_key=effective_key)

        if effective_provider == "mock":
            from .mock import MockProvider

            return MockProvider(model=effective_model)

    # When auto-resolving (provider_name is None):
    # Try the active provider; if credentials are missing, fall back to MockProvider.
    if effective_provider in ("gemini", "groq", "openai") and not effective_key:
        logger.info(
            "%s credentials missing in active configuration; falling back to MockProvider",
            effective_provider,
        )
        from .mock import MockProvider

        return MockProvider(model=effective_model or "mock-extractor")

    if effective_provider == "gemini":
        try:
            from .gemini_impl import GeminiProvider

            return GeminiProvider(model=effective_model, api_key=effective_key)
        except ValueError as exc:
            logger.info("Gemini credentials missing (%s); falling back to MockProvider", exc)

    elif effective_provider == "groq":
        try:
            from .groq_impl import GroqProvider

            return GroqProvider(model=effective_model, api_key=effective_key)
        except ValueError as exc:
            logger.info("Groq credentials missing (%s); falling back to MockProvider", exc)

    elif effective_provider == "openai":
        try:
            from .openai_impl import OpenAIProvider

            return OpenAIProvider(model=effective_model, api_key=effective_key)
        except ValueError as exc:
            logger.info("OpenAI credentials missing (%s); falling back to MockProvider", exc)

    from .mock import MockProvider

    return MockProvider(model=effective_model or "mock-extractor")
