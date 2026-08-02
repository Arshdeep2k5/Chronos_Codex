"""Abstract interface for language-model providers used by Chronos."""

from __future__ import annotations

from abc import ABC, abstractmethod
import logging
import os

logger = logging.getLogger(__name__)


class LLMProvider(ABC):
    """Contract implemented by providers that extract and answer from memory."""

    @abstractmethod
    def extract_memories(self, system_prompt: str, content: str) -> str:
        """Return a JSON string describing memories extracted from content."""

    @abstractmethod
    def answer_question(self, system_prompt: str, context: str, question: str) -> str:
        """Return an answer to a question using the supplied engineering context."""


def get_llm_provider() -> LLMProvider:
    """Return the highest-priority provider configured in the environment.

    Groq is preferred when several provider keys are present, followed by
    Gemini and OpenAI. A local mock provider keeps the CLI usable for demos
    without an API key.
    """
    if "GROQ_API_KEY" in os.environ:
        from .groq_impl import GroqProvider

        return GroqProvider()
    if "GEMINI_API_KEY" in os.environ:
        from .gemini_impl import GeminiProvider

        return GeminiProvider()
    if "OPENAI_API_KEY" in os.environ:
        from .openai_impl import OpenAIProvider

        return OpenAIProvider()

    from .mock import MockProvider

    logger.info("No LLM API key found; Chronos is running in mock mode.")
    return MockProvider()
