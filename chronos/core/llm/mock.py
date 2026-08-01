"""Offline provider used when no hosted LLM API key is configured."""

from __future__ import annotations

from .provider import LLMProvider


class MockProvider(LLMProvider):
    """Provide deterministic, network-free responses for local demos and tests."""

    def extract_memories(self, system_prompt: str, content: str) -> str:
        """Return an empty extraction result without fabricating engineering facts."""
        return '{"memories": []}'

    def answer_question(self, system_prompt: str, context: str, question: str) -> str:
        """Explain that semantic answers need a configured hosted provider."""
        return (
            "Chronos is running in mock mode, so it cannot synthesize a historical "
            "answer. Set GROQ_API_KEY, GEMINI_API_KEY, or OPENAI_API_KEY and try again."
        )
