"""Groq-backed implementation of the Chronos LLM provider contract."""

from __future__ import annotations

import os

from groq import Groq

from .provider import LLMProvider


DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"


class GroqProvider(LLMProvider):
    """Use Groq chat completions for memory extraction and Q&A."""

    def __init__(self) -> None:
        """Create a Groq client using ``GROQ_API_KEY`` from the environment."""
        if not os.environ.get("GROQ_API_KEY"):
            raise ValueError("GROQ_API_KEY must be set to use GroqProvider")
        self.model = os.environ.get("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL
        self.client = Groq()

    def extract_memories(self, system_prompt: str, content: str) -> str:
        """Extract engineering memories as a JSON object."""
        response = self.client.chat.completions.create(
            model=self.model,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
        )
        return response.choices[0].message.content or ""

    def answer_question(self, system_prompt: str, context: str, question: str) -> str:
        """Return a synthesized answer grounded in engineering history."""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": f"Historical engineering context:\n{context}\n\nQuestion:\n{question}",
                },
            ],
        )
        return response.choices[0].message.content or ""
