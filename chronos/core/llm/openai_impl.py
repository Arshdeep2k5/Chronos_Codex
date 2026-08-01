"""OpenAI-backed implementation of the Chronos LLM provider contract."""

from __future__ import annotations

from openai import OpenAI

from .provider import LLMProvider


# Fallback provider used when Groq and Gemini credentials are unavailable.
class OpenAIProvider(LLMProvider):
    """Use OpenAI Chat Completions to extract and explain engineering memory."""

    def __init__(self, model: str = "gpt-4o-mini") -> None:
        """Create a client using ``OPENAI_API_KEY`` from the environment."""
        self.client = OpenAI()
        self.model = model

    def extract_memories(self, system_prompt: str, content: str) -> str:
        """Extract memories as a JSON object from Git-derived content."""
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
        """Answer a developer question using historical engineering context."""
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
