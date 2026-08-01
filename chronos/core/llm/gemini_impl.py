"""Gemini-backed implementation of the Chronos LLM provider contract."""

from __future__ import annotations

import os

import google.generativeai as genai

from .provider import LLMProvider


class GeminiProvider(LLMProvider):
    """Use Gemini for memory extraction and engineering-history Q&A."""

    model_name = "gemini-1.5-flash"

    def __init__(self) -> None:
        """Configure Gemini with ``GEMINI_API_KEY`` and create its model."""
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY must be set to use GeminiProvider")
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(self.model_name)

    def extract_memories(self, system_prompt: str, content: str) -> str:
        """Extract engineering memories as JSON using Gemini structured output."""
        prompt = (
            "System instructions:\n"
            f"{system_prompt}\n\n"
            "Git commit content to analyze:\n"
            f"{content}"
        )
        response = self.model.generate_content(
            prompt,
            generation_config={"response_mime_type": "application/json"},
        )
        return response.text

    def answer_question(self, system_prompt: str, context: str, question: str) -> str:
        """Return a synthesized answer grounded in engineering history."""
        prompt = (
            "System instructions:\n"
            f"{system_prompt}\n\n"
            "Historical engineering context:\n"
            f"{context}\n\n"
            "Developer question:\n"
            f"{question}"
        )
        response = self.model.generate_content(prompt)
        return response.text
