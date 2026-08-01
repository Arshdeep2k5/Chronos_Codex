"""Coordinate memory retrieval and context-aware LLM responses."""

from __future__ import annotations

from chronos.core.llm.provider import LLMProvider
from chronos.core.prompt_builder import PromptBuilder
from chronos.core.query import QueryEngine


class ContextOrchestrator:
    """Enrich developer requests with relevant, durable engineering context."""

    def __init__(self, query_engine: QueryEngine, llm_provider: LLMProvider) -> None:
        self.query_engine = query_engine
        self.llm_provider = llm_provider

    def answer(self, user_prompt: str) -> str:
        """Retrieve history, construct a constrained prompt, and obtain an answer."""
        memories = self.query_engine.retrieve_relevant_memories(user_prompt)
        system_prompt, u_prompt = PromptBuilder.build_context_prompt(
            memories, user_prompt
        )
        return self.llm_provider.answer_question(system_prompt, system_prompt, u_prompt)
