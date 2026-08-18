"""Tests for the context orchestration wrapper."""

from __future__ import annotations

from chronos.core.orchestrator import ContextOrchestrator


def test_orchestrator_passes_system_prompt_context_and_question() -> None:
    """The LLM should receive the rendered context, not the raw system prompt twice."""

    class FakeQueryEngine:
        def retrieve_relevant_memories(self, query: str):
            assert query == "why is sqlite used?"
            return []

    class FakeProvider:
        def __init__(self) -> None:
            self.calls = []

        def answer_question(self, system_prompt: str, context: str, question: str) -> str:
            self.calls.append((system_prompt, context, question))
            return "ok"

    provider = FakeProvider()
    orchestrator = ContextOrchestrator(FakeQueryEngine(), provider)

    result = orchestrator.answer("why is sqlite used?")

    from chronos.core.prompt_builder import PromptBuilder
    expected_prompt, _ = PromptBuilder.build_context_prompt([], "why is sqlite used?")
    assert result == "ok"
    assert provider.calls == [
        (
            expected_prompt,
            "why is sqlite used?",
            "why is sqlite used?",
        )
    ]
