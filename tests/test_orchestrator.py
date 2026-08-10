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

    assert result == "ok"
    assert provider.calls == [
        (
            "You are an expert developer generating a solution for the user's request. Treat the following engineering history as binding context: strictly honor its historical decisions and mandatory constraints, and avoid repeating documented past failures. Where history is silent, use sound engineering judgment.\n\n## HISTORICAL DECISIONS\n- No applicable active memories.\n\n## MANDATORY CONSTRAINTS\n- No applicable active memories.\n\n## PAST FAILURES\n- No applicable active memories.\n\n## ENGINEERING PATTERNS\n- No applicable active memories.",
            "why is sqlite used?",
            "why is sqlite used?",
        )
    ]
