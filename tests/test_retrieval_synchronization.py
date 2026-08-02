"""Regression coverage for autonomous memory indexing into Chroma."""

from __future__ import annotations

import json

from chronos.core.context_engine import ContextEngine, ContextRequest
from chronos.core.llm.provider import LLMProvider
from chronos.core.query import QueryEngine
from chronos.core.reasoning import ReasoningEngine
from chronos.core.evidence.models import EngineeringActivity
from chronos.utils.renderer import ContextRenderer


class _MemoryProvider(LLMProvider):
    """Return one trusted memory and retain answer context for assertions."""

    def __init__(self) -> None:
        self.answer_context = ""

    def extract_memories(self, system_prompt: str, content: str) -> str:
        return json.dumps(
            {
                "memories": [
                    {
                        "type": "decision",
                        "statement": "Lifecycle state must be persisted per project.",
                        "confidence_score": 0.9,
                    }
                ]
            }
        )

    def answer_question(self, system_prompt: str, context: str, question: str) -> str:
        self.answer_context = context
        return "Answer synthesized from historical context."


class _Collection:
    """Minimal in-memory Chroma collection double used by the real query engine."""

    def __init__(self) -> None:
        self.records: dict[str, dict[str, object]] = {}

    def upsert(
        self, *, ids: list[str], documents: list[str], metadatas: list[dict[str, object]]
    ) -> None:
        for memory_id, document, metadata in zip(ids, documents, metadatas):
            self.records[memory_id] = {"document": document, "metadata": metadata}

    def count(self) -> int:
        return len(self.records)

    def query(self, *, query_texts: list[str], n_results: int) -> dict[str, list[list[str]]]:
        del query_texts
        return {"ids": [list(self.records)[:n_results]]}


class _Client:
    def __init__(self, collection: _Collection) -> None:
        self.collection = collection

    def get_or_create_collection(self, *, name: str) -> _Collection:
        assert name == "chronos_memories"
        return self.collection


def test_activity_memories_are_synchronized_to_semantic_retrieval(tmp_path, monkeypatch) -> None:
    """Autonomous memories are durable in SQLite and immediately retrievable via Chroma."""
    collection = _Collection()
    settings_seen = []
    monkeypatch.setattr(
        "chronos.core.query.chromadb.PersistentClient",
        lambda path, settings: (settings_seen.append(settings), _Client(collection))[1],
    )
    provider = _MemoryProvider()
    query_engine = QueryEngine(
        str(tmp_path / "chronos.db"), str(tmp_path / "chroma"), provider
    )
    try:
        assert settings_seen[0].anonymized_telemetry is False
        assert (
            settings_seen[0].chroma_product_telemetry_impl
            == "chronos.core.telemetry.NoOpProductTelemetry"
        )
        activity = EngineeringActivity(
            session_id="test-session",
            summary="Persist lifecycle management activity.",
            intent_reasoning="Lifecycle state needs durable per-project storage.",
            provenance="INFERRED_INTENT",
            evidence_ids=["evidence-1"],
            files_affected=["chronos/core/lifecycle.py"],
        )
        query_engine.memory_store.save_activity(activity)

        derived = ReasoningEngine(
            query_engine.memory_store, provider, query_engine
        ).derive_memories_from_activity(activity)

        assert len(derived) == 1
        memory = derived[0]
        assert query_engine.memory_store.get_memory(memory.id) == memory
        assert memory.id in collection.records

        retrieved = query_engine.retrieve_relevant_memories("lifecycle")
        assert [item.id for item in retrieved] == [memory.id]

        context = ContextEngine(query_engine).generate_context(
            ContextRequest(operation="edit", prompt="lifecycle")
        )
        rendered = ContextRenderer.render_to_markdown(context)
        provider.answer_question("system", rendered, "lifecycle")
        assert context.memories == [memory]
        assert not context.warnings
        assert memory.statement in provider.answer_context
    finally:
        query_engine.close()
