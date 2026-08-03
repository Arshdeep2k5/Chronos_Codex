"""Regression tests for evidence-rich, durable engineering memory extraction."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

from chronos.core.evidence.base import EvidenceBuffer
from chronos.core.evidence.filesystem_collector import FileSystemCollector
from chronos.core.evidence.models import EngineeringActivity, EvidenceItem, EvidenceKind
from chronos.core.llm.provider import LLMProvider
from chronos.core.reasoning import ReasoningEngine
from chronos.core.synthesizer import ActivitySynthesizer
from chronos.memory.models import MemoryType
from chronos.memory.schema import MemoryStore


class _MemoryResponseProvider(LLMProvider):
    """Return a controlled engineering-memory payload for reasoning tests."""

    def __init__(self, statement: str) -> None:
        self.statement = statement

    def extract_memories(self, system_prompt: str, content: str) -> str:
        return json.dumps(
            {
                "memories": [
                    {
                        "type": "decision",
                        "statement": self.statement,
                        "confidence_score": 0.9,
                    }
                ]
            }
        )

    def answer_question(self, system_prompt: str, context: str, question: str) -> str:
        return ""


def _activity(summary: str = "Synchronize activity-derived memory indexing.") -> EngineeringActivity:
    return EngineeringActivity(
        session_id="quality-test",
        summary=summary,
        intent_reasoning="Activity memories must remain discoverable through semantic retrieval.",
        provenance="INFERRED_INTENT",
        evidence_ids=["evidence-1"],
        files_affected=["chronos/core/query.py"],
    )


def test_filesystem_context_is_bounded_and_extracts_declared_symbols(tmp_path: Path) -> None:
    """Collector evidence includes useful code context without reading whole files."""
    source = tmp_path / "module.py"
    source.write_text("class QueryEngine:\n    pass\n\ndef retrieve_memories():\n    pass\n")

    preview, symbols = FileSystemCollector._text_context(source)

    assert "class QueryEngine" in preview
    assert symbols == ["QueryEngine", "retrieve_memories"]
    assert len(preview) <= FileSystemCollector._MAX_CONTEXT_CHARS


def test_manifest_includes_only_bounded_filtered_diff(tmp_path: Path, monkeypatch) -> None:
    """Synthesis receives a compact diff for paths already approved by Git filtering."""
    provider = _MemoryResponseProvider("QueryEngine synchronizes memory indexes.")
    with MemoryStore(str(tmp_path / "chronos.db")) as store:
        synthesizer = ActivitySynthesizer(
            EvidenceBuffer(), store, provider, ReasoningEngine(store, provider), str(tmp_path)
        )
        monkeypatch.setattr(
            "chronos.core.synthesizer.subprocess.run",
            lambda *args, **kwargs: subprocess.CompletedProcess(
                args[0], 0, "diff --git a/chronos/core/query.py b/chronos/core/query.py\n+index_memories()\n", ""
            ),
        )
        item = EvidenceItem(
            collector_id="test",
            kind=EvidenceKind.FILE_MODIFICATION,
            payload={
                "path": "chronos/core/query.py",
                "content_preview": "def index_memories(): pass",
                "symbols": ["index_memories"],
            },
        )

        manifest = synthesizer._build_manifest(
            [item], "INFERRED_INTENT", ["chronos/core/query.py"], ["chronos/core/query.py"]
        )

    assert "index_memories" in manifest["git_diff"]
    assert manifest["evidence"][0]["payload"]["symbols"] == ["index_memories"]


def test_reasoning_rejects_filename_only_change_summaries(tmp_path: Path) -> None:
    """A file-change description alone must not become durable knowledge."""
    provider = _MemoryResponseProvider("Modified query.py")
    activity = _activity()
    with MemoryStore(str(tmp_path / "chronos.db")) as store:
        store.save_activity(activity)
        derived = ReasoningEngine(store, provider).derive_memories_from_activity(activity)

        assert derived == []
        assert store.get_active_memories() == []


def test_reasoning_normalizes_memory_type_synonyms(tmp_path: Path) -> None:
    """Autonomous promotion accepts recognized provider labels without crashing."""
    class RationaleProvider(_MemoryResponseProvider):
        def extract_memories(self, system_prompt: str, content: str) -> str:
            return json.dumps(
                {
                    "memories": [
                        {
                            "type": "implementation rationale",
                            "statement": "SQLite remains canonical during retrieval fallback.",
                            "confidence_score": 0.9,
                        }
                    ]
                }
            )

    activity = _activity()
    with MemoryStore(str(tmp_path / "chronos.db")) as store:
        store.save_activity(activity)
        derived = ReasoningEngine(
            store, RationaleProvider("unused")
        ).derive_memories_from_activity(activity)

    assert [memory.type for memory in derived] == [MemoryType.DECISION]


def test_reasoning_consolidates_overlapping_active_memories(tmp_path: Path) -> None:
    """Equivalent durable facts share one canonical memory across activities."""
    statement = (
        "QueryEngine indexes activity-derived memories into Chroma immediately "
        "after SQLite persistence."
    )
    provider = _MemoryResponseProvider(statement)
    first_activity = _activity("Add activity memory synchronization.")
    second_activity = _activity("Reinforce activity memory synchronization.")

    with MemoryStore(str(tmp_path / "chronos.db")) as store:
        store.save_activity(first_activity)
        first = ReasoningEngine(store, provider).derive_memories_from_activity(first_activity)
        store.save_activity(second_activity)
        second = ReasoningEngine(store, provider).derive_memories_from_activity(second_activity)

        active = store.get_active_memories()
        links = store._connection.execute(
            "SELECT memory_id FROM activity_memories WHERE activity_id IN (?, ?)",
            (first_activity.id, second_activity.id),
        ).fetchall()

    assert len(first) == len(second) == 1
    assert len(active) == 1
    assert first[0].id == second[0].id == active[0].id
    assert {row[0] for row in links} == {active[0].id}


def test_save_activity_is_idempotent(tmp_path: Path) -> None:
    """Re-persisting the same activity ID must not raise IntegrityError."""
    activity = _activity("Idempotency regression check.")
    with MemoryStore(str(tmp_path / "chronos.db")) as store:
        store.save_activity(activity)
        store.save_activity(activity)  # must not raise
        rows = store._connection.execute(
            "SELECT COUNT(*) FROM activities WHERE id = ?", (activity.id,)
        ).fetchone()
        assert rows[0] == 1  # exactly one row, not two


def test_generic_update_phrases_are_not_durable() -> None:
    """Commit-message boilerplate about package/doc updates must be filtered."""
    from chronos.memory.models import is_durable_engineering_statement

    assert not is_durable_engineering_statement(
        "Updated package information and documentation"
    )
    assert not is_durable_engineering_statement(
        "Updated README.md to reflect changes in the chronos module"
    )
    # Meaningful update statement that carries rationale should still pass
    assert is_durable_engineering_statement(
        "Updated the storage layer to ensure durability guarantees are enforced"
    )

