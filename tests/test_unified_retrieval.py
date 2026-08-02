"""Coverage for unified engineering context assembled by QueryEngine."""

from __future__ import annotations

from pathlib import Path
import subprocess

from chronos.core.context_engine import ContextEngine, ContextRequest
from chronos.core.evidence.models import EngineeringActivity
from chronos.core.query import QueryEngine, SupportingEvidence
from chronos.memory.models import EngineeringMemory, Evidence, MemoryType
from chronos.memory.schema import MemoryStore
from chronos.utils.renderer import ContextRenderer


def _memory() -> EngineeringMemory:
    return EngineeringMemory(
        type=MemoryType.DECISION,
        statement="Reasoning rejects filename-only memories before canonicalization.",
        confidence_score=0.9,
        evidence=Evidence(
            commit_hash="not-a-git-commit",
            files_affected=["chronos/core/reasoning.py"],
            source_type="activity",
        ),
    )


def test_query_engine_aggregates_activity_and_source_evidence(tmp_path: Path) -> None:
    """Canonical memories gain immutable activity and bounded code support."""
    project = tmp_path / "project"
    source = project / "chronos" / "core" / "reasoning.py"
    source.parent.mkdir(parents=True)
    source.write_text(
        "from chronos.memory.schema import MemoryStore\n\n"
        "class ReasoningEngine:\n"
        "    def derive_memories(self):\n"
        "        return []\n"
    )
    store = MemoryStore(str(project / ".chronos" / "chronos.db"))
    try:
        memory = _memory()
        activity = EngineeringActivity(
            session_id="test",
            summary="Reject shallow memory descriptions.",
            intent_reasoning="Filename-only statements do not preserve engineering rationale.",
            provenance="INFERRED_INTENT",
            evidence_ids=["evidence-1"],
            files_affected=["chronos/core/reasoning.py"],
        )
        store.save_memory(memory)
        store.save_activity(activity)
        store.link_activity_memory(activity.id, memory.id)

        engine = object.__new__(QueryEngine)
        engine.memory_store = store
        engine.workspace_path = project
        evidence = engine.retrieve_supporting_evidence([memory], "reasoning engine")

        assert [item.id for item in evidence.activities] == [activity.id]
        assert evidence.source_evidence[0].file_path == "chronos/core/reasoning.py"
        assert "ReasoningEngine" in evidence.source_evidence[0].symbols
        assert evidence.relationships == [
            "chronos/core/reasoning.py -> chronos/memory/schema"
        ]
    finally:
        store.close()


def test_context_renderer_includes_grounded_evidence_sections() -> None:
    """Rendered provider context exposes facts, provenance, code, and relationships."""
    memory = _memory()

    class FakeQueryEngine:
        def retrieve_relevant_memories(self, query: str):
            return [memory]

        def retrieve_supporting_evidence(self, *args):
            return SupportingEvidence(
                source_evidence=[
                    {
                        "file_path": "chronos/core/reasoning.py",
                        "symbols": ["ReasoningEngine"],
                        "related_components": ["chronos/memory/schema"],
                        "snippet": "class ReasoningEngine:",
                    }
                ],
                relationships=["chronos/core/reasoning.py -> chronos/memory/schema"],
            )

        def explain_file(self, file_path: str):
            return []

    result = ContextEngine(FakeQueryEngine()).generate_context(
        ContextRequest(prompt="reasoning", operation="edit")
    )
    rendered = ContextRenderer.render_to_markdown(result)

    assert memory.statement in rendered
    assert "## SOURCE EVIDENCE" in rendered
    assert "## RELATED COMPONENTS" in rendered
    assert "ReasoningEngine" in rendered


def test_query_engine_uses_canonical_fallback_for_component_terms(tmp_path: Path) -> None:
    """A missing semantic backend does not turn known engineering facts into an empty answer."""
    store = MemoryStore(str(tmp_path / "chronos.db"))
    try:
        memory = _memory()
        store.save_memory(memory)
        engine = object.__new__(QueryEngine)
        engine.memory_store = store

        retrieved = engine._lexical_fallback("reasoning", limit=8)

        assert retrieved == [memory]
    finally:
        store.close()


def test_query_engine_includes_commit_metadata_and_diff_evidence(tmp_path: Path) -> None:
    """Git-backed memories expose direct commit metadata and a bounded patch excerpt."""
    project = tmp_path / "project"
    project.mkdir()
    subprocess.run(["git", "init"], cwd=project, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Chronos Test"], cwd=project, check=True)
    subprocess.run(["git", "config", "user.email", "test@chronos.local"], cwd=project, check=True)
    source = project / "module.py"
    source.write_text("def preserve_context():\n    return True\n")
    subprocess.run(["git", "add", "module.py"], cwd=project, check=True)
    subprocess.run(["git", "commit", "-m", "feat: preserve context evidence"], cwd=project, check=True, capture_output=True)
    commit_hash = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=project, check=True, capture_output=True, text=True
    ).stdout.strip()

    memory = EngineeringMemory(
        type=MemoryType.DECISION,
        statement="Context evidence includes bounded commit diffs.",
        confidence_score=0.9,
        evidence=Evidence(
            commit_hash=commit_hash,
            files_affected=["module.py"],
            source_type="commit",
        ),
    )
    engine = object.__new__(QueryEngine)
    engine.workspace_path = project

    evidence = engine._git_evidence([memory], ["module.py"])

    assert evidence[0].commit_hash == commit_hash
    assert evidence[0].message == "feat: preserve context evidence"
    assert "preserve_context" in evidence[0].diff_excerpt


def test_explain_filters_generic_file_history_before_rendering() -> None:
    """File-history fallback must not reintroduce excluded change-log memories."""
    durable = _memory()
    generic = durable.model_copy(
        update={"id": "generic", "statement": "Modified reasoning.py"}
    )

    class FakeQueryEngine:
        def retrieve_relevant_memories(self, query: str):
            return [
                durable.model_copy(
                    update={"id": "semantic", "statement": "Documentation was updated"}
                )
            ]

        def explain_file(self, file_path: str):
            return [generic, durable]

        def retrieve_supporting_evidence(self, *args):
            return SupportingEvidence()

    result = ContextEngine(FakeQueryEngine()).generate_context(
        ContextRequest(
            operation="explain",
            active_files=["chronos/core/reasoning.py"],
            prompt="explain reasoning",
        )
    )

    assert result.memories == [durable]
