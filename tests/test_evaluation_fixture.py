"""Small evaluation-style fixture for Chronos retrieval quality."""

from __future__ import annotations

from pathlib import Path
import subprocess

from chronos.core.query import QueryEngine
from chronos.core.llm.mock import MockProvider
from chronos.memory.models import EngineeringMemory, Evidence, MemoryType


def _setup_repo(tmp_path: Path) -> Path:
    project = tmp_path / "project"
    project.mkdir()
    subprocess.run(["git", "init"], cwd=project, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Chronos Test"], cwd=project, check=True)
    subprocess.run(["git", "config", "user.email", "test@chronos.local"], cwd=project, check=True)
    (project / "payments.py").write_text("def use_sqlite():\n    return True\n")
    subprocess.run(["git", "add", "payments.py"], cwd=project, check=True)
    subprocess.run(["git", "commit", "-m", "feat: use sqlite for local storage"], cwd=project, check=True, capture_output=True)
    return project


def test_retrieval_fixture_surfaces_sqlite_storage_memory(tmp_path: Path) -> None:
    """A curated storage-history scenario should retrieve the local-storage decision."""
    project = _setup_repo(tmp_path)
    memory = EngineeringMemory(
        type=MemoryType.DECISION,
        statement="SQLite is the canonical local storage layer because Chronos must run without a database server.",
        confidence_score=0.95,
        evidence=Evidence(
            commit_hash=subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=project, check=True, capture_output=True, text=True
            ).stdout.strip(),
            files_affected=["payments.py"],
            source_type="commit",
        ),
    )
    engine = QueryEngine(str(project / ".chronos" / "chronos.db"), str(project / ".chronos" / "chroma_store"), MockProvider())
    try:
        engine.index_memories([memory])
        retrieved = engine.retrieve_relevant_memories("Why is SQLite used for storage?", limit=3)
    finally:
        engine.close()

    assert retrieved
    assert retrieved[0].statement == memory.statement
