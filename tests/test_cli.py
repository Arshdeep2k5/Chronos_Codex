"""CLI regression coverage for stable Chronos command contracts."""

from __future__ import annotations

from typer.testing import CliRunner

from chronos.cli import app
from chronos.core.llm.mock import MockProvider


def test_index_accepts_optional_repository_path(monkeypatch) -> None:
    """The documented ``chronos index .`` form must remain a valid invocation."""
    observed_paths = []

    class FakeArchaeology:
        def __init__(self, repo_path: str) -> None:
            observed_paths.append(repo_path)

        def mine_commits(self):
            return []

    class FakeQueryEngine:
        llm_provider = MockProvider()

        def index_memories(self, memories) -> None:
            assert memories == []

        def close(self) -> None:
            return None

    monkeypatch.setattr("chronos.cli.ArchaeologyEngine", FakeArchaeology)
    monkeypatch.setattr("chronos.cli._build_query_engine", lambda provider, project_path=None: FakeQueryEngine())

    result = CliRunner().invoke(app, ["index", "."])

    assert result.exit_code == 0
    assert observed_paths == ["."]
