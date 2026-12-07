"""CLI regression coverage for stable Chronos command contracts."""

from __future__ import annotations

import os
from pathlib import Path
import pytest

from typer.testing import CliRunner

from chronos.cli import app
from chronos.cli import _ensure_groq_api_key
from chronos.core.llm.mock import MockProvider


@pytest.fixture(autouse=True)
def clean_cli_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolate configuration files and environment for CLI regression tests."""
    global_dir = tmp_path / "global_chronos"
    global_dir.mkdir(parents=True, exist_ok=True)
    global_cfg = global_dir / "config.json"

    monkeypatch.setenv("CHRONOS_CONFIG_DIR", str(global_dir))
    monkeypatch.setenv("CHRONOS_GLOBAL_CONFIG_PATH", str(global_cfg))

    for env_var in (
        "CHRONOS_PROVIDER",
        "CHRONOS_MODEL",
        "GEMINI_API_KEY",
        "GROQ_API_KEY",
        "OPENAI_API_KEY",
        "GEMINI_MODEL",
        "GROQ_MODEL",
        "OPENAI_MODEL",
    ):
        monkeypatch.delenv(env_var, raising=False)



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


def test_index_passes_project_path_to_query_engine(monkeypatch, tmp_path) -> None:
    """index() must forward repo_path-derived project_path to _build_query_engine.

    Regression for the bug where memories were stored in the caller's .chronos
    directory instead of the target repository's .chronos directory.
    """
    captured_project_paths = []

    class FakeArchaeology:
        def __init__(self, repo_path: str) -> None:
            pass

        def mine_commits(self):
            from chronos.core.archaeology import RawCommitContext

            return [
                RawCommitContext(
                    commit_hash="abc123",
                    message="Fix storage path regression",
                    date="2026-08-11T00:00:00",
                    author="Dev <dev@example.com>",
                    diffs={"chronos/core/query.py": "+ fix"},
                )
            ]

    class FakeQueryEngine:
        llm_provider = MockProvider()

        def index_memories(self, memories) -> None:
            pass

        def close(self) -> None:
            return None

    def fake_build_engine(provider, project_path=None):
        captured_project_paths.append(project_path)
        return FakeQueryEngine()

    # A real temp git repo so _detect_project() can resolve it
    import subprocess
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)

    monkeypatch.setattr("chronos.cli.ArchaeologyEngine", FakeArchaeology)
    monkeypatch.setattr("chronos.cli._build_query_engine", fake_build_engine)

    result = CliRunner().invoke(app, ["index", str(tmp_path)])

    assert result.exit_code == 0
    assert captured_project_paths[0] is not None
    assert captured_project_paths[0].resolve() == tmp_path.resolve()


def test_index_succeeds_for_freshly_initialized_repository(monkeypatch, tmp_path) -> None:
    """A `git init` repository must index as an empty history, not crash."""
    import subprocess

    class FakeQueryEngine:
        llm_provider = MockProvider()

        def index_memories(self, memories) -> None:
            assert memories == []

        def close(self) -> None:
            return None

    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    monkeypatch.setattr("chronos.cli._build_query_engine", lambda provider, project_path=None: FakeQueryEngine())

    result = CliRunner().invoke(app, ["index", str(tmp_path)])

    assert result.exit_code == 0
    assert "Mining 0 commit(s)" in result.output


def test_init_bootstraps_git_and_chronos_storage(tmp_path) -> None:
    """The explicit init command prepares both repository and local storage."""
    result = CliRunner().invoke(app, ["init", str(tmp_path)])

    assert result.exit_code == 0
    assert (tmp_path / ".git").is_dir()
    assert (tmp_path / ".chronos").is_dir()


def test_run_prompts_for_groq_api_key_when_missing(monkeypatch) -> None:
    """Run mode should not silently fall back when no Groq key is configured."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr("chronos.cli.sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("chronos.cli.typer.prompt", lambda *args, **kwargs: "gsk_test_key")

    _ensure_groq_api_key()

    assert os.environ["GROQ_API_KEY"] == "gsk_test_key"
    monkeypatch.delenv("GROQ_API_KEY", raising=False)


def test_run_prompts_even_when_groq_key_is_already_set(monkeypatch) -> None:
    """Interactive run mode should re-confirm the key instead of reusing it silently."""
    monkeypatch.setenv("GROQ_API_KEY", "existing-key")
    monkeypatch.setattr("chronos.cli.sys.stdin.isatty", lambda: True)
    seen_defaults = []

    def fake_prompt(*args, **kwargs):
        seen_defaults.append(kwargs.get("default"))
        return "gsk_overridden_key"

    monkeypatch.setattr("chronos.cli.typer.prompt", fake_prompt)

    _ensure_groq_api_key()

    assert seen_defaults == ["existing-key"]
    assert os.environ["GROQ_API_KEY"] == "gsk_overridden_key"
    monkeypatch.delenv("GROQ_API_KEY", raising=False)


def test_mock_provider_filters_sentence_fragments() -> None:
    """MockProvider must not emit incomplete sentences as engineering memories."""
    import json
    from chronos.core.llm.mock import MockProvider

    provider = MockProvider()
    # Content that contains dangling conjunctions and colon-terminated labels
    content = (
        "Commit: abc\nAuthor: dev\nDate: 2026\n"
        "Commit message:\nDocument storage changes\n"
        "File diffs:\n"
        "+    Failure discovered:\n"
        "+    Cache-only storage caused reliability issues because\n"
        "+    Engineering tradeoff:\n"
        "+    Keep cache for reads but always use durable storage as source of truth.\n"
    )
    result = json.loads(provider.extract_memories("system", content))
    statements = [m["statement"] for m in result["memories"]]

    # Fragments must be excluded
    for stmt in statements:
        assert not stmt.strip().endswith(":"), f"Colon-terminated fragment leaked: {stmt!r}"
        assert not stmt.strip().endswith("because"), f"Dangling 'because' leaked: {stmt!r}"
        assert not stmt.strip().startswith("-"), f"Bullet fragment leaked: {stmt!r}"
        assert len(stmt.split()) >= 6, f"Too-short statement leaked: {stmt!r}"


def test_doctor_reports_readiness(monkeypatch, tmp_path) -> None:
    """doctor() should summarize repo, provider, daemon, and storage state."""
    import subprocess

    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    monkeypatch.chdir(tmp_path)
    for key in ("GROQ_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(key, raising=False)

    result = CliRunner().invoke(app, ["doctor"], catch_exceptions=False, env={})

    assert result.exit_code == 0
    assert "Chronos Doctor" in result.output
    assert "Repo:" in result.output
    assert "Provider:" in result.output
    assert "Daemon:" in result.output
    assert "mock/offline" in result.output


def test_diagnose_alias_matches_doctor(monkeypatch, tmp_path) -> None:
    """chronos diagnose must function as an alias to chronos doctor with identical output."""
    import subprocess

    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    monkeypatch.chdir(tmp_path)
    for key in ("GROQ_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(key, raising=False)

    doctor_res = CliRunner().invoke(app, ["doctor"], catch_exceptions=False, env={})
    diagnose_res = CliRunner().invoke(app, ["diagnose"], catch_exceptions=False, env={})

    assert doctor_res.exit_code == 0
    assert diagnose_res.exit_code == 0
    assert diagnose_res.output == doctor_res.output


def test_status_reports_provider_mode(monkeypatch, tmp_path) -> None:
    """status() should expose whether Chronos is using mock or real provider mode."""
    import subprocess

    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    monkeypatch.chdir(tmp_path)
    for key in ("GROQ_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(key, raising=False)

    result = CliRunner().invoke(app, ["status"], catch_exceptions=False, env={})

    assert result.exit_code == 0
    assert "Provider mode:" in result.output
    assert "mock/offline" in result.output


def test_help_includes_examples() -> None:
    """Top-level help should give users an immediate usage path."""
    result = CliRunner().invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "Examples:" in result.output
    assert "chronos index ." in result.output
    assert "chronos run --dry-run" in result.output
    assert "init" in result.output


def test_index_shows_useful_memory_preview(monkeypatch) -> None:
    """index() should show users an immediate, concrete memory preview."""
    from chronos.memory.models import EngineeringMemory, Evidence, MemoryType

    class FakeArchaeology:
        def __init__(self, repo_path: str) -> None:
            pass

        def mine_commits(self):
            from chronos.core.archaeology import RawCommitContext

            return [
                RawCommitContext(
                    commit_hash="abc123",
                    message="Document local storage",
                    date="2026-08-11T00:00:00",
                    author="Dev <dev@example.com>",
                    diffs={"chronos/core/query.py": "+ docs"},
                )
            ]

    class FakeQueryEngine:
        llm_provider = MockProvider()

        def index_memories(self, memories) -> None:
            pass

        def close(self) -> None:
            return None

    class FakeExtractor:
        def __init__(self, provider) -> None:
            pass

        def process_commit(self, commit):
            assert commit is not None
            return [
                EngineeringMemory(
                    type=MemoryType.DECISION,
                    statement="SQLite is the canonical local store.",
                    confidence_score=0.9,
                    evidence=Evidence(
                        commit_hash="abc",
                        files_affected=["chronos/core/query.py"],
                        source_type="commit",
                    ),
                )
            ]

    monkeypatch.setattr("chronos.cli.ArchaeologyEngine", FakeArchaeology)
    monkeypatch.setattr("chronos.cli.MemoryExtractor", FakeExtractor)
    monkeypatch.setattr("chronos.cli._build_query_engine", lambda provider, project_path=None: FakeQueryEngine())

    result = CliRunner().invoke(app, ["index", "."], catch_exceptions=False)

    assert result.exit_code == 0
    assert "Useful Memories" in result.output
    assert "SQLite is the canonical local store." in result.output
