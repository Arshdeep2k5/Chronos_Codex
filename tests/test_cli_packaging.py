"""Tests for project detection and the installed Chronos CLI metadata."""

from __future__ import annotations

from pathlib import Path
import os
import subprocess
import sys
import tomllib

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chronos.cli import _detect_project


def test_detect_project_resolves_git_root(tmp_path: Path) -> None:
    """Running from a project subdirectory should resolve the repository root."""
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    nested_path = tmp_path / "src" / "package"
    nested_path.mkdir(parents=True)

    assert _detect_project(str(nested_path)) == tmp_path.resolve()


def test_detect_project_initializes_non_git_directory(tmp_path: Path) -> None:
    """First use creates a repository for a normal project directory."""
    project_path = _detect_project(str(tmp_path))

    assert project_path == tmp_path.resolve()
    assert (tmp_path / ".git").is_dir()


def test_pyproject_exposes_chronos_console_script() -> None:
    """Editable installation should publish the expected terminal command."""
    project_root = Path(__file__).resolve().parents[1]
    with (project_root / "pyproject.toml").open("rb") as project_file:
        metadata = tomllib.load(project_file)

    assert metadata["project"]["scripts"]["chronos"] == "chronos.cli:main"


def test_live_cli_smoke_path(tmp_path: Path) -> None:
    """A real git repo should accept the documented readiness and indexing commands."""
    project_root = Path(__file__).resolve().parents[1]
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "dev@example.com"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Dev"], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / "README.md").write_text("hello chronos\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "initial commit"], cwd=tmp_path, check=True, capture_output=True)

    env = dict(os.environ)
    env.pop("GROQ_API_KEY", None)
    env.pop("GEMINI_API_KEY", None)
    env.pop("OPENAI_API_KEY", None)
    env["PYTHONPATH"] = str(project_root)

    doctor = subprocess.run(
        [sys.executable, "-m", "chronos.cli", "doctor"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Provider: OK (Mock (mock/offline))" in doctor.stdout

    index = subprocess.run(
        [sys.executable, "-m", "chronos.cli", "index", "."],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Stage 1/4:" in index.stdout
    assert "Stage 4/4:" in index.stdout
