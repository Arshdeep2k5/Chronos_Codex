"""Tests for project detection and the installed Chronos CLI metadata."""

from __future__ import annotations

from pathlib import Path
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


def test_detect_project_rejects_non_git_directory(tmp_path: Path) -> None:
    """A clear error should be raised for a non-repository workspace."""
    with pytest.raises(ValueError, match="Git repository"):
        _detect_project(str(tmp_path))


def test_pyproject_exposes_chronos_console_script() -> None:
    """Editable installation should publish the expected terminal command."""
    project_root = Path(__file__).resolve().parents[1]
    with (project_root / "pyproject.toml").open("rb") as project_file:
        metadata = tomllib.load(project_file)

    assert metadata["project"]["scripts"]["chronos"] == "chronos.cli:main"
