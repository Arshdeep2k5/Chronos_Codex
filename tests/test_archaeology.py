"""Regression coverage for Git history mining edge cases."""

from __future__ import annotations

import subprocess

from chronos.core.archaeology import ArchaeologyEngine


def test_mine_commits_returns_empty_for_unborn_head(tmp_path) -> None:
    """A freshly initialized repository has no HEAD commit to mine."""
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)

    assert ArchaeologyEngine(str(tmp_path)).mine_commits() == []


def test_archaeology_initializes_missing_repository(tmp_path) -> None:
    """The history engine also bootstraps Git when used directly."""
    assert ArchaeologyEngine(str(tmp_path)).mine_commits() == []
    assert (tmp_path / ".git").is_dir()
