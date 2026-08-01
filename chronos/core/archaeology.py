"""Git history mining utilities for building Chronos source context."""

from __future__ import annotations

from dataclasses import dataclass

import git


@dataclass(frozen=True, slots=True)
class RawCommitContext:
    """The Git metadata and file-level changes associated with one commit."""

    commit_hash: str
    message: str
    date: str
    author: str
    diffs: dict[str, str]


class ArchaeologyEngine:
    """Extract commit-level context from a local Git repository."""

    def __init__(self, repo_path: str) -> None:
        """Open the repository at ``repo_path``.

        Raises:
            ValueError: If ``repo_path`` is not within a valid Git repository.
        """
        try:
            self.repo = git.Repo(repo_path, search_parent_directories=True)
        except git.exc.InvalidGitRepositoryError as exc:
            raise ValueError(f"Not a valid Git repository: {repo_path}") from exc

    def mine_commits(self, max_commits: int = 50) -> list[RawCommitContext]:
        """Return up to ``max_commits`` commits, newest first, with file diffs.

        A commit is compared with its first parent, which follows Git's normal
        mainline interpretation for merge commits. Root commits have no parent
        and therefore return an empty diff mapping.

        Args:
            max_commits: Maximum number of commits to inspect. A value of zero
                returns no contexts.

        Raises:
            ValueError: If ``max_commits`` is negative.
        """
        if max_commits < 0:
            raise ValueError("max_commits must be zero or greater")
        if max_commits == 0:
            return []

        contexts: list[RawCommitContext] = []
        for commit in self.repo.iter_commits(max_count=max_commits):
            diffs = self._file_diffs(commit)
            contexts.append(
                RawCommitContext(
                    commit_hash=commit.hexsha,
                    message=commit.message.strip(),
                    date=commit.committed_datetime.isoformat(),
                    author=str(commit.author),
                    diffs=diffs,
                )
            )

        return contexts

    @staticmethod
    def _file_diffs(commit: git.Commit) -> dict[str, str]:
        """Build a path-to-unified-diff mapping for a non-root commit."""
        if not commit.parents:
            return {}

        parent = commit.parents[0]
        diff_index = parent.diff(commit, create_patch=True, full_index=True)
        diffs: dict[str, str] = {}

        for diff in diff_index:
            # Added files only have b_path; deleted files only have a_path.
            file_path = diff.b_path or diff.a_path
            if file_path is None:
                continue

            patch = diff.diff
            if isinstance(patch, bytes):
                diffs[file_path] = patch.decode("utf-8", errors="replace")
            else:
                diffs[file_path] = str(patch)

        return diffs
