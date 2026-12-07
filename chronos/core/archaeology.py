"""Git history mining utilities for building Chronos source context."""

from __future__ import annotations

from dataclasses import dataclass

import git


def ensure_repository(repo_path: str) -> git.Repo:
    """Open the nearest repository, initializing ``repo_path`` when needed."""
    try:
        return git.Repo(repo_path, search_parent_directories=True)
    except (git.exc.InvalidGitRepositoryError, git.exc.NoSuchPathError):
        try:
            return git.Repo.init(repo_path)
        except (git.exc.GitError, OSError) as exc:
            raise ValueError(f"Unable to initialize a Git repository at: {repo_path}") from exc


@dataclass(frozen=True, slots=True)
class RawCommitContext:
    """The Git metadata and file-level changes associated with one commit."""

    commit_hash: str
    message: str
    date: str
    author: str
    diffs: dict[str, str]


_MAX_DIFF_BYTES_PER_FILE = 100_000


class ArchaeologyEngine:
    """Extract commit-level context from a local Git repository."""

    def __init__(self, repo_path: str) -> None:
        """Open the repository at ``repo_path``.

        Raises:
            ValueError: If ``repo_path`` is not within a valid Git repository.
        """
        self.repo = ensure_repository(repo_path)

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
        # A repository created with `git init` has an unborn HEAD until its
        # first commit. GitPython's default iter_commits() tries to resolve
        # that HEAD and raises instead of yielding an empty history.
        if not self.repo.head.is_valid():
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
                if len(patch) > _MAX_DIFF_BYTES_PER_FILE:
                    patch = patch[:_MAX_DIFF_BYTES_PER_FILE] + b"\n[Diff truncated due to size limit.]"
                diffs[file_path] = patch.decode("utf-8", errors="replace")
            else:
                patch_str = str(patch)
                if len(patch_str) > _MAX_DIFF_BYTES_PER_FILE:
                    patch_str = patch_str[:_MAX_DIFF_BYTES_PER_FILE] + "\n[Diff truncated due to size limit.]"
                diffs[file_path] = patch_str

        return diffs
