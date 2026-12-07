"""Reusable retrieval helpers for Chronos query orchestration."""

from __future__ import annotations

import logging
from pathlib import Path
import re
from threading import Event, Thread

from git import Repo
from git.exc import BadName, InvalidGitRepositoryError, NoSuchPathError

from chronos.core.evidence.models import EngineeringActivity
from chronos.memory.models import EngineeringMemory, is_durable_engineering_statement

logger = logging.getLogger(__name__)

_SOURCE_EXTENSIONS = {".py", ".js", ".ts", ".tsx", ".go", ".java", ".rs"}
_IGNORED_SOURCE_DIRECTORIES = {
    ".chronos",
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "node_modules",
    "venv",
}
_CHROMA_QUERY_TIMEOUT_SECONDS = 5
_MAX_ACTIVITY_EVIDENCE = 5
_MAX_SOURCE_EVIDENCE = 2
_MAX_GIT_EVIDENCE = 2
_MAX_SOURCE_EXCERPT_CHARS = 700
_MAX_GIT_DIFF_CHARS = 1_200


class RetrievalServices:
    """Host reusable helpers for query-time evidence retrieval."""

    def __init__(self, workspace_path: Path, collection: object, memory_store: object) -> None:
        self.workspace_path = workspace_path
        self.collection = collection
        self.memory_store = memory_store

    def query_chroma(self, query: str, limit: int) -> dict[str, object]:
        """Run a Chroma query without allowing backend failures to block the CLI."""
        result: dict[str, object] = {}
        failure: list[Exception] = []
        completed = Event()

        def perform_query() -> None:
            try:
                result.update(self.collection.query(query_texts=[query], n_results=limit))
            except Exception as exc:  # Chroma may wrap backend/provider failures.
                failure.append(exc)
            finally:
                completed.set()

        thread = Thread(target=perform_query, daemon=True)
        thread.start()
        if not completed.wait(_CHROMA_QUERY_TIMEOUT_SECONDS):
            raise TimeoutError("semantic embedding query exceeded the local timeout")
        if failure:
            raise RuntimeError(str(failure[0])) from failure[0]
        return result

    def lexical_fallback(self, query: str, limit: int) -> list[EngineeringMemory]:
        """Use canonical SQLite facts when semantic infrastructure is unavailable."""
        query_terms = set(re.findall(r"[a-z0-9]+", query.lower().replace("_", " ")))
        if not query_terms or limit <= 0:
            return []

        scored = []
        for memory in self.memory_store.get_retrievable_memories():
            if not is_durable_engineering_statement(memory.statement):
                continue
            haystack = " ".join([memory.statement, *memory.evidence.files_affected]).lower().replace("_", " ")
            score = sum(term in haystack for term in query_terms)
            if score:
                scored.append((score, memory.confidence_score, memory))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [memory for _, _, memory in scored[:limit]]

    def source_evidence(self, file_paths: list[str], query: str, workspace_path: Path | None = None) -> list[dict]:
        """Read bounded source excerpts and related components."""
        root = workspace_path or self.workspace_path
        candidates = self._unique_paths([*self.query_matched_source_paths(query, root), *file_paths])
        evidence: list[dict] = []
        for relative_path in candidates:
            if len(evidence) >= _MAX_SOURCE_EVIDENCE:
                break
            source_path = (root / relative_path).resolve()
            if not self._is_safe_source_path(source_path, root):
                continue
            try:
                text = source_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            evidence.append(
                {
                    "file_path": source_path.relative_to(root).as_posix(),
                    "symbols": self.declared_symbols(text),
                    "related_components": self.related_components(text),
                    "snippet": self.relevant_excerpt(text, query),
                }
            )
        return evidence

    def git_evidence(self, memories: list[EngineeringMemory], file_paths: list[str]) -> list[dict]:
        """Retrieve a few real commits that directly touch relevant files."""
        try:
            repository = Repo(self.workspace_path)
        except (InvalidGitRepositoryError, NoSuchPathError):
            return []
        commits = []
        seen: set[str] = set()
        for memory in memories:
            try:
                commit = repository.commit(memory.evidence.commit_hash)
            except (BadName, ValueError):
                continue
            if commit.hexsha not in seen:
                commits.append(commit)
                seen.add(commit.hexsha)
        if len(commits) < _MAX_GIT_EVIDENCE and file_paths:
            wanted = set(file_paths)
            for commit in repository.iter_commits(max_count=30):
                touched = set(commit.stats.files)
                if commit.hexsha not in seen and wanted.intersection(touched):
                    commits.append(commit)
                    seen.add(commit.hexsha)
                if len(commits) >= _MAX_GIT_EVIDENCE:
                    break
        return [self.git_evidence_from_commit(repository, commit) for commit in commits[:_MAX_GIT_EVIDENCE]]

    def activities_for_memories(self, memory_ids: list[str]) -> list[EngineeringActivity]:
        activities = [
            activity
            for activity in self.memory_store.get_activities_for_memory_ids(memory_ids)
            if is_durable_engineering_statement(activity.summary)
        ]
        return activities[:_MAX_ACTIVITY_EVIDENCE]

    def activities_for_files(self, file_paths: list[str]) -> list[EngineeringActivity]:
        if not file_paths:
            return []
        activities = []
        for activity in self.memory_store.get_activities_by_files(file_paths):
            if is_durable_engineering_statement(activity.summary):
                activities.append(activity)
        return activities[:_MAX_ACTIVITY_EVIDENCE]

    @staticmethod
    def _unique_paths(paths: list[str]) -> list[str]:
        return list(dict.fromkeys(path.replace("\\", "/") for path in paths if path))

    @staticmethod
    def _is_safe_source_path(path: Path, workspace_path: Path) -> bool:
        try:
            resolved_path = path.resolve()
            resolved_workspace = workspace_path.resolve()
            rel = resolved_path.relative_to(resolved_workspace)
        except (ValueError, RuntimeError, OSError):
            return False
        if any(part.lower() in _IGNORED_SOURCE_DIRECTORIES for part in resolved_path.parts):
            return False
        if any(part.startswith(".") for part in rel.parts):
            return False
        return resolved_path.is_file() and resolved_path.suffix.lower() in _SOURCE_EXTENSIONS

    @staticmethod
    def query_matched_source_paths(query: str, workspace_path: Path) -> list[str]:
        query_terms = {
            term for term in re.findall(r"[a-z0-9]+", query.lower().replace("_", " "))
            if len(term) >= 3
        }
        if not query_terms or not workspace_path.is_dir():
            return []
        matches: list[tuple[int, str]] = []
        for path in workspace_path.rglob("*"):
            if not RetrievalServices._is_safe_source_path(path, workspace_path):
                continue
            relative = path.resolve().relative_to(workspace_path.resolve()).as_posix()
            normalized = relative.lower().replace("_", " ").replace("/", " ")
            score = sum(term in normalized for term in query_terms)
            if score:
                matches.append((score, relative))
        matches.sort(key=lambda item: (-item[0], item[1]))
        return [path for _, path in matches[:3]]

    @staticmethod
    def declared_symbols(text: str) -> list[str]:
        return list(
            dict.fromkeys(
                re.findall(
                    r"^\s*(?:async\s+def|def|class|function|interface|type)\s+([A-Za-z_]\w*)",
                    text,
                    flags=re.MULTILINE,
                )
            )
        )[:12]

    @staticmethod
    def related_components(text: str) -> list[str]:
        modules = re.findall(
            r"^\s*(?:from|import)\s+(chronos(?:\.[A-Za-z_]\w*)+)",
            text,
            flags=re.MULTILINE,
        )
        return list(dict.fromkeys(module.replace(".", "/") for module in modules))[:8]

    @staticmethod
    def relevant_excerpt(text: str, query: str) -> str:
        terms = re.findall(r"[a-z0-9]+", query.lower().replace("_", " "))
        lowered = text.lower().replace("_", " ")
        positions = [lowered.find(term) for term in terms if len(term) >= 3 and lowered.find(term) >= 0]
        start = max(min(positions) - 500, 0) if positions else 0
        excerpt = text[start : start + _MAX_SOURCE_EXCERPT_CHARS]
        return excerpt + (
            "\n[Source excerpt truncated.]"
            if start + _MAX_SOURCE_EXCERPT_CHARS < len(text)
            else ""
        )

    @staticmethod
    def git_evidence_from_commit(repository: Repo, commit: object) -> dict:
        files = list(commit.stats.files)[:12]
        try:
            diff = repository.git.show(
                "--format=", "--no-ext-diff", "--unified=2", commit.hexsha, "--", *files
            )
        except Exception:
            diff = ""
        if len(diff) > _MAX_GIT_DIFF_CHARS:
            diff = diff[:_MAX_GIT_DIFF_CHARS] + "\n[Git diff excerpt truncated.]"
        return {
            "commit_hash": commit.hexsha,
            "message": commit.message.strip(),
            "author": str(commit.author),
            "date": commit.committed_datetime.isoformat(),
            "files_affected": files,
            "diff_excerpt": diff,
        }
