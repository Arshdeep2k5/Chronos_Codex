"""Hybrid SQLite and ChromaDB retrieval for Chronos engineering memories."""

from __future__ import annotations

import os
from pathlib import Path
import re
import logging
from threading import Event, Thread

import chromadb
from chromadb.config import Settings
from git import Repo
from git.exc import BadName, InvalidGitRepositoryError, NoSuchPathError
from pydantic import BaseModel, Field

from chronos.core.evidence.models import EngineeringActivity
from chronos.core.llm.provider import LLMProvider
from chronos.memory.models import (
    ConfidenceState,
    EngineeringMemory,
    is_durable_engineering_statement,
)
from chronos.memory.schema import MemoryStore
from chronos.utils.prompts import ANSWER_PROMPT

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
logger = logging.getLogger(__name__)


class SourceEvidence(BaseModel):
    """A bounded code excerpt and symbols that directly support an answer."""

    file_path: str
    symbols: list[str] = Field(default_factory=list)
    related_components: list[str] = Field(default_factory=list)
    snippet: str


class GitEvidence(BaseModel):
    """Bounded commit metadata and diff evidence for an answer."""

    commit_hash: str
    message: str
    author: str
    date: str
    files_affected: list[str] = Field(default_factory=list)
    diff_excerpt: str = ""


class SupportingEvidence(BaseModel):
    """Non-canonical evidence retrieved alongside selected engineering memories."""

    activities: list[EngineeringActivity] = Field(default_factory=list)
    source_evidence: list[SourceEvidence] = Field(default_factory=list)
    git_evidence: list[GitEvidence] = Field(default_factory=list)
    relationships: list[str] = Field(default_factory=list)


class QueryEngine:
    """Persist, retrieve, and synthesize answers from engineering memories."""

    def __init__(self, db_path: str, chroma_path: str, llm_provider: LLMProvider) -> None:
        """Initialize local relational and vector stores."""
        Path(chroma_path).expanduser().mkdir(parents=True, exist_ok=True)
        self.memory_store = MemoryStore(db_path)
        self.chroma_client = chromadb.PersistentClient(
            path=chroma_path,
            settings=Settings(
                anonymized_telemetry=False,
                chroma_product_telemetry_impl="chronos.core.telemetry.NoOpProductTelemetry",
            ),
        )
        self.collection = self.chroma_client.get_or_create_collection(
            name="chronos_memories"
        )
        self.llm_provider = llm_provider
        self.workspace_path = self._workspace_from_db_path(db_path)

    def index_memories(self, memories: list[EngineeringMemory]) -> None:
        """Persist memories in SQLite and upsert matching semantic index entries.

        SQLite remains the canonical record; Chroma stores only retrieval aids.
        """
        if not memories:
            return

        for memory in memories:
            self.memory_store.save_memory(memory)

        self.collection.upsert(
            ids=[memory.id for memory in memories],
            documents=[memory.statement for memory in memories],
            metadatas=[
                {
                    "type": memory.type.value,
                    "status": memory.status.value,
                    "confidence_score": memory.confidence_score,
                }
                for memory in memories
            ],
        )

    def explain_file(self, file_path: str) -> list[EngineeringMemory]:
        """Return memories for a file path, falling back to its base name."""
        memories = self.memory_store.get_memories_by_file(file_path)
        if not memories:
            basename = os.path.basename(file_path)
            memories = self.memory_store.get_memories_by_file(basename)
        return memories

    def retrieve_relevant_memories(
        self, query: str, limit: int = 8
    ) -> list[EngineeringMemory]:
        """Return trusted memories ranked by Chroma's semantic relevance."""
        if limit <= 0 or self.collection.count() == 0:
            return []

        result_limit = min(limit, self.collection.count())
        try:
            results = self._query_chroma(query, result_limit)
        except (RuntimeError, TimeoutError) as exc:
            logger.warning("Chroma retrieval unavailable; using canonical SQLite fallback: %s", exc)
            return self._lexical_fallback(query, limit)
        result_ids = results.get("ids", [[]])
        memory_ids = result_ids[0] if result_ids else []

        memories = [
            memory
            for memory_id in memory_ids
            if (memory := self.memory_store.get_memory(memory_id)) is not None
            and memory.status != ConfidenceState.IGNORED
            and memory.confidence_score >= 0.5
            and is_durable_engineering_statement(memory.statement)
        ]
        return memories or self._lexical_fallback(query, limit)

    def retrieve_supporting_evidence(
        self,
        memories: list[EngineeringMemory],
        query: str,
        active_files: list[str] | None = None,
        changed_files: list[str] | None = None,
    ) -> SupportingEvidence:
        """Retrieve bounded activity, code, relationship, and Git support for memories."""
        memory_ids = [memory.id for memory in memories]
        activities = [
            activity
            for activity in self.memory_store.get_activities_for_memory_ids(memory_ids)
            if is_durable_engineering_statement(activity.summary)
        ]
        file_paths = self._unique_paths(
            [
                *(path for memory in memories for path in memory.evidence.files_affected),
                *(active_files or []),
                *(changed_files or []),
            ]
        )
        for activity in self.memory_store.get_activities_by_files(file_paths):
            if (
                is_durable_engineering_statement(activity.summary)
                and all(existing.id != activity.id for existing in activities)
            ):
                activities.append(activity)
        for activity in activities:
            file_paths = self._unique_paths([*file_paths, *activity.files_affected])

        source_evidence = self._source_evidence(file_paths, query)
        git_evidence = self._git_evidence(memories, file_paths)
        relationships = self._relationships(source_evidence)
        return SupportingEvidence(
            activities=activities[:_MAX_ACTIVITY_EVIDENCE],
            source_evidence=source_evidence,
            git_evidence=git_evidence,
            relationships=relationships,
        )

    def ask_question(self, question: str) -> str:
        """Answer a question using the five most relevant trusted memories."""
        memories = self.retrieve_relevant_memories(question, limit=5)
        context = self._format_context(memories)
        return self.llm_provider.answer_question(ANSWER_PROMPT, context, question)

    @staticmethod
    def _format_context(memories: list[EngineeringMemory]) -> str:
        """Create a readable, evidence-rich context block for the answering LLM."""
        if not memories:
            return "No relevant historical engineering memories were found."

        blocks = []
        for memory in memories:
            files = ", ".join(memory.evidence.files_affected) or "No file evidence"
            blocks.append(
                "\n".join(
                    (
                        f"Type: {memory.type.value}",
                        f"Statement: {memory.statement}",
                        f"Confidence: {memory.confidence_score:.2f} ({memory.status.value})",
                        f"Files: {files}",
                        f"Commit: {memory.evidence.commit_hash}",
                    )
                )
            )
        return "\n\n---\n\n".join(blocks)

    def close(self) -> None:
        """Release the relational database connection."""
        self.memory_store.close()

    def _query_chroma(self, query: str, limit: int) -> dict[str, object]:
        """Run a Chroma query without allowing an unavailable embedder to block the CLI."""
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

    def _lexical_fallback(self, query: str, limit: int) -> list[EngineeringMemory]:
        """Use canonical SQLite facts when semantic infrastructure is unavailable."""
        query_terms = set(re.findall(r"[a-z0-9]+", query.lower().replace("_", " ")))
        if not query_terms or limit <= 0:
            return []

        scored = []
        for memory in self.memory_store.get_retrievable_memories():
            if not is_durable_engineering_statement(memory.statement):
                continue
            haystack = " ".join(
                [memory.statement, *memory.evidence.files_affected]
            ).lower().replace("_", " ")
            score = sum(term in haystack for term in query_terms)
            if score:
                scored.append((score, memory.confidence_score, memory))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [memory for _, _, memory in scored[:limit]]

    @staticmethod
    def _workspace_from_db_path(db_path: str) -> Path:
        """Infer the project root from the conventional ``.chronos`` location."""
        database = Path(db_path).expanduser().resolve()
        return database.parent.parent if database.parent.name == ".chronos" else Path.cwd()

    @staticmethod
    def _unique_paths(paths: list[str]) -> list[str]:
        """Preserve valid relative paths once, in retrieval order."""
        return list(dict.fromkeys(path.replace("\\", "/") for path in paths if path))

    def _source_evidence(self, file_paths: list[str], query: str) -> list[SourceEvidence]:
        """Read small, relevant source excerpts without scanning entire file contents."""
        candidates = self._unique_paths(
            [*self._query_matched_source_paths(query), *file_paths]
        )
        evidence: list[SourceEvidence] = []
        for relative_path in candidates:
            if len(evidence) >= _MAX_SOURCE_EVIDENCE:
                break
            source_path = (self.workspace_path / relative_path).resolve()
            if not self._is_safe_source_path(source_path):
                continue
            try:
                text = source_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            evidence.append(
                SourceEvidence(
                    file_path=source_path.relative_to(self.workspace_path).as_posix(),
                    symbols=self._declared_symbols(text),
                    related_components=self._related_components(text),
                    snippet=self._relevant_excerpt(text, query),
                )
            )
        return evidence

    def _query_matched_source_paths(self, query: str) -> list[str]:
        """Find a few source paths whose names match a component-oriented question."""
        query_terms = {
            term for term in re.findall(r"[a-z0-9]+", query.lower().replace("_", " "))
            if len(term) >= 3
        }
        if not query_terms or not self.workspace_path.is_dir():
            return []
        matches: list[tuple[int, str]] = []
        for path in self.workspace_path.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in _SOURCE_EXTENSIONS:
                continue
            if any(part in _IGNORED_SOURCE_DIRECTORIES for part in path.parts):
                continue
            relative = path.relative_to(self.workspace_path).as_posix()
            normalized = relative.lower().replace("_", " ").replace("/", " ")
            score = sum(term in normalized for term in query_terms)
            if score:
                matches.append((score, relative))
        matches.sort(key=lambda item: (-item[0], item[1]))
        return [path for _, path in matches[:3]]

    def _is_safe_source_path(self, path: Path) -> bool:
        """Restrict code evidence to text source inside the detected workspace."""
        try:
            path.relative_to(self.workspace_path)
        except ValueError:
            return False
        return path.is_file() and path.suffix.lower() in _SOURCE_EXTENSIONS and not any(
            part in _IGNORED_SOURCE_DIRECTORIES for part in path.parts
        )

    @staticmethod
    def _declared_symbols(text: str) -> list[str]:
        """Return declared implementation symbols from a bounded source file."""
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
    def _related_components(text: str) -> list[str]:
        """Expose local Chronos imports as explicit component relationships."""
        modules = re.findall(
            r"^\s*(?:from|import)\s+(chronos(?:\.[A-Za-z_]\w*)+)",
            text,
            flags=re.MULTILINE,
        )
        return list(dict.fromkeys(module.replace(".", "/") for module in modules))[:8]

    @staticmethod
    def _relevant_excerpt(text: str, query: str) -> str:
        """Return a small source window around query terms, never a full file dump."""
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

    def _git_evidence(
        self, memories: list[EngineeringMemory], file_paths: list[str]
    ) -> list[GitEvidence]:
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
        return [
            self._git_evidence_from_commit(repository, commit)
            for commit in commits[:_MAX_GIT_EVIDENCE]
        ]

    @staticmethod
    def _git_evidence_from_commit(repository: Repo, commit: object) -> GitEvidence:
        """Convert one GitPython commit to bounded, directly attributable evidence."""
        files = list(commit.stats.files)[:12]
        try:
            diff = repository.git.show(
                "--format=", "--no-ext-diff", "--unified=2", commit.hexsha, "--", *files
            )
        except Exception:
            diff = ""
        if len(diff) > _MAX_GIT_DIFF_CHARS:
            diff = diff[:_MAX_GIT_DIFF_CHARS] + "\n[Git diff excerpt truncated.]"
        return GitEvidence(
            commit_hash=commit.hexsha,
            message=commit.message.strip(),
            author=str(commit.author),
            date=commit.committed_datetime.isoformat(),
            files_affected=files,
            diff_excerpt=diff,
        )

    @staticmethod
    def _relationships(source_evidence: list[SourceEvidence]) -> list[str]:
        """Render direct source-import edges as a lightweight relationship graph."""
        edges = []
        for source in source_evidence:
            for related in source.related_components:
                edges.append(f"{source.file_path} -> {related}")
        return list(dict.fromkeys(edges))[:12]
