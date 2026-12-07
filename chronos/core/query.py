"""Hybrid SQLite and ChromaDB retrieval for Chronos engineering memories."""

from __future__ import annotations

import os
from pathlib import Path
import logging
import sqlite3

import chromadb
from chromadb.config import Settings
from pydantic import BaseModel, Field

from chronos.core.evidence.models import EngineeringActivity
from chronos.core.llm.provider import LLMProvider
from chronos.core.retrieval_services import RetrievalServices
from chronos.memory.models import ConfidenceState, EngineeringMemory
from chronos.memory.schema import MemoryStore
from chronos.utils.prompts import ANSWER_PROMPT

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


class _NullCollection:
    def count(self) -> int:
        return 0

    def query(self, query_texts: list[str], n_results: int) -> dict[str, object]:
        return {"ids": [[]]}


class _NullMemoryStore:
    def get_retrievable_memories(self) -> list[EngineeringMemory]:
        return []

    def get_activities_for_memory_ids(self, memory_ids: list[str]) -> list[EngineeringActivity]:
        return []

    def get_activities_by_files(self, file_paths: list[str]) -> list[EngineeringActivity]:
        return []

    def close(self) -> None:
        return None


class QueryEngine:
    """Persist, retrieve, and synthesize answers from engineering memories."""

    def __init__(self, db_path: str, chroma_path: str, llm_provider: LLMProvider) -> None:
        """Initialize local relational and vector stores."""
        self._storage_error: str | None = None
        try:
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
        except (OSError, sqlite3.DatabaseError, RuntimeError, ValueError) as exc:
            logger.warning("Chronos storage unavailable; using safe empty stores: %s", exc)
            self._storage_error = str(exc)
            self.memory_store = _NullMemoryStore()
            self.chroma_client = None
            self.collection = _NullCollection()
        self.llm_provider = llm_provider
        self.workspace_path = self._workspace_from_db_path(db_path)
        self._services = RetrievalServices(self.workspace_path, self.collection, self.memory_store)

    def index_memories(self, memories: list[EngineeringMemory]) -> None:
        """Persist memories in SQLite and upsert matching semantic index entries.

        SQLite remains the canonical record; Chroma stores only retrieval aids.
        """
        if not memories:
            return
        if self._storage_error:
            raise RuntimeError(f"Chronos storage is unavailable: {self._storage_error}")

        saved_ids: list[str] = []
        for memory in memories:
            self.memory_store.save_memory(memory)
            saved_ids.append(memory.id)

        try:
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
        except Exception as exc:
            logger.error("Chroma upsert failed; reconciling dual store: %s", exc)
            for mid in saved_ids:
                try:
                    if hasattr(self.memory_store, "_connection"):
                        self.memory_store._connection.execute(
                            "DELETE FROM evidence_files WHERE memory_id = ?", (mid,)
                        )
                        self.memory_store._connection.execute(
                            "DELETE FROM memories WHERE id = ?", (mid,)
                        )
                        self.memory_store._connection.commit()
                except Exception as rollback_exc:
                    logger.error("Failed to rollback memory %s: %s", mid, rollback_exc)
            raise RuntimeError(f"Failed to synchronize memories to vector store: {exc}") from exc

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
            results = self._retrieval_services().query_chroma(query, result_limit)
        except (RuntimeError, TimeoutError) as exc:
            logger.warning("Chroma retrieval unavailable; using canonical SQLite fallback: %s", exc)
            return self._retrieval_services().lexical_fallback(query, limit)
        result_ids = results.get("ids", [[]])
        memory_ids = result_ids[0] if result_ids else []

        memories = [
            memory
            for memory_id in memory_ids
            if (memory := self.memory_store.get_memory(memory_id)) is not None
            and memory.status != ConfidenceState.IGNORED
            and memory.confidence_score >= 0.5
        ]
        return memories or self._retrieval_services().lexical_fallback(query, limit)

    def retrieve_supporting_evidence(
        self,
        memories: list[EngineeringMemory],
        query: str,
        active_files: list[str] | None = None,
        changed_files: list[str] | None = None,
    ) -> SupportingEvidence:
        """Retrieve bounded activity, code, relationship, and Git support for memories."""
        services = self._retrieval_services()
        memory_ids = [memory.id for memory in memories]
        activities = services.activities_for_memories(memory_ids)
        file_paths = self._unique_paths(
            [
                *(path for memory in memories for path in memory.evidence.files_affected),
                *(active_files or []),
                *(changed_files or []),
            ]
        )
        for activity in services.activities_for_files(file_paths):
            if all(existing.id != activity.id for existing in activities):
                activities.append(activity)
        for activity in activities:
            file_paths = self._unique_paths([*file_paths, *activity.files_affected])

        source_evidence = self._source_evidence(file_paths, query)
        git_evidence = self._git_evidence(memories, file_paths)
        relationships = self._relationships(source_evidence)
        return SupportingEvidence(
            activities=activities[:5],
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
        """Release the relational database connection and vector store resources."""
        self.memory_store.close()
        if hasattr(self, "chroma_client") and self.chroma_client is not None:
            if hasattr(self.chroma_client, "_system") and hasattr(self.chroma_client._system, "stop"):
                try:
                    self.chroma_client._system.stop()
                except Exception:
                    pass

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
        services = self._retrieval_services()
        candidates = self._unique_paths(
            [
                *services.query_matched_source_paths(query, self.workspace_path),
                *file_paths,
            ]
        )
        evidence: list[SourceEvidence] = []
        for relative_path in candidates:
            if len(evidence) >= 2:
                break
            source_path = (self.workspace_path / relative_path).resolve()
            if not services._is_safe_source_path(source_path, self.workspace_path):
                continue
            try:
                text = source_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            evidence.append(
                SourceEvidence(
                    file_path=source_path.relative_to(self.workspace_path).as_posix(),
                    symbols=services.declared_symbols(text),
                    related_components=services.related_components(text),
                    snippet=services.relevant_excerpt(text, query),
                )
            )
        return evidence

    def _git_evidence(
        self, memories: list[EngineeringMemory], file_paths: list[str]
    ) -> list[GitEvidence]:
        """Retrieve a few real commits that directly touch relevant files."""
        return [GitEvidence(**data) for data in self._retrieval_services().git_evidence(memories, file_paths)]

    def _query_chroma(self, query: str, limit: int) -> dict[str, object]:
        return self._retrieval_services().query_chroma(query, limit)

    def _lexical_fallback(self, query: str, limit: int) -> list[EngineeringMemory]:
        return self._retrieval_services().lexical_fallback(query, limit)

    def _retrieval_services(self) -> RetrievalServices:
        services = getattr(self, "_services", None)
        if services is None:
            workspace_path = getattr(self, "workspace_path", Path.cwd())
            collection = getattr(self, "collection", _NullCollection())
            memory_store = getattr(self, "memory_store", _NullMemoryStore())
            services = RetrievalServices(workspace_path, collection, memory_store)
            self._services = services
        return services

    @staticmethod
    def _relationships(source_evidence: list[SourceEvidence]) -> list[str]:
        """Render direct source-import edges as a lightweight relationship graph."""
        edges = []
        for source in source_evidence:
            for related in source.related_components:
                edges.append(f"{source.file_path} -> {related}")
        return list(dict.fromkeys(edges))[:12]
