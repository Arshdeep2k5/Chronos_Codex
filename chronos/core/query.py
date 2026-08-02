"""Hybrid SQLite and ChromaDB retrieval for Chronos engineering memories."""

from __future__ import annotations

import os
from pathlib import Path

import chromadb

from chronos.core.llm.provider import LLMProvider
from chronos.memory.models import ConfidenceState, EngineeringMemory
from chronos.memory.schema import MemoryStore
from chronos.utils.prompts import ANSWER_PROMPT


class QueryEngine:
    """Persist, retrieve, and synthesize answers from engineering memories."""

    def __init__(self, db_path: str, chroma_path: str, llm_provider: LLMProvider) -> None:
        """Initialize local relational and vector stores."""
        Path(chroma_path).expanduser().mkdir(parents=True, exist_ok=True)
        self.memory_store = MemoryStore(db_path)
        self.chroma_client = chromadb.PersistentClient(path=chroma_path)
        self.collection = self.chroma_client.get_or_create_collection(
            name="chronos_memories"
        )
        self.llm_provider = llm_provider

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
        results = self.collection.query(query_texts=[query], n_results=result_limit)
        result_ids = results.get("ids", [[]])
        memory_ids = result_ids[0] if result_ids else []

        return [
            memory
            for memory_id in memory_ids
            if (memory := self.memory_store.get_memory(memory_id)) is not None
            and memory.status != ConfidenceState.IGNORED
            and memory.confidence_score >= 0.5
        ]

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
