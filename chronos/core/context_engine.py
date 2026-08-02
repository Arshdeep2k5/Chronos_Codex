"""Structured request and result contracts for Chronos context generation."""

from __future__ import annotations

from pydantic import BaseModel, Field

from chronos.core.context_builder import ContextBuilder
from chronos.core.query import QueryEngine, SupportingEvidence
from chronos.core.ranker import ContextRanker
from chronos.memory.models import EngineeringMemory, is_durable_engineering_statement


class ContextRequest(BaseModel):
    """Describe the developer operation for which historical context is needed."""

    task: str | None = None
    active_files: list[str] = Field(default_factory=list)
    changed_files: list[str] = Field(default_factory=list)
    operation: str = "edit"
    prompt: str | None = None


class ContextResult(BaseModel):
    """Return selected canonical memories and their grounded supporting evidence."""

    memories: list[EngineeringMemory]
    evidence: SupportingEvidence = Field(default_factory=SupportingEvidence)
    warnings: list[str] = Field(default_factory=list)


class ContextEngine:
    """Compose existing retrieval, ranking, and selection into structured context."""

    def __init__(self, query_engine: QueryEngine) -> None:
        self.query_engine = query_engine

    def generate_context(self, request: ContextRequest) -> ContextResult:
        """Retrieve and select memory objects without rendering them.

        Keeping this result structured lets CLI and future MCP callers choose
        their own presentation without changing retrieval behavior.
        """
        memories = self.query_engine.retrieve_relevant_memories(request.prompt or "")
        if request.operation == "explain":
            file_memories = []
            for file_path in request.active_files:
                file_memories.extend(
                    memory
                    for memory in self.query_engine.explain_file(file_path)
                    if is_durable_engineering_statement(memory.statement)
                )
            if file_memories:
                memories = file_memories
            memories = list({memory.id: memory for memory in memories}.values())
        ranked = ContextRanker.score_and_sort(memories, request)
        selected = ContextBuilder.select(ranked, request)
        evidence = self.query_engine.retrieve_supporting_evidence(
            selected,
            request.prompt or "",
            request.active_files,
            request.changed_files,
        )
        warnings = []
        if not selected and not evidence.source_evidence and not evidence.git_evidence:
            warnings.append("No relevant engineering memories were found.")
        return ContextResult(memories=selected, evidence=evidence, warnings=warnings)
