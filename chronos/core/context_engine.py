"""Structured request and result contracts for Chronos context generation."""

from __future__ import annotations

from pydantic import BaseModel, Field

from chronos.core.context_builder import ContextBuilder
from chronos.core.query import QueryEngine
from chronos.core.ranker import ContextRanker
from chronos.memory.models import EngineeringMemory


class ContextRequest(BaseModel):
    """Describe the developer operation for which historical context is needed."""

    task: str | None = None
    active_files: list[str] = Field(default_factory=list)
    changed_files: list[str] = Field(default_factory=list)
    operation: str = "edit"
    prompt: str | None = None


class ContextResult(BaseModel):
    """Return selected memory objects and non-fatal context-generation warnings."""

    memories: list[EngineeringMemory]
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
        ranked = ContextRanker.score_and_sort(memories, request)
        selected = ContextBuilder.select(ranked, request)
        warnings = []
        if not selected:
            warnings.append("No relevant engineering memories were found.")
        return ContextResult(memories=selected, warnings=warnings)
