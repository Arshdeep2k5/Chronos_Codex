"""Operation-aware selection from ranked engineering memories."""

from __future__ import annotations

from typing import TYPE_CHECKING

from chronos.memory.models import EngineeringMemory, MemoryType

if TYPE_CHECKING:
    from chronos.core.context_engine import ContextRequest


class ContextBuilder:
    """Select a compact operation-specific subset of ranked memories."""

    _PRIORITIES = {
        "edit": {MemoryType.CONSTRAINT, MemoryType.FAILURE},
        "explain": {MemoryType.DECISION, MemoryType.PATTERN},
        "summarize": {MemoryType.PATTERN, MemoryType.DECISION},
    }

    @classmethod
    def select(
        cls, memories: list[EngineeringMemory], request: ContextRequest
    ) -> list[EngineeringMemory]:
        priorities = cls._PRIORITIES.get(request.operation, set())
        prioritized = [memory for memory in memories if memory.type in priorities]
        remaining = [memory for memory in memories if memory.type not in priorities]
        return (prioritized + remaining)[:8]
