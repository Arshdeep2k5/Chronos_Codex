"""Lightweight in-memory ranking for already retrieved Chronos memories."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING

from chronos.memory.models import EngineeringMemory

if TYPE_CHECKING:
    from chronos.core.context_engine import ContextRequest


class ContextRanker:
    """Preserve semantic retrieval order while applying local relevance boosts."""

    @staticmethod
    def score_and_sort(
        memories: list[EngineeringMemory], request: ContextRequest
    ) -> list[EngineeringMemory]:
        active_paths = set(request.active_files) | set(request.changed_files)
        now = datetime.now(timezone.utc)

        def score(entry: tuple[int, EngineeringMemory]) -> float:
            index, memory = entry
            semantic = len(memories) - index
            path_boost = 2.0 if active_paths.intersection(memory.evidence.files_affected) else 0.0
            confidence_boost = memory.confidence_score
            timestamp = getattr(memory.evidence, "timestamp", None)
            recency_boost = 0.0
            if isinstance(timestamp, datetime):
                age_days = max((now - timestamp).total_seconds() / 86400, 0)
                recency_boost = 1.0 / (1.0 + age_days)
            return semantic + path_boost + confidence_boost + recency_boost

        return [memory for _, memory in sorted(enumerate(memories), key=score, reverse=True)]
