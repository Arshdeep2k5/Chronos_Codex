"""Semantic and temporal boundary detection for buffered evidence."""

from __future__ import annotations

from datetime import timedelta

from .models import EvidenceItem, EvidenceKind


class ActivityBoundaryDetector:
    """Partition time-ordered evidence into coherent engineering task blocks."""

    def __init__(self, temporal_threshold_minutes: int = 30) -> None:
        if temporal_threshold_minutes < 0:
            raise ValueError("temporal_threshold_minutes must not be negative")
        self.temporal_threshold = timedelta(minutes=temporal_threshold_minutes)

    def detect_boundaries(
        self, items: list[EvidenceItem]
    ) -> list[list[EvidenceItem]]:
        """Group evidence, sealing blocks on hard semantic or temporal breaks.

        Explicit explanations and Git commits are included in the block they
        seal, because they describe or finalize that unit of work.
        """
        if not items:
            return []

        ordered_items = sorted(items, key=lambda item: item.timestamp)
        task_blocks: list[list[EvidenceItem]] = []
        current_block: list[EvidenceItem] = []
        previous_item: EvidenceItem | None = None

        for item in ordered_items:
            if (
                previous_item is not None
                and item.timestamp - previous_item.timestamp > self.temporal_threshold
                and current_block
            ):
                task_blocks.append(current_block)
                current_block = []

            current_block.append(item)
            if item.kind in {
                EvidenceKind.EXPLICIT_EXPLANATION,
                EvidenceKind.GIT_COMMIT,
            }:
                task_blocks.append(current_block)
                current_block = []
            previous_item = item

        if current_block:
            task_blocks.append(current_block)
        return task_blocks
