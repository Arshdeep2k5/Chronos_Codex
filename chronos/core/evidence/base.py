"""Evidence collector plugin contracts and thread-safe staging infrastructure.

``EvidenceCollector`` is the extension point for plugins that observe developer
work from sources such as filesystem changes, MCP reports, commands, or Git.
Collectors normalize those observations into ``EvidenceItem`` instances and
publish them to ``EvidenceBuffer``. The buffer protects this handoff with a
lock so asynchronous collectors and the activity synthesizer can operate
without losing or corrupting evidence.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from threading import Lock

from .models import EvidenceItem


class EvidenceCollector(ABC):
    """A lifecycle-managed source of normalized evidence items."""

    @abstractmethod
    def start(self) -> None:
        """Begin collecting evidence."""

    @abstractmethod
    def stop(self) -> None:
        """Stop collecting evidence and release collector resources."""


class EvidenceBuffer:
    """Thread-safe in-memory staging area for evidence awaiting synthesis."""

    # Collectors and synthesizers run on separate threads, so this buffer is
    # the synchronization boundary for in-memory evidence.

    DEFAULT_MAX_CAPACITY = 2_000

    def __init__(self, max_capacity: int = DEFAULT_MAX_CAPACITY) -> None:
        self.max_capacity = max_capacity
        self._items: list[EvidenceItem] = []
        self._lock = Lock()

    def add_item(self, item: EvidenceItem) -> None:
        """Append one normalized observation to the buffer with eviction at max capacity."""
        with self._lock:
            if len(self._items) >= self.max_capacity:
                self._items.pop(0)
            self._items.append(item)

    def get_buffered_items(self) -> list[EvidenceItem]:
        """Return a snapshot without removing items being collected concurrently."""
        with self._lock:
            return list(self._items)

    def clear_items(self, item_ids: list[str]) -> None:
        """Remove only successfully processed item IDs from the buffer."""
        processed_ids = set(item_ids)
        with self._lock:
            self._items = [item for item in self._items if item.id not in processed_ids]
