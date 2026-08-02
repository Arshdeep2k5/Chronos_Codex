"""Derive durable engineering memories from synthesized activities."""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING

from pydantic import ValidationError

from chronos.core.evidence.models import EngineeringActivity
from chronos.core.llm.provider import LLMProvider
from chronos.memory.models import EngineeringMemory, Evidence, MemoryType
from chronos.memory.schema import MemoryStore

if TYPE_CHECKING:
    from chronos.core.query import QueryEngine

logger = logging.getLogger(__name__)

_ACTIVITY_MEMORY_PROMPT = """You are an engineering historian. Given a
synthesized engineering activity, extract only durable decisions, constraints,
failures, or patterns. Return exactly JSON in this form:
{"memories": [{"type": "decision|constraint|failure|pattern", "statement": "...", "confidence_score": 0.0}]}
Return {"memories": []} if no durable engineering memory is present."""


class ReasoningEngine:
    """Use an LLM to convert an activity into relationally linked memories."""

    def __init__(
        self,
        db_store: MemoryStore,
        llm_provider: LLMProvider,
        query_engine: "QueryEngine | None" = None,
    ) -> None:
        self.db_store = db_store
        self.llm_provider = llm_provider
        self.query_engine = query_engine

    def derive_memories_from_activity(
        self, activity: EngineeringActivity
    ) -> list[EngineeringMemory]:
        """Classify an activity and persist every valid derived memory."""
        content = (
            f"Activity summary:\n{activity.summary}\n\n"
            f"Intent and reasoning:\n{activity.intent_reasoning}\n\n"
            f"Files affected:\n{', '.join(activity.files_affected)}"
        )
        try:
            payload = json.loads(self.llm_provider.extract_memories(_ACTIVITY_MEMORY_PROMPT, content))
        except json.JSONDecodeError:
            logger.warning("Activity %s produced invalid memory JSON", activity.id)
            return []

        raw_memories = payload.get("memories") if isinstance(payload, dict) else None
        if not isinstance(raw_memories, list):
            logger.warning("Activity %s produced no valid memories array", activity.id)
            return []

        derived: list[EngineeringMemory] = []
        for raw_memory in raw_memories:
            try:
                if not isinstance(raw_memory, dict):
                    raise ValueError("memory must be an object")
                memory = EngineeringMemory(
                    type=MemoryType(raw_memory["type"]),
                    statement=raw_memory["statement"],
                    confidence_score=raw_memory["confidence_score"],
                    evidence=Evidence(
                        commit_hash=activity.id,
                        files_affected=activity.files_affected,
                        source_type="activity",
                    ),
                )
            except (KeyError, TypeError, ValueError, ValidationError) as exc:
                logger.warning("Skipping malformed memory for activity %s: %s", activity.id, exc)
                continue

            self.db_store.save_memory(memory)
            self.db_store.link_activity_memory(activity.id, memory.id)
            derived.append(memory)

        if derived and self.query_engine is not None:
            self.query_engine.index_memories(derived)
        return derived
