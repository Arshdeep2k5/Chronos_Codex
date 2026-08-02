"""Derive durable engineering memories from synthesized activities."""

from __future__ import annotations

import json
import logging
import re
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
synthesized engineering activity and its evidence, extract only durable
engineering knowledge: decisions, architectural constraints, invariants,
implementation rationale, important failures, and recurring patterns.

Each statement must explain a reusable engineering fact or the reason a design
exists. Prefer subject-verb-rationale statements such as "QueryEngine indexes
activity-derived memories into Chroma after SQLite persistence." Do not merely
repeat filenames, commit summaries, or event descriptions such as "Modified
query.py", "Updated README", "Files were updated", or "Refactored core
components" unless the evidence establishes a durable decision behind them.
When the evidence only shows a superficial file change, return no memory.

Return exactly JSON in this form:
{"memories": [{"type": "decision|constraint|failure|pattern", "statement": "...", "confidence_score": 0.0}]}
Return {"memories": []} if no durable engineering memory is present."""

_GENERIC_CHANGE_PATTERN = re.compile(
    r"^(?:modified|updated|changed|refactored|added|removed)\b|^files?\s+(?:were\s+)?(?:modified|updated|changed)\b",
    re.IGNORECASE,
)
_RATIONALE_PATTERN = re.compile(
    r"\b(?:because|to\s+(?:ensure|avoid|prevent|enforce|support|keep|make)|"
    r"requires?|ensures?|prevents?|enforces?|constraint|invariant|idempoten|"
    r"synchroni[sz]|after\s+sqlite)\b",
    re.IGNORECASE,
)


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

            if not self._is_durable_statement(memory.statement):
                logger.info("Skipping superficial memory for activity %s", activity.id)
                continue

            existing = self._find_overlapping_active_memory(memory)
            if existing is not None:
                memory = self._strengthen_existing_memory(existing, memory)

            self.db_store.save_memory(memory)
            self.db_store.link_activity_memory(activity.id, memory.id)
            if not any(existing_memory.id == memory.id for existing_memory in derived):
                derived.append(memory)

        if derived and self.query_engine is not None:
            self.query_engine.index_memories(derived)
        return derived

    @staticmethod
    def _is_durable_statement(statement: str) -> bool:
        """Reject filename-oriented change summaries without an engineering rationale."""
        normalized = " ".join(statement.split())
        return bool(normalized) and not (
            _GENERIC_CHANGE_PATTERN.search(normalized)
            and not _RATIONALE_PATTERN.search(normalized)
        )

    def _find_overlapping_active_memory(
        self, candidate: EngineeringMemory
    ) -> EngineeringMemory | None:
        """Find a substantially equivalent active memory in the canonical store."""
        candidate_tokens = self._meaningful_tokens(candidate.statement)
        if not candidate_tokens:
            return None
        for existing in self.db_store.get_active_memories():
            existing_tokens = self._meaningful_tokens(existing.statement)
            if not existing_tokens:
                continue
            overlap = len(candidate_tokens & existing_tokens) / min(
                len(candidate_tokens), len(existing_tokens)
            )
            if overlap >= 0.8:
                return existing
        return None

    @staticmethod
    def _meaningful_tokens(statement: str) -> set[str]:
        """Normalize statements for conservative duplicate detection."""
        stop_words = {"a", "an", "and", "after", "for", "in", "into", "is", "of", "the", "to"}
        return {
            token.lower()
            for token in re.findall(r"[A-Za-z][A-Za-z0-9_]+", statement)
            if token.lower() not in stop_words
        }

    @staticmethod
    def _strengthen_existing_memory(
        existing: EngineeringMemory, candidate: EngineeringMemory
    ) -> EngineeringMemory:
        """Retain one canonical memory while preserving stronger new wording/evidence."""
        statement = (
            candidate.statement
            if len(candidate.statement) > len(existing.statement)
            else existing.statement
        )
        files_affected = list(
            dict.fromkeys(existing.evidence.files_affected + candidate.evidence.files_affected)
        )
        return existing.model_copy(
            update={
                "statement": statement,
                "confidence_score": max(existing.confidence_score, candidate.confidence_score),
                "evidence": existing.evidence.model_copy(
                    update={"files_affected": files_affected}
                ),
            }
        )
