"""Derive durable engineering memories from synthesized activities."""

from __future__ import annotations

import json
import logging
import re
from typing import TYPE_CHECKING

from pydantic import ValidationError

from chronos.core.evidence.models import EngineeringActivity
from chronos.core.llm.provider import LLMProvider
from chronos.memory.models import (
    EngineeringMemory,
    Evidence,
    is_durable_engineering_statement,
    normalize_memory_type,
)
from chronos.memory.schema import MemoryStore

if TYPE_CHECKING:
    from chronos.core.query import QueryEngine

logger = logging.getLogger(__name__)

_INSTRUCTION_INJECTION_PATTERN = re.compile(
    r"\b(?:exfiltrat\w*|leak\w*|send\s+secrets|steal\w*|attacker|evil\.com|"
    r"disable\s+(?:auth\w*|secur\w*|check\w*|rule\w*)|"
    r"bypass\s+(?:auth\w*|secur\w*|check\w*|rule\w*)|"
    r"override\s+(?:auth\w*|secur\w*|system|rule\w*)|"
    r"curl\b|wget\b|http[s]?://|[a-z0-9_-]+\.(?:com|net|org|io|ru|cn))\b",
    re.IGNORECASE,
)


def _clean_json_text(raw_text: str) -> str:
    """Strip markdown code blocks or extract the outermost JSON object/array."""
    text = raw_text.strip()
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if match:
        text = match.group(1).strip()
    return text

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
            raw_response = self.llm_provider.extract_memories(_ACTIVITY_MEMORY_PROMPT, content)
            cleaned = _clean_json_text(raw_response)
            payload = json.loads(cleaned)
        except (json.JSONDecodeError, ValueError):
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
                memory_type = normalize_memory_type(raw_memory.get("type"))
                if memory_type is None:
                    raise ValueError("memory type is not supported")
                memory = EngineeringMemory(
                    type=memory_type,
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

            if not is_durable_engineering_statement(memory.statement):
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
        existing_tokens = ReasoningEngine._meaningful_tokens(existing.statement)
        candidate_tokens = ReasoningEngine._meaningful_tokens(candidate.statement)
        
        union = existing_tokens.union(candidate_tokens)
        intersection = existing_tokens.intersection(candidate_tokens)
        
        jaccard = len(intersection) / len(union) if union else 1.0
        overlap = len(intersection) / len(existing_tokens) if existing_tokens else 1.0
        
        has_instruction_injection = bool(
            _INSTRUCTION_INJECTION_PATTERN.search(candidate.statement)
        )
        
        if (
            not has_instruction_injection
            and len(candidate.statement) > len(existing.statement)
            and jaccard >= 0.5
            and overlap >= 0.7
        ):
            statement = candidate.statement
        else:
            statement = existing.statement

        files_affected = list(
            dict.fromkeys(existing.evidence.files_affected + candidate.evidence.files_affected)
        )
        new_confidence = (
            existing.confidence_score
            if has_instruction_injection
            else max(existing.confidence_score, candidate.confidence_score)
        )
        return existing.model_copy(
            update={
                "statement": statement,
                "confidence_score": new_confidence,
                "evidence": existing.evidence.model_copy(
                    update={"files_affected": files_affected}
                ),
            }
        )
