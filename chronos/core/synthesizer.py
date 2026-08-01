"""Synthesize buffered evidence into activities and durable memory."""

from __future__ import annotations

import json
import logging

from chronos.core.evidence.base import EvidenceBuffer
from chronos.core.evidence.models import EngineeringActivity, EvidenceItem, EvidenceKind
from chronos.core.llm.provider import LLMProvider
from chronos.core.reasoning import ReasoningEngine
from chronos.memory.schema import MemoryStore

logger = logging.getLogger(__name__)
_SIGNIFICANT_FILE_BATCH_SIZE = 3
_SYNTHESIS_PROMPT = """You synthesize raw developer-work evidence into one
engineering activity. Return exactly JSON: {"summary": "...", "intent_reasoning": "..."}.
Both fields must be concise, factual, and based only on supplied evidence."""


class ActivitySynthesizer:
    """Turn meaningful evidence batches into stored activities and memories."""

    def __init__(
        self,
        buffer: EvidenceBuffer,
        db_store: MemoryStore,
        llm_provider: LLMProvider,
        reasoning_engine: ReasoningEngine,
    ) -> None:
        self.buffer = buffer
        self.db_store = db_store
        self.llm_provider = llm_provider
        self.reasoning_engine = reasoning_engine

    def should_synthesize(self) -> bool:
        """Return whether buffered evidence forms a meaningful activity boundary."""
        items = self.buffer.get_buffered_items()
        if any(item.kind == EvidenceKind.EXPLICIT_EXPLANATION for item in items):
            return True
        if any(item.kind == EvidenceKind.GIT_COMMIT for item in items):
            return True
        modified_paths = {
            str(item.payload.get("path", ""))
            for item in items
            if item.kind == EvidenceKind.FILE_MODIFICATION and item.payload.get("path")
        }
        return len(modified_paths) >= _SIGNIFICANT_FILE_BATCH_SIZE

    def synthesize_activity(self) -> EngineeringActivity | None:
        """Persist and reason over one eligible buffer snapshot, if available."""
        if not self.should_synthesize():
            return None

        items = self.buffer.get_buffered_items()
        if not items:
            return None
        normalized_payloads = [item.model_dump(mode="json") for item in items]
        try:
            response = self.llm_provider.extract_memories(
                _SYNTHESIS_PROMPT, json.dumps(normalized_payloads)
            )
            result = json.loads(response)
            summary = result["summary"]
            intent_reasoning = result["intent_reasoning"]
            if not isinstance(summary, str) or not isinstance(intent_reasoning, str):
                raise ValueError("summary and intent_reasoning must be strings")
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            logger.warning("Unable to synthesize evidence activity: %s", exc)
            return None

        activity = EngineeringActivity(
            session_id=self._session_id(items),
            summary=summary,
            intent_reasoning=intent_reasoning,
            provenance=(
                "EXPLICIT_AGENT_REPORT"
                if any(item.kind == EvidenceKind.EXPLICIT_EXPLANATION for item in items)
                else "INFERRED_ARCHAEOLOGY"
            ),
            evidence_ids=[item.id for item in items],
            files_affected=sorted(
                {
                    str(item.payload["path"])
                    for item in items
                    if isinstance(item.payload.get("path"), str)
                }
            ),
        )
        self.db_store.save_activity(activity)
        self.reasoning_engine.derive_memories_from_activity(activity)
        self.buffer.clear_items(activity.evidence_ids)
        return activity

    @staticmethod
    def _session_id(items: list[EvidenceItem]) -> str:
        """Use collector-provided session metadata when present, else default."""
        for item in items:
            session_id = item.payload.get("session_id")
            if isinstance(session_id, str) and session_id:
                return session_id
        return "default_session"
