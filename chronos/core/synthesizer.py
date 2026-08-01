"""Synthesize buffered evidence into activities and durable memory."""

from __future__ import annotations

import json
import logging

from rich.console import Console

from chronos.core.evidence.base import EvidenceBuffer
from chronos.core.evidence.boundary import ActivityBoundaryDetector
from chronos.core.evidence.models import EngineeringActivity, EvidenceItem, EvidenceKind
from chronos.core.llm.consistency import ConsistencyEngine
from chronos.core.llm.provider import LLMProvider
from chronos.core.reasoning import ReasoningEngine
from chronos.memory.schema import MemoryStore

logger = logging.getLogger(__name__)
console = Console()
_SIGNIFICANT_FILE_BATCH_SIZE = 3
_SYNTHESIS_PROMPT = """You synthesize raw developer-work evidence into one
engineering activity. Return exactly JSON: {"summary": "...", "intent_reasoning": "..."}.
Both fields must be concise, factual, and based only on supplied evidence."""


class ActivitySynthesizer:
    """Turn meaningful evidence batches into stored activities and memories.

    Synthesis is deliberately semantic rather than timer-only: an explicit MCP
    explanation or a detected Git commit forms an immediate activity boundary,
    while a sufficiently broad batch of file modifications is treated as a
    coherent unit of work. This preserves high-signal engineering intent while
    avoiding a database record for every individual filesystem event.
    """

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
        return any(
            self._block_has_enough_evidence(block)
            for block in ActivityBoundaryDetector().detect_boundaries(
                self.buffer.get_buffered_items()
            )
        )

    @staticmethod
    def _block_has_enough_evidence(items: list[EvidenceItem]) -> bool:
        """Determine whether a task block has crossed a synthesis threshold."""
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
        """Synthesize every eligible semantic task block in the evidence buffer."""
        buffered_items = self.buffer.get_buffered_items()
        detector = ActivityBoundaryDetector()
        task_blocks = detector.detect_boundaries(buffered_items)
        last_activity: EngineeringActivity | None = None

        for items in task_blocks:
            if not self._block_has_enough_evidence(items):
                continue

            provenance = (
                "ACTIVE_CAPTURE"
                if any(item.kind == EvidenceKind.EXPLICIT_EXPLANATION for item in items)
                else "INFERRED_INTENT"
            )
            files_affected = sorted(
                {
                    str(item.payload["path"])
                    for item in items
                    if isinstance(item.payload.get("path"), str)
                }
            )
            manifest = self._build_manifest(items, provenance, files_affected)

            try:
                response = self.llm_provider.extract_memories(
                    _SYNTHESIS_PROMPT, json.dumps(manifest)
                )
                result = json.loads(response)
                summary = result["summary"]
                intent_reasoning = result["intent_reasoning"]
                if not isinstance(summary, str) or not isinstance(intent_reasoning, str):
                    raise ValueError("summary and intent_reasoning must be strings")
            except Exception as exc:
                console.print(
                    f"[bold red]Chronos synthesis provider error:[/bold red] {exc}"
                )
                logger.exception("Unable to synthesize evidence activity")
                continue

            activity_payload = {
                "provenance": provenance,
                "files_affected": files_affected,
                "summary": summary,
                "intent_reasoning": intent_reasoning,
            }
            confidence = ConsistencyEngine.calculate_confidence(activity_payload, items)
            activity = EngineeringActivity.model_construct(
                session_id=self._session_id(items),
                summary=summary,
                intent_reasoning=intent_reasoning,
                provenance=provenance,
                evidence_ids=[item.id for item in items],
                files_affected=files_affected,
            )
            self.db_store.save_activity(activity)
            self.reasoning_engine.derive_memories_from_activity(activity)
            self.buffer.clear_items(activity.evidence_ids)
            logger.info(
                "Synthesized activity %s with ECM confidence %.2f", activity.id, confidence
            )
            last_activity = activity

        return last_activity

    @staticmethod
    def _build_manifest(
        items: list[EvidenceItem], provenance: str, files_affected: list[str]
    ) -> dict[str, object]:
        """Compile a bounded Evidence Manifest suitable for an LLM request."""
        MAX_PAYLOAD_CHARS = 25000
        truncation_note = {
            "note": "Further evidence truncated to fit LLM context limits."
        }
        normalized_payloads: list[dict[str, object]] = []
        for item in items:
            normalized_item = item.model_dump(mode="json")
            candidate = {
                "provenance": provenance,
                "files_affected": files_affected,
                "evidence": normalized_payloads + [normalized_item],
            }
            if len(json.dumps(candidate)) > MAX_PAYLOAD_CHARS:
                while normalized_payloads and len(
                    json.dumps(
                        {
                            "provenance": provenance,
                            "files_affected": files_affected,
                            "evidence": normalized_payloads + [truncation_note],
                        }
                    )
                ) > MAX_PAYLOAD_CHARS:
                    normalized_payloads.pop()
                normalized_payloads.append(truncation_note)
                break
            normalized_payloads.append(normalized_item)
        return {
            "provenance": provenance,
            "files_affected": files_affected,
            "evidence": normalized_payloads,
        }

    @staticmethod
    def _session_id(items: list[EvidenceItem]) -> str:
        """Use collector-provided session metadata when present, else default."""
        for item in items:
            session_id = item.payload.get("session_id")
            if isinstance(session_id, str) and session_id:
                return session_id
        return "default_session"
