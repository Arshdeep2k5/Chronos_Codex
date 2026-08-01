"""Evidence Consistency Model for activity confidence calibration."""

from __future__ import annotations

from collections.abc import Iterable

from chronos.core.evidence.models import EvidenceItem, EvidenceKind


class ConsistencyEngine:
    """Calculate deterministic confidence from evidence agreement or conflict."""

    @staticmethod
    def calculate_confidence(
        activity_payload: dict, evidence_items: list[EvidenceItem]
    ) -> float:
        """Return ECM confidence according to provenance and corroborating evidence."""
        provenance = activity_payload.get("provenance")
        if provenance == "INFERRED_INTENT":
            return 0.45
        if provenance != "ACTIVE_CAPTURE":
            return 0.45

        declared_paths = ConsistencyEngine._declared_paths(
            activity_payload, evidence_items
        )
        modified_paths = {
            path
            for item in evidence_items
            if item.kind == EvidenceKind.FILE_MODIFICATION
            for path in ConsistencyEngine._paths_from_payload(item.payload)
        }
        has_passing_test = any(
            item.kind == EvidenceKind.TEST_RESULT
            and ConsistencyEngine._test_passed(item.payload)
            for item in evidence_items
        )

        if declared_paths.intersection(modified_paths) and has_passing_test:
            return 0.95
        return 0.25

    @staticmethod
    def _declared_paths(
        activity_payload: dict, evidence_items: list[EvidenceItem]
    ) -> set[str]:
        """Read file declarations from activity and explicit-report payloads."""
        explanations = [
            item
            for item in evidence_items
            if item.kind == EvidenceKind.EXPLICIT_EXPLANATION
        ]
        if explanations:
            return {
                path
                for item in explanations
                for path in ConsistencyEngine._paths_from_payload(item.payload)
            }
        return ConsistencyEngine._paths_from_payload(activity_payload)

    @staticmethod
    def _paths_from_payload(payload: dict) -> set[str]:
        """Normalize common single- and multi-file payload fields into a set."""
        paths: set[str] = set()
        for key in ("path", "file_path"):
            value = payload.get(key)
            if isinstance(value, str) and value:
                paths.add(value)
        for key in ("files_affected", "file_paths", "paths"):
            value = payload.get(key)
            if isinstance(value, Iterable) and not isinstance(value, (str, bytes)):
                paths.update(path for path in value if isinstance(path, str) and path)
        return paths

    @staticmethod
    def _test_passed(payload: dict) -> bool:
        """Recognize conventional passing-test signals from normalized payloads."""
        if payload.get("passed") is True or payload.get("success") is True:
            return True
        if payload.get("exit_code") == 0:
            return True
        return str(payload.get("status", "")).lower() in {"passed", "pass", "success"}
