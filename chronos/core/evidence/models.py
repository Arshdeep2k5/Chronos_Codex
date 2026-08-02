"""Immutable data primitives for Chronos's Evidence Framework.

This module defines the normalized, append-only records that move through the
Evidence Framework. ``EvidenceItem`` captures a single low-level observation
from a collector, while ``EngineeringActivity`` preserves a synthesized unit of
work and its provenance. These models intentionally separate raw observations
from derived engineering memory so that later reasoning remains auditable.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field


def _utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class EvidenceKind(str, Enum):
    """The supported sources of low-level engineering evidence."""

    FILE_MODIFICATION = "FILE_MODIFICATION"
    EXPLICIT_EXPLANATION = "EXPLICIT_EXPLANATION"
    COMMAND_EXECUTION = "COMMAND_EXECUTION"
    TEST_RESULT = "TEST_RESULT"
    GIT_COMMIT = "GIT_COMMIT"


class EvidenceItem(BaseModel):
    """An immutable, normalized observation collected from developer work."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    collector_id: str
    kind: EvidenceKind
    payload: dict[str, Any]
    timestamp: datetime = Field(default_factory=_utc_now)


class EngineeringActivity(BaseModel):
    """A durable synthesis of one coherent unit of engineering work."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    session_id: str
    summary: str
    intent_reasoning: str
    provenance: Literal[
        "EXPLICIT_AGENT_REPORT",
        "INFERRED_ARCHAEOLOGY",
        "ACTIVE_CAPTURE",
        "INFERRED_INTENT",
    ]
    evidence_ids: list[str] = Field(default_factory=list)
    files_affected: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=_utc_now)
