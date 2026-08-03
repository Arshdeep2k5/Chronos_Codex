"""Pydantic models representing Chronos engineering memory."""

from __future__ import annotations

from enum import Enum
import re
from typing import Self
from uuid import uuid4

from pydantic import BaseModel, Field, model_validator

_GENERIC_CHANGE_PATTERN = re.compile(
    r"^(?:modified|modifications?|updated|changes?|refactor(?:ed|ing)?|added|removed|"
    r"new\s+test\s+cases?|update\s+of|multiple\s+file\s+modifications|"
    r"filesystem\s+modifications)\b|^files?\b.*\b(?:modified|updated|changed)\b"
    r"|^updated\b.*\b(?:to\s+reflect|information|and\s+documentation)\b",
    re.IGNORECASE,
)
_RATIONALE_PATTERN = re.compile(
    r"\b(?:because|must|to\s+(?:ensure|avoid|prevent|enforce|support|keep|make)|"
    r"requires?|ensures?|prevents?|enforces?|constraint|invariant|idempoten|"
    r"synchroni[sz]|after\s+sqlite)\b",
    re.IGNORECASE,
)


def is_durable_engineering_statement(statement: str) -> bool:
    """Return whether text expresses engineering knowledge rather than a change log."""
    normalized = " ".join(statement.split())
    return bool(normalized) and not (
        _GENERIC_CHANGE_PATTERN.search(normalized)
        and not _RATIONALE_PATTERN.search(normalized)
    )


class MemoryType(str, Enum):
    """The category of an extracted engineering memory."""

    DECISION = "decision"
    CONSTRAINT = "constraint"
    FAILURE = "failure"
    PATTERN = "pattern"


_MEMORY_TYPE_ALIASES = {
    "architectural decision": MemoryType.DECISION,
    "decision": MemoryType.DECISION,
    "design decision": MemoryType.DECISION,
    "implementation rationale": MemoryType.DECISION,
    "rationale": MemoryType.DECISION,
    "architectural constraint": MemoryType.CONSTRAINT,
    "constraint": MemoryType.CONSTRAINT,
    "bug": MemoryType.FAILURE,
    "bugfix": MemoryType.FAILURE,
    "failure": MemoryType.FAILURE,
    "design pattern": MemoryType.PATTERN,
    "pattern": MemoryType.PATTERN,
}


def normalize_memory_type(value: object) -> MemoryType | None:
    """Map known provider labels to a canonical memory type without guessing."""
    if isinstance(value, MemoryType):
        return value
    if not isinstance(value, str):
        return None
    normalized = " ".join(value.strip().lower().replace("_", " ").split())
    return _MEMORY_TYPE_ALIASES.get(normalized)


class ConfidenceState(str, Enum):
    """The trust state derived from a memory's confidence score."""

    ACTIVE = "ACTIVE"
    UNVERIFIED = "UNVERIFIED"
    IGNORED = "IGNORED"


class Evidence(BaseModel):
    """Source details that support an engineering memory."""

    commit_hash: str
    files_affected: list[str]
    source_type: str


class EngineeringMemory(BaseModel):
    """A durable, validated item of engineering knowledge."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    type: MemoryType
    statement: str
    confidence_score: float = Field(ge=0.0, le=1.0)
    status: ConfidenceState = ConfidenceState.UNVERIFIED
    related_memories: list[str] = Field(default_factory=list)
    evidence: Evidence

    @model_validator(mode="after")
    def derive_confidence_state(self) -> Self:
        """Keep status consistent with the configured confidence thresholds."""
        if self.confidence_score >= 0.8:
            self.status = ConfidenceState.ACTIVE
        elif self.confidence_score >= 0.5:
            self.status = ConfidenceState.UNVERIFIED
        else:
            self.status = ConfidenceState.IGNORED
        return self
