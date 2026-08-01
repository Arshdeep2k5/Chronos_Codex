"""Pydantic models representing Chronos engineering memory."""

from __future__ import annotations

from enum import Enum
from typing import Self
from uuid import uuid4

from pydantic import BaseModel, Field, model_validator


class MemoryType(str, Enum):
    """The category of an extracted engineering memory."""

    DECISION = "decision"
    CONSTRAINT = "constraint"
    FAILURE = "failure"
    PATTERN = "pattern"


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
