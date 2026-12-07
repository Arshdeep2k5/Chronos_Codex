"""Telemetry data models and product instrumentation adapters for Chronos."""

from __future__ import annotations

import re
from typing import Any
from chromadb.telemetry.product import ProductTelemetryClient, ProductTelemetryEvent
from overrides import override
from pydantic import BaseModel, Field, model_validator


class NoOpProductTelemetry(ProductTelemetryClient):
    """Disable optional Chroma product telemetry for Chronos's local-first CLI."""

    @override
    def capture(self, event: ProductTelemetryEvent) -> None:
        """Accept Chroma events without emitting network calls or console errors."""
        del event


class TokenUsage(BaseModel):
    """Token consumption metrics for an LLM interaction."""

    prompt_tokens: int = Field(default=0, ge=0, description="Tokens in the prompt/input")
    completion_tokens: int = Field(default=0, ge=0, description="Tokens in the generated completion")
    total_tokens: int = Field(default=0, ge=0, description="Total tokens consumed")

    @model_validator(mode="before")
    @classmethod
    def compute_total_tokens(cls, data: Any) -> Any:
        if isinstance(data, dict):
            total = data.get("total_tokens")
            if total is None:
                try:
                    prompt = int(data.get("prompt_tokens", 0) or 0)
                    completion = int(data.get("completion_tokens", 0) or 0)
                    data["total_tokens"] = prompt + completion
                except (ValueError, TypeError):
                    pass
        return data


class ContextTelemetry(BaseModel):
    """Metrics tracking volume of retrieved evidence supplied in the context."""

    retrieved_memories: int = Field(default=0, ge=0, description="Count of retrieved EngineeringMemory items")
    files_count: int = Field(default=0, ge=0, description="Count of distinct files referenced in context")
    git_diffs_count: int = Field(default=0, ge=0, description="Count of git diff patches supplied")


class ExecutionTelemetry(BaseModel):
    """Complete execution telemetry container for an LLM request."""

    provider: str = Field(default="unknown", description="Active LLM provider identifier ('gemini', 'groq', 'openai', 'mock')")
    model: str = Field(default="unknown", description="Active LLM model identifier")
    tokens: TokenUsage = Field(default_factory=TokenUsage, description="Token consumption metrics")
    context: ContextTelemetry = Field(default_factory=ContextTelemetry, description="Context evidence volume metrics")
    latency_seconds: float = Field(default=0.0, ge=0.0, description="End-to-end request latency in seconds")


class LLMResponse(str):
    """A string subclass representing answer text with attached execution telemetry.

    Acts as a standard immutable Python string for all display, slicing, formatting,
    and Rich panels, while exposing `.telemetry` for diagnostic reporting.
    """

    telemetry: ExecutionTelemetry

    def __new__(
        cls,
        content: str,
        telemetry: ExecutionTelemetry | None = None,
    ) -> LLMResponse:
        instance = super().__new__(cls, content)
        if telemetry is None:
            telemetry = ExecutionTelemetry(
                provider="unknown",
                model="unknown",
                tokens=TokenUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
                context=ContextTelemetry(),
                latency_seconds=0.0,
            )
        instance.telemetry = telemetry
        return instance

    def __repr__(self) -> str:
        return f"LLMResponse({super().__repr__()}, telemetry={self.telemetry!r})"


def parse_context_telemetry(context: str) -> ContextTelemetry:
    """Parse context metrics from rendered Markdown context."""
    if not context or not isinstance(context, str):
        return ContextTelemetry()

    memory_count = 0
    in_memory_section = False
    in_source_section = False
    files: set[str] = set()

    for line in context.splitlines():
        if re.match(r"^##\s+(DECISION|CONSTRAINT|FAILURE|PATTERN)", line, re.I):
            in_memory_section = True
            in_source_section = False
        elif line.startswith("## SOURCE EVIDENCE"):
            in_memory_section = False
            in_source_section = True
        elif line.startswith("## "):
            in_memory_section = False
            in_source_section = False
        elif in_memory_section and line.strip().startswith("- "):
            memory_count += 1
        elif in_source_section:
            match = re.match(r"^###\s+`([^`]+)`", line)
            if match:
                files.add(match.group(1))

    # Also catch any ### `file.ext` if section header wasn't exact
    if not files:
        for f in re.findall(r"### `([^`]+\.[a-zA-Z0-9]+)`", context):
            files.add(f)

    diff_count = len(re.findall(r"```+diff", context))

    return ContextTelemetry(
        retrieved_memories=memory_count,
        files_count=len(files),
        git_diffs_count=diff_count,
    )
