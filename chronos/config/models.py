"""Pydantic models and configuration schemas for Chronos."""

from __future__ import annotations

from pathlib import Path
from typing import Literal
from pydantic import BaseModel, Field

SUPPORTED_PROVIDERS: tuple[str, ...] = ("gemini", "groq", "openai", "mock")

DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-1.5-pro",
    "groq": "llama-3.3-70b-versatile",
    "openai": "gpt-4o",
    "mock": "mock-extractor",
}

RECOMMENDED_MODELS: dict[str, list[str]] = {
    "gemini": [
        "gemini-1.5-pro",
        "gemini-2.5-pro",
        "gemini-2.0-flash",
        "gemini-1.5-flash",
    ],
    "groq": [
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
        "mixtral-8x7b-32768",
    ],
    "openai": [
        "gpt-4o",
        "gpt-4o-mini",
        "o1-mini",
        "o3-mini",
    ],
    "mock": [
        "mock-extractor",
        "mock",
    ],
}


class ProviderSettings(BaseModel):
    """Configuration settings for a single LLM provider."""

    model: str
    api_key: str | None = None


class TelemetrySettings(BaseModel):
    """Configuration settings for telemetry and context reporting."""

    enabled: bool = True
    show_context: bool = False
    verbose: bool = False


class ChronosConfigFile(BaseModel):
    """File structure persisted in ~/.chronos/config.json or <repo>/.chronos/config.json."""

    version: int = 1
    active_provider: str | None = None
    providers: dict[str, ProviderSettings] = Field(default_factory=dict)
    telemetry: TelemetrySettings = Field(default_factory=TelemetrySettings)


class ResolvedConfig(BaseModel):
    """Effective merged configuration resolved across all 5 evaluation tiers.

    Includes source origin tracking for every resolved attribute.
    """

    active_provider: str
    active_model: str
    active_api_key: str | None = None
    providers: dict[str, ProviderSettings]
    telemetry: TelemetrySettings
    global_config_path: Path
    local_config_path: Path | None = None
    source_origins: dict[str, str] = Field(default_factory=dict)
