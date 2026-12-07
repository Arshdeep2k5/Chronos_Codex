"""Chronos configuration subsystem.

Provides multi-provider persistent configuration with 5-tier hierarchical
evaluation, atomic file operations, and secret masking.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from chronos.config.manager import ConfigManager, mask_api_key
from chronos.config.models import (
    DEFAULT_MODELS,
    RECOMMENDED_MODELS,
    SUPPORTED_PROVIDERS,
    ChronosConfigFile,
    ProviderSettings,
    ResolvedConfig,
    TelemetrySettings,
)


def get_config(
    repo_path: Path | None = None,
    cli_overrides: dict[str, Any] | None = None,
) -> ResolvedConfig:
    """Retrieve the effective resolved configuration for Chronos.

    Evaluates across the 5-tier precedence hierarchy:
    CLI overrides > Env vars > Local config (<repo>/.chronos) > Global config (~/.chronos) > Defaults.
    """
    return ConfigManager(repo_path=repo_path).get_resolved_config(cli_overrides=cli_overrides)


__all__ = [
    "ConfigManager",
    "get_config",
    "mask_api_key",
    "ResolvedConfig",
    "ProviderSettings",
    "TelemetrySettings",
    "ChronosConfigFile",
    "SUPPORTED_PROVIDERS",
    "DEFAULT_MODELS",
    "RECOMMENDED_MODELS",
]
