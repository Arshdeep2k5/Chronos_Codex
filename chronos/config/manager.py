"""Persistent configuration manager with 5-tier evaluation hierarchy and atomic file operations."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import random
import stat
import sys
import tempfile
import threading
import time
from typing import Any

from chronos.config.models import (
    DEFAULT_MODELS,
    SUPPORTED_PROVIDERS,
    ChronosConfigFile,
    ProviderSettings,
    ResolvedConfig,
    TelemetrySettings,
)

logger = logging.getLogger(__name__)

_CONFIG_FILE_LOCK = threading.RLock()


def _get_mask_char() -> str:
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    try:
        "•".encode(encoding)
        return "•"
    except (UnicodeEncodeError, LookupError):
        return "*"


def mask_api_key(key: str | None, mask_char: str | None = None) -> str:
    """Mask an API key preserving recognizable prefix and suffix characters while preventing entropy leaks.

    Examples:
        AIzaSyDummy12349z -> AIza••••••••9z (or AIza********9z in ASCII/CP437)
        gsk_123456783a4b -> gsk_••••••••3a4b
        sk-123456781a2b  -> sk-••••••••1a2b
        123456789        -> 12••••••••89  (short key protected)
        12345678         -> ••••••••      (<= 8 chars completely masked)
        None or empty    -> (not set)
    """
    if not key:
        return "(not set)"
    key = key.strip()
    if not key:
        return "(not set)"

    b = (mask_char or _get_mask_char()) * 8

    if len(key) <= 8:
        return b
    if len(key) <= 12:
        return f"{key[:2]}{b}{key[-2:]}"
    if key.startswith("gsk_"):
        return f"gsk_{b}{key[-4:]}"
    if key.startswith("sk-"):
        return f"sk-{b}{key[-4:]}"
    if key.startswith("AIza"):
        suffix = key[-2:] if len(key) >= 6 else key[-1:]
        return f"AIza{b}{suffix}"
    prefix = key[:4]
    suffix = key[-4:]
    return f"{prefix}{b}{suffix}"


class ConfigManager:
    """Manages persistent Chronos configuration across global, local, and environment scopes.

    Implements a 5-tier evaluation hierarchy:
    1. CLI argument overrides (highest priority)
    2. Environment variables (GEMINI_API_KEY, GROQ_API_KEY, OPENAI_API_KEY, CHRONOS_PROVIDER, etc.)
    3. Per-project local configuration (<repo>/.chronos/config.json)
    4. Global user configuration (~/.chronos/config.json)
    5. Built-in system defaults (lowest priority)
    """

    @staticmethod
    def _discover_repo_path(
        start_path: Path | None = None,
        repo_path: Path | None = None,
    ) -> Path | None:
        """Discover the repository root by checking explicit override or traversing upward.

        1. If explicit ``repo_path`` is provided, returns its resolved absolute Path.
        2. Traverses upward from ``start_path`` (or ``Path.cwd()``), checking for the
           existence of a ``.git`` directory or file in each ancestor.
        3. Fallback: Checks for an existing ``.chronos`` directory in ancestors (excluding
           the user's home directory to avoid conflating global configuration).
        4. Returns None if no repository root is discovered.
        """
        if repo_path is not None:
            return repo_path.resolve()

        cwd = (start_path or Path.cwd()).resolve()
        home = Path.home().resolve()
        try:
            real_home = Path(os.path.expanduser("~")).resolve()
        except Exception:
            real_home = home

        # Primary traversal: look for .git (directory or worktree file)
        for parent in [cwd, *cwd.parents]:
            if parent.resolve() in (home, real_home):
                continue
            if (parent / ".git").exists():
                return parent

        # Fallback traversal: look for .chronos project directory (excluding home directory)
        for parent in [cwd, *cwd.parents]:
            if parent.resolve() not in (home, real_home) and (parent / ".chronos").is_dir():
                return parent

        return None

    def __init__(
        self,
        repo_path: Path | None = None,
        global_config_path: Path | None = None,
        local_config_path: Path | None = None,
        cwd: Path | None = None,
    ) -> None:
        # 1. Resolve global config path
        if global_config_path is not None:
            self.global_config_path = global_config_path.resolve()
        elif os.environ.get("CHRONOS_GLOBAL_CONFIG_PATH"):
            self.global_config_path = Path(os.environ["CHRONOS_GLOBAL_CONFIG_PATH"]).resolve()
        elif os.environ.get("CHRONOS_CONFIG_DIR"):
            self.global_config_path = (
                Path(os.environ["CHRONOS_CONFIG_DIR"]).resolve() / "config.json"
            )
        else:
            self.global_config_path = (Path.home() / ".chronos" / "config.json").resolve()

        # 2. Discover repository root
        self.repo_path: Path | None = self._discover_repo_path(
            start_path=cwd, repo_path=repo_path
        )

        # 3. Resolve local repo config path
        if local_config_path is not None:
            self.local_config_path = local_config_path.resolve()
        elif os.environ.get("CHRONOS_LOCAL_CONFIG_PATH"):
            self.local_config_path = Path(os.environ["CHRONOS_LOCAL_CONFIG_PATH"]).resolve()
        elif self.repo_path is not None:
            self.local_config_path = self.repo_path / ".chronos" / "config.json"
        else:
            self.local_config_path = None

    def _atomic_write_json(self, file_path: Path, data: dict[str, Any]) -> None:
        """Write JSON atomically using a temporary file in the same directory."""
        with _CONFIG_FILE_LOCK:
            file_path.parent.mkdir(parents=True, exist_ok=True)
            content = json.dumps(data, indent=2) + "\n"

            tmp_path: Path | None = None
            committed = False
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    dir=file_path.parent,
                    prefix="config_",
                    suffix=".tmp",
                    delete=False,
                ) as tmp_file:
                    tmp_path = Path(tmp_file.name)
                    tmp_file.write(content)
                    tmp_file.flush()

                # Secure file permissions (0o600: read/write by owner only) on POSIX
                if hasattr(os, "chmod") and os.name != "nt":
                    try:
                        os.chmod(tmp_path, stat.S_IRUSR | stat.S_IWUSR)
                    except OSError:
                        pass

                max_retries = 20 if os.name == "nt" else 5
                for attempt in range(max_retries):
                    try:
                        tmp_path.replace(file_path)
                        committed = True
                        break
                    except (PermissionError, OSError):
                        if attempt == max_retries - 1 or os.name != "nt":
                            raise
                        time.sleep(random.uniform(0.01, 0.05 * min(attempt + 1, 5)))

                if hasattr(os, "chmod") and os.name != "nt":
                    try:
                        os.chmod(file_path, stat.S_IRUSR | stat.S_IWUSR)
                    except OSError:
                        pass
            finally:
                if not committed and tmp_path is not None and tmp_path.exists():
                    try:
                        tmp_path.unlink(missing_ok=True)
                    except OSError:
                        pass

    def load_file(self, path: Path | None) -> ChronosConfigFile:
        """Load and parse a ChronosConfigFile from disk, returning defaults on failure/missing."""
        if path is None or not path.exists():
            return ChronosConfigFile()
        with _CONFIG_FILE_LOCK:
            max_retries = 15 if os.name == "nt" else 5
            for attempt in range(max_retries):
                try:
                    content = path.read_text(encoding="utf-8").strip()
                    if not content:
                        return ChronosConfigFile()
                    data = json.loads(content)
                    return ChronosConfigFile.model_validate(data)
                except (PermissionError, OSError) as exc:
                    if attempt == max_retries - 1 or os.name != "nt":
                        logger.warning("Failed to load configuration file at %s: %s", path, exc)
                        return ChronosConfigFile()
                    time.sleep(random.uniform(0.01, 0.05 * min(attempt + 1, 5)))
                except Exception as exc:
                    logger.warning("Failed to load configuration file at %s: %s", path, exc)
                    return ChronosConfigFile()
            return ChronosConfigFile()

    def save_file(self, path: Path, config: ChronosConfigFile) -> None:
        """Atomically persist a ChronosConfigFile to disk."""
        with _CONFIG_FILE_LOCK:
            data = config.model_dump(mode="json")
            self._atomic_write_json(path, data)

    def _get_target_path(self, scope: str = "global") -> Path:
        """Resolve target configuration file path for the given scope ('global' or 'local')."""
        normalized_scope = scope.lower().strip()
        if normalized_scope == "local":
            if self.local_config_path is None:
                target_dir = (
                    self.repo_path
                    if self.repo_path is not None
                    else Path.cwd().resolve()
                )
                self.local_config_path = target_dir / ".chronos" / "config.json"
            return self.local_config_path
        elif normalized_scope == "global":
            return self.global_config_path
        else:
            raise ValueError(f"Invalid scope '{scope}'. Must be 'global' or 'local'.")

    def get_resolved_config(
        self, cli_overrides: dict[str, Any] | None = None
    ) -> ResolvedConfig:
        """Resolve configuration across all 5 evaluation tiers with origin tracking."""
        cli = cli_overrides or {}
        global_cfg = self.load_file(self.global_config_path)
        local_cfg = (
            self.load_file(self.local_config_path)
            if self.local_config_path and self.local_config_path.exists()
            else ChronosConfigFile()
        )

        source_origins: dict[str, str] = {}
        resolved_providers: dict[str, ProviderSettings] = {}

        cli_prov_raw = cli.get("provider") or cli.get("active_provider")
        cli_prov_clean = (
            str(cli_prov_raw).strip().lower()
            if cli_prov_raw is not None
            else None
        )

        # 1. Resolve Provider Settings (model & api_key per provider)
        for p in SUPPORTED_PROVIDERS:
            # a) API key resolution
            key_val: str | None = None
            key_origin = "default"

            # Tier 1: CLI override
            cli_key = cli.get(f"{p}_api_key") or (
                cli.get("api_key") if cli_prov_clean == p else None
            )
            if cli_key is not None and str(cli_key).strip():
                key_val = str(cli_key).strip()
                key_origin = "cli"
            # Tier 2: Environment variables
            elif os.environ.get(f"{p.upper()}_API_KEY"):
                key_val = os.environ[f"{p.upper()}_API_KEY"].strip()
                key_origin = "env"
            # Tier 3: Local repo configuration
            elif (
                p in local_cfg.providers
                and local_cfg.providers[p].api_key
                and local_cfg.providers[p].api_key.strip()
            ):
                key_val = local_cfg.providers[p].api_key.strip()
                key_origin = "local"
            # Tier 4: Global user configuration
            elif (
                p in global_cfg.providers
                and global_cfg.providers[p].api_key
                and global_cfg.providers[p].api_key.strip()
            ):
                key_val = global_cfg.providers[p].api_key.strip()
                key_origin = "global"

            # b) Model resolution
            model_val = DEFAULT_MODELS.get(p, "default-model")
            model_origin = "default"

            # Tier 1: CLI override
            cli_model = cli.get(f"{p}_model") or (
                cli.get("model") if cli_prov_clean == p else None
            )
            if cli_model is not None and str(cli_model).strip():
                model_val = str(cli_model).strip()
                model_origin = "cli"
            # Tier 2: Environment variable for this provider
            elif os.environ.get(f"{p.upper()}_MODEL"):
                model_val = os.environ[f"{p.upper()}_MODEL"].strip()
                model_origin = "env"
            # Tier 3: Local repo configuration
            elif p in local_cfg.providers and local_cfg.providers[p].model:
                model_val = local_cfg.providers[p].model.strip()
                model_origin = "local"
            # Tier 4: Global user configuration
            elif p in global_cfg.providers and global_cfg.providers[p].model:
                model_val = global_cfg.providers[p].model.strip()
                model_origin = "global"

            resolved_providers[p] = ProviderSettings(model=model_val, api_key=key_val)
            source_origins[f"providers.{p}.api_key"] = key_origin
            source_origins[f"providers.{p}.model"] = model_origin

        # 2. Resolve Active Provider
        active_provider: str = "mock"
        active_provider_origin = "default"

        # Tier 1: CLI override
        if cli_prov_clean and cli_prov_clean in SUPPORTED_PROVIDERS:
            active_provider = cli_prov_clean
            active_provider_origin = "cli"
        # Tier 2: Environment variable CHRONOS_PROVIDER
        elif (
            os.environ.get("CHRONOS_PROVIDER")
            and os.environ["CHRONOS_PROVIDER"].lower().strip() in SUPPORTED_PROVIDERS
        ):
            active_provider = os.environ["CHRONOS_PROVIDER"].lower().strip()
            active_provider_origin = "env"
        # Tier 3: Local repo configuration
        elif (
            local_cfg.active_provider
            and local_cfg.active_provider.lower().strip() in SUPPORTED_PROVIDERS
        ):
            active_provider = local_cfg.active_provider.lower().strip()
            active_provider_origin = "local"
        # Tier 4: Global user configuration
        elif (
            global_cfg.active_provider
            and global_cfg.active_provider.lower().strip() in SUPPORTED_PROVIDERS
        ):
            active_provider = global_cfg.active_provider.lower().strip()
            active_provider_origin = "global"
        # Tier 5: Smart fallback based on available credentials
        else:
            providers_with_keys = [
                p for p in ("gemini", "groq", "openai") if resolved_providers[p].api_key
            ]
            if len(providers_with_keys) == 1:
                active_provider = providers_with_keys[0]
                active_provider_origin = source_origins.get(
                    f"providers.{active_provider}.api_key", "default"
                )
            elif len(providers_with_keys) > 1:
                # Prefer Gemini > Groq > OpenAI if multiple configured without active_provider
                active_provider = (
                    "gemini" if "gemini" in providers_with_keys else providers_with_keys[0]
                )
                active_provider_origin = "default"
            else:
                active_provider = "mock"
                active_provider_origin = "default"

        # Check if generic CHRONOS_MODEL env var or generic CLI model override applies to active provider
        cli_model_override = cli.get("active_model") or (
            cli.get("model") if not cli_prov_clean else None
        )
        if cli_model_override is not None and str(cli_model_override).strip():
            resolved_providers[active_provider].model = str(cli_model_override).strip()
            source_origins[f"providers.{active_provider}.model"] = "cli"
        elif (
            os.environ.get("CHRONOS_MODEL")
            and source_origins.get(f"providers.{active_provider}.model")
            not in ("cli", "env")
        ):
            resolved_providers[active_provider].model = os.environ["CHRONOS_MODEL"].strip()
            source_origins[f"providers.{active_provider}.model"] = "env"

        # Check if generic CLI api_key override applies to active provider
        cli_key_override = cli.get("active_api_key") or (
            cli.get("api_key") if not cli_prov_clean else None
        )
        if cli_key_override is not None and str(cli_key_override).strip():
            resolved_providers[active_provider].api_key = str(cli_key_override).strip()
            source_origins[f"providers.{active_provider}.api_key"] = "cli"

        source_origins["active_provider"] = active_provider_origin
        source_origins["active_model"] = source_origins.get(
            f"providers.{active_provider}.model", "default"
        )
        source_origins["active_api_key"] = source_origins.get(
            f"providers.{active_provider}.api_key", "default"
        )

        active_model = resolved_providers[active_provider].model
        active_api_key = resolved_providers[active_provider].api_key

        # 3. Resolve Telemetry Settings
        telemetry = TelemetrySettings(
            enabled=global_cfg.telemetry.enabled,
            show_context=global_cfg.telemetry.show_context,
            verbose=global_cfg.telemetry.verbose,
        )
        if local_cfg.telemetry != TelemetrySettings():
            telemetry.enabled = local_cfg.telemetry.enabled
            telemetry.show_context = local_cfg.telemetry.show_context
            telemetry.verbose = local_cfg.telemetry.verbose
        if "show_context" in cli:
            telemetry.show_context = bool(cli["show_context"])
        if "verbose" in cli:
            telemetry.verbose = bool(cli["verbose"])
        if "telemetry_enabled" in cli:
            telemetry.enabled = bool(cli["telemetry_enabled"])

        return ResolvedConfig(
            active_provider=active_provider,
            active_model=active_model,
            active_api_key=active_api_key,
            providers=resolved_providers,
            telemetry=telemetry,
            global_config_path=self.global_config_path,
            local_config_path=self.local_config_path,
            source_origins=source_origins,
        )

    def set_active_provider(self, provider: str, scope: str = "global") -> None:
        """Set the active LLM provider in the specified configuration scope."""
        prov = provider.lower().strip()
        if prov not in SUPPORTED_PROVIDERS:
            raise ValueError(
                f"Unsupported provider '{provider}'. Must be one of: {', '.join(SUPPORTED_PROVIDERS)}"
            )
        target_path = self._get_target_path(scope)
        cfg = self.load_file(target_path)
        cfg.active_provider = prov
        self.save_file(target_path, cfg)

    def set_model(self, provider: str, model: str, scope: str = "global") -> None:
        """Set the active model for a provider in the specified configuration scope."""
        prov = provider.lower().strip()
        if prov not in SUPPORTED_PROVIDERS:
            raise ValueError(
                f"Unsupported provider '{provider}'. Must be one of: {', '.join(SUPPORTED_PROVIDERS)}"
            )
        mod = model.strip()
        if not mod:
            raise ValueError("Model name cannot be empty.")
        target_path = self._get_target_path(scope)
        cfg = self.load_file(target_path)
        if prov not in cfg.providers:
            cfg.providers[prov] = ProviderSettings(model=mod)
        else:
            cfg.providers[prov].model = mod
        self.save_file(target_path, cfg)

    def set_api_key(self, provider: str, api_key: str, scope: str = "global") -> None:
        """Set the API key for a provider in the specified configuration scope."""
        prov = provider.lower().strip()
        if prov not in SUPPORTED_PROVIDERS:
            raise ValueError(
                f"Unsupported provider '{provider}'. Must be one of: {', '.join(SUPPORTED_PROVIDERS)}"
            )
        key = api_key.strip()
        if not key:
            raise ValueError("API key cannot be empty.")
        target_path = self._get_target_path(scope)
        cfg = self.load_file(target_path)
        default_model = DEFAULT_MODELS.get(prov, "default-model")
        if prov not in cfg.providers:
            cfg.providers[prov] = ProviderSettings(model=default_model, api_key=key)
        else:
            cfg.providers[prov].api_key = key
        self.save_file(target_path, cfg)

    def set_key(self, key_path: str, value: Any, scope: str = "global") -> None:
        """Set an arbitrary configuration value using dotted key path syntax."""
        kp = key_path.lower().strip()
        val_str = str(value).strip()

        if kp in ("provider", "active_provider", "active-provider"):
            self.set_active_provider(val_str, scope=scope)
        elif kp in ("model", "active_model", "active-model"):
            # Set model for current active provider
            current_active = self.get_resolved_config().active_provider
            self.set_model(current_active, val_str, scope=scope)
        elif kp in ("api_key", "api-key", "active_api_key", "active-api-key"):
            # Set API key for current active provider
            current_active = self.get_resolved_config().active_provider
            self.set_api_key(current_active, val_str, scope=scope)
        elif kp.startswith("model."):
            prov = kp.split(".", 1)[1]
            self.set_model(prov, val_str, scope=scope)
        elif kp.endswith(".model"):
            prov = kp.rsplit(".model", 1)[0]
            self.set_model(prov, val_str, scope=scope)
        elif kp.startswith("api_key.") or kp.startswith("api-key."):
            prov = kp.split(".", 1)[1]
            self.set_api_key(prov, val_str, scope=scope)
        elif kp.endswith(".api_key") or kp.endswith(".api-key"):
            prov = kp.split(".", 1)[0]
            self.set_api_key(prov, val_str, scope=scope)
        elif kp.startswith("telemetry."):
            field = kp.split(".", 1)[1]
            target_path = self._get_target_path(scope)
            cfg = self.load_file(target_path)
            if not hasattr(cfg.telemetry, field):
                raise ValueError(f"Unknown telemetry field '{field}'.")
            b_val = val_str.lower() in ("true", "1", "yes", "on")
            setattr(cfg.telemetry, field, b_val)
            self.save_file(target_path, cfg)
        else:
            raise ValueError(f"Unknown configuration key '{key_path}'.")

    def get_key(self, key_path: str) -> tuple[Any, str]:
        """Get the effective resolved value and source origin for a key path."""
        kp = key_path.lower().strip()
        resolved = self.get_resolved_config()

        if kp in ("provider", "active_provider", "active-provider"):
            return resolved.active_provider, resolved.source_origins.get(
                "active_provider", "default"
            )
        elif kp in ("model", "active_model", "active-model"):
            return resolved.active_model, resolved.source_origins.get(
                "active_model", "default"
            )
        elif kp in ("api_key", "api-key", "active_api_key", "active-api-key"):
            return resolved.active_api_key, resolved.source_origins.get(
                "active_api_key", "default"
            )
        elif kp.startswith("model."):
            prov = kp.split(".", 1)[1]
            if prov not in SUPPORTED_PROVIDERS:
                raise ValueError(f"Unsupported provider '{prov}'.")
            mod = resolved.providers[prov].model
            return mod, resolved.source_origins.get(f"providers.{prov}.model", "default")
        elif kp.endswith(".model"):
            prov = kp.rsplit(".model", 1)[0]
            if prov not in SUPPORTED_PROVIDERS:
                raise ValueError(f"Unsupported provider '{prov}'.")
            mod = resolved.providers[prov].model
            return mod, resolved.source_origins.get(f"providers.{prov}.model", "default")
        elif kp.startswith("api_key.") or kp.startswith("api-key."):
            prov = kp.split(".", 1)[1]
            if prov not in SUPPORTED_PROVIDERS:
                raise ValueError(f"Unsupported provider '{prov}'.")
            key = resolved.providers[prov].api_key
            return key, resolved.source_origins.get(f"providers.{prov}.api_key", "default")
        elif kp.endswith(".api_key") or kp.endswith(".api-key"):
            prov = kp.rsplit(".", 1)[0]
            if prov not in SUPPORTED_PROVIDERS:
                raise ValueError(f"Unsupported provider '{prov}'.")
            key = resolved.providers[prov].api_key
            return key, resolved.source_origins.get(f"providers.{prov}.api_key", "default")
        elif kp.startswith("telemetry."):
            field = kp.split(".", 1)[1]
            if not hasattr(resolved.telemetry, field):
                raise ValueError(f"Unknown telemetry field '{field}'.")
            return getattr(resolved.telemetry, field), "default"
        else:
            raise KeyError(f"Unknown configuration key '{key_path}'.")

    def unset_key(self, key_path: str, scope: str = "global") -> None:
        """Remove a configuration key from the target scope."""
        kp = key_path.lower().strip()
        target_path = self._get_target_path(scope)
        cfg = self.load_file(target_path)

        if kp in ("provider", "active_provider", "active-provider"):
            cfg.active_provider = None
        elif kp in ("model", "active_model", "active-model"):
            target_prov = cfg.active_provider or self.get_resolved_config().active_provider
            if target_prov and target_prov in cfg.providers:
                cfg.providers[target_prov].model = DEFAULT_MODELS.get(
                    target_prov, "default-model"
                )
        elif kp in ("api_key", "api-key", "active_api_key", "active-api-key"):
            target_prov = cfg.active_provider or self.get_resolved_config().active_provider
            if target_prov and target_prov in cfg.providers:
                cfg.providers[target_prov].api_key = None
        elif kp.startswith("api_key.") or kp.startswith("api-key."):
            prov = kp.split(".", 1)[1]
            if prov in cfg.providers:
                cfg.providers[prov].api_key = None
        elif kp.endswith(".api_key") or kp.endswith(".api-key"):
            prov = kp.rsplit(".", 1)[0]
            if prov in cfg.providers:
                cfg.providers[prov].api_key = None
        elif kp.startswith("model."):
            prov = kp.split(".", 1)[1]
            if prov in cfg.providers:
                cfg.providers[prov].model = DEFAULT_MODELS.get(prov, "default-model")
        elif kp.endswith(".model"):
            prov = kp.rsplit(".model", 1)[0]
            if prov in cfg.providers:
                cfg.providers[prov].model = DEFAULT_MODELS.get(prov, "default-model")
        elif kp.startswith("telemetry."):
            field = kp.split(".", 1)[1]
            if hasattr(cfg.telemetry, field):
                default_val = getattr(TelemetrySettings(), field)
                setattr(cfg.telemetry, field, default_val)
        else:
            raise ValueError(f"Unknown configuration key '{key_path}'.")

        self.save_file(target_path, cfg)


_discover_repo_path = ConfigManager._discover_repo_path

