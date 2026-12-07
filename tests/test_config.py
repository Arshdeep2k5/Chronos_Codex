"""Automated tests for Chronos persistent configuration and CLI config suite."""

from __future__ import annotations

import concurrent.futures
import json
import os
from pathlib import Path
import stat
import string
import sys
import tempfile
from unittest.mock import MagicMock, patch
import pytest
from typer.testing import CliRunner

from chronos.cli import app
from chronos.config import (
    ConfigManager,
    get_config,
    mask_api_key,
    ResolvedConfig,
    ChronosConfigFile,
    ProviderSettings,
    TelemetrySettings,
    SUPPORTED_PROVIDERS,
    DEFAULT_MODELS,
)
from chronos.config.models import RECOMMENDED_MODELS
from chronos.core.evidence.base import EvidenceBuffer
from chronos.core.evidence.filesystem_collector import FileSystemCollector
from chronos.core.retrieval_services import RetrievalServices
from chronos.core.synthesizer import ActivitySynthesizer
from watchdog.events import FileModifiedEvent, FileCreatedEvent

runner = CliRunner()


@pytest.fixture(autouse=True)
def clean_config_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Fixture that isolates configuration paths and environment variables."""
    global_dir = tmp_path / "global_chronos"
    global_dir.mkdir(parents=True, exist_ok=True)
    global_cfg_file = global_dir / "config.json"

    repo_dir = tmp_path / "repo"
    repo_chronos_dir = repo_dir / ".chronos"
    repo_chronos_dir.mkdir(parents=True, exist_ok=True)
    local_cfg_file = repo_chronos_dir / "config.json"

    monkeypatch.setenv("CHRONOS_CONFIG_DIR", str(global_dir))
    monkeypatch.setenv("CHRONOS_GLOBAL_CONFIG_PATH", str(global_cfg_file))
    monkeypatch.setenv("CHRONOS_LOCAL_CONFIG_PATH", str(local_cfg_file))

    # Clear any ambient provider environment variables
    for env_var in (
        "CHRONOS_PROVIDER",
        "CHRONOS_MODEL",
        "GEMINI_API_KEY",
        "GROQ_API_KEY",
        "OPENAI_API_KEY",
        "GEMINI_MODEL",
        "GROQ_MODEL",
        "OPENAI_MODEL",
    ):
        monkeypatch.delenv(env_var, raising=False)

    return {
        "global_file": global_cfg_file,
        "local_file": local_cfg_file,
        "repo_dir": repo_dir,
    }


@pytest.fixture
def isolated_mgr(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Fixture providing isolated global and local paths with clean env."""
    global_dir = tmp_path / "global"
    global_dir.mkdir(parents=True, exist_ok=True)
    global_file = global_dir / "config.json"

    repo_dir = tmp_path / "repo"
    repo_chronos = repo_dir / ".chronos"
    repo_chronos.mkdir(parents=True, exist_ok=True)
    local_file = repo_chronos / "config.json"

    for k in (
        "CHRONOS_PROVIDER",
        "CHRONOS_MODEL",
        "GEMINI_API_KEY",
        "GROQ_API_KEY",
        "OPENAI_API_KEY",
        "GEMINI_MODEL",
        "GROQ_MODEL",
        "OPENAI_MODEL",
        "CHRONOS_GLOBAL_CONFIG_PATH",
        "CHRONOS_LOCAL_CONFIG_PATH",
        "CHRONOS_CONFIG_DIR",
    ):
        monkeypatch.delenv(k, raising=False)

    mgr = ConfigManager(
        global_config_path=global_file,
        local_config_path=local_file,
        repo_path=repo_dir,
    )
    return {
        "mgr": mgr,
        "global_file": global_file,
        "local_file": local_file,
        "repo_dir": repo_dir,
        "tmp_path": tmp_path,
    }


@pytest.fixture
def isolated_config_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provide isolated configuration directories for clean CLI runs."""
    global_dir = tmp_path / "global"
    global_dir.mkdir(parents=True, exist_ok=True)
    global_cfg = global_dir / "config.json"

    local_dir = tmp_path / "repo"
    (local_dir / ".git").mkdir(parents=True, exist_ok=True)
    local_cfg = local_dir / ".chronos" / "config.json"

    monkeypatch.setenv("CHRONOS_CONFIG_DIR", str(global_dir))
    monkeypatch.setenv("CHRONOS_GLOBAL_CONFIG_PATH", str(global_cfg))
    monkeypatch.setenv("CHRONOS_LOCAL_CONFIG_PATH", str(local_cfg))

    for env_var in (
        "CHRONOS_PROVIDER",
        "CHRONOS_MODEL",
        "GEMINI_API_KEY",
        "GROQ_API_KEY",
        "OPENAI_API_KEY",
    ):
        monkeypatch.delenv(env_var, raising=False)

    return {
        "global": global_cfg,
        "local": local_cfg,
        "repo": local_dir,
        "global_file": global_cfg,
        "local_file": local_cfg,
        "repo_dir": local_dir,
    }


@pytest.fixture
def repo_with_sensitive_config(tmp_path: Path):
    """Fixture providing repository with sensitive config.json and main.py."""
    repo_dir = tmp_path / "target_repo"
    repo_dir.mkdir(parents=True, exist_ok=True)
    chronos_dir = repo_dir / ".chronos"
    chronos_dir.mkdir(parents=True, exist_ok=True)

    config_file = chronos_dir / "config.json"
    secret_content = {
        "active_provider": "gemini",
        "providers": {
            "gemini": {
                "model": "gemini-1.5-pro",
                "api_key": "AIzaSyBoundarySecretTargetKey9z",
            }
        },
    }
    config_file.write_text(json.dumps(secret_content, indent=2), encoding="utf-8")

    src_file = repo_dir / "main.py"
    src_file.write_text("def hello():\n    return 'world'\n", encoding="utf-8")

    return {
        "repo_dir": repo_dir,
        "config_file": config_file,
        "secret_key": "AIzaSyBoundarySecretTargetKey9z",
    }



# ==============================================================================
# 1. Secret Masking Tests
# ==============================================================================


def test_mask_api_key_empty_and_short():
    assert mask_api_key(None) == "(not set)"
    assert mask_api_key("") == "(not set)"
    assert mask_api_key("   ") == "(not set)"
    assert mask_api_key("1234") == "••••••••"
    assert mask_api_key("12345678") == "••••••••"


def test_mask_api_key_known_prefixes():
    # Google Gemini keys
    gemini_key = "AIzaSyDummySecretKey12349z"
    masked_gemini = mask_api_key(gemini_key)
    assert masked_gemini.startswith("AIza••••••••")
    assert masked_gemini.endswith("9z")
    assert "DummySecretKey" not in masked_gemini

    # Groq keys
    groq_key = "gsk_1234567890abcdef3a4b"
    masked_groq = mask_api_key(groq_key)
    assert masked_groq.startswith("gsk_••••••••")
    assert masked_groq.endswith("3a4b")
    assert "1234567890" not in masked_groq

    # OpenAI keys
    openai_key = "sk-proj-1234567890abcdef1a2b"
    masked_openai = mask_api_key(openai_key)
    assert masked_openai.startswith("sk-••••••••")
    assert masked_openai.endswith("1a2b")
    assert "proj-1234567890" not in masked_openai


def test_mask_api_key_generic():
    custom_key = "mycustomsecretkey9876"
    masked_custom = mask_api_key(custom_key)
    assert masked_custom.startswith("mycu••••••••")
    assert masked_custom.endswith("9876")
    assert "secret" not in masked_custom


def test_mask_api_key_explicit_mask_char():
    assert mask_api_key(None, mask_char="*") == "(not set)"
    assert mask_api_key("", mask_char="*") == "(not set)"
    assert mask_api_key("   ", mask_char="*") == "(not set)"
    assert mask_api_key("1234", mask_char="*") == "********"
    assert mask_api_key("12345678", mask_char="*") == "********"
    assert mask_api_key("123456789", mask_char="*") == "12********89"
    assert mask_api_key("AIzaSyDummySecretKey12349z", mask_char="*") == "AIza********9z"
    assert mask_api_key("gsk_1234567890abcdef3a4b", mask_char="*") == "gsk_********3a4b"
    assert mask_api_key("sk-proj-1234567890abcdef1a2b", mask_char="*") == "sk-********1a2b"
    assert mask_api_key("mycustomsecretkey9876", mask_char="*") == "mycu********9876"


def test_mask_api_key_encoding_detection(monkeypatch: pytest.MonkeyPatch):
    """Verify _get_mask_char and mask_api_key dynamic detection across encodings."""
    from chronos.config.manager import _get_mask_char

    class MockStream:
        def __init__(self, enc):
            self.encoding = enc

    # UTF-8 and CP1252 support Unicode bullet U+2022
    monkeypatch.setattr(sys, "stdout", MockStream("utf-8"))
    assert _get_mask_char() == "•"
    assert mask_api_key("AIzaSyKey12349z").startswith("AIza••••••••")

    monkeypatch.setattr(sys, "stdout", MockStream("cp1252"))
    assert _get_mask_char() == "•"
    assert mask_api_key("AIzaSyKey12349z").startswith("AIza••••••••")

    # CP437, ASCII, and ISO-8859-1 do not support U+2022; must fall back to ASCII '*'
    monkeypatch.setattr(sys, "stdout", MockStream("cp437"))
    assert _get_mask_char() == "*"
    masked_cp437 = mask_api_key("AIzaSyKey12349z")
    assert masked_cp437 == "AIza********9z"
    assert masked_cp437.encode("cp437")

    monkeypatch.setattr(sys, "stdout", MockStream("ascii"))
    assert _get_mask_char() == "*"
    masked_ascii = mask_api_key("AIzaSyKey12349z")
    assert masked_ascii == "AIza********9z"
    assert masked_ascii.encode("ascii")

    monkeypatch.setattr(sys, "stdout", MockStream("iso-8859-1"))
    assert _get_mask_char() == "*"

    # None or unknown encoding
    monkeypatch.setattr(sys, "stdout", MockStream(None))
    assert _get_mask_char() == "•"

    monkeypatch.setattr(sys, "stdout", MockStream("unknown-codec-12345"))
    assert _get_mask_char() == "*"


# ==============================================================================
# 2. Atomic Writes and File Persistence Tests
# ==============================================================================


def test_atomic_write_creates_file_and_directories(tmp_path: Path):
    nested_path = tmp_path / "deep" / "nested" / "dir" / "config.json"
    mgr = ConfigManager(global_config_path=nested_path)

    cfg = ChronosConfigFile(active_provider="gemini")
    mgr.save_file(nested_path, cfg)

    assert nested_path.exists()
    content = json.loads(nested_path.read_text(encoding="utf-8"))
    assert content["active_provider"] == "gemini"

    # Verify reloading returns equal model
    loaded = mgr.load_file(nested_path)
    assert loaded.active_provider == "gemini"


def test_load_file_graceful_on_missing_or_corrupt(tmp_path: Path):
    mgr = ConfigManager()
    missing_file = tmp_path / "nonexistent.json"
    cfg = mgr.load_file(missing_file)
    assert cfg.active_provider is None
    assert cfg.providers == {}

    corrupt_file = tmp_path / "corrupt.json"
    corrupt_file.write_text("{ this is not valid json : }", encoding="utf-8")
    cfg_corrupt = mgr.load_file(corrupt_file)
    assert cfg_corrupt.active_provider is None


@pytest.mark.parametrize(
    "corrupt_content",
    [
        "{ malformed json syntax :",
        '{"version": 1, "active_provider": "gemini"',  # Truncated
        "[1, 2, 3, 4]",  # Non-dict JSON list
        '"just a string"',  # Non-dict JSON string
        "12345",  # Non-dict number
        "true",  # Non-dict boolean
        "null",  # Non-dict null
        "",  # Empty file (0 bytes)
        "   \n\t  \r\n",  # Whitespace only
        '{"version": "invalid_int", "providers": "not_a_dict"}',  # Schema mismatch
        "\x00\xff\xfe\x00\x01\x02",  # Binary garbage
    ],
)
def test_fault_tolerance_corrupted_config_json(isolated_mgr, corrupt_content):
    """Verify load_file and get_resolved_config never crash on corrupted config files."""
    mgr: ConfigManager = isolated_mgr["mgr"]
    global_file: Path = isolated_mgr["global_file"]

    if isinstance(corrupt_content, bytes) or "\x00" in corrupt_content:
        global_file.write_bytes(
            corrupt_content.encode("utf-8", errors="surrogateescape")
            if isinstance(corrupt_content, str)
            else corrupt_content
        )
    else:
        global_file.write_text(corrupt_content, encoding="utf-8")

    # 1. load_file must not crash
    loaded = mgr.load_file(global_file)
    assert isinstance(loaded, ChronosConfigFile)

    # 2. get_resolved_config must not crash
    res = mgr.get_resolved_config()
    assert isinstance(res, ResolvedConfig)
    assert res.active_provider in SUPPORTED_PROVIDERS

    # 3. Writing on top of corrupted config must heal the file into valid JSON
    mgr.set_active_provider("groq", scope="global")
    assert global_file.exists()
    reloaded_json = json.loads(global_file.read_text(encoding="utf-8"))
    assert reloaded_json["active_provider"] == "groq"


def test_fault_tolerance_config_file_is_a_directory(isolated_mgr):
    """Adversarial condition: target config.json path exists as a directory."""
    mgr: ConfigManager = isolated_mgr["mgr"]
    global_file: Path = isolated_mgr["global_file"]

    # Delete if file, make as dir
    if global_file.exists():
        global_file.unlink()
    global_file.mkdir(parents=True)

    # load_file should handle directory without crashing
    cfg = mgr.load_file(global_file)
    assert isinstance(cfg, ChronosConfigFile)

    # saving to a directory path should cleanly fail or raise an informative error,
    # but not corrupt or leave leaked temp files
    with pytest.raises(Exception):
        mgr.set_active_provider("gemini", scope="global")

    # Check for temporary file leaks in global_file.parent
    tmp_files = list(global_file.parent.glob("config_*.tmp"))
    assert len(tmp_files) == 0


# ==============================================================================
# 3. Global Config Persistence Across Sessions
# ==============================================================================


def test_global_config_persistence_across_sessions(tmp_path: Path):
    global_file = tmp_path / "global" / "config.json"

    # Session 1: Configure settings
    session1_mgr = ConfigManager(global_config_path=global_file)
    session1_mgr.set_active_provider("groq", scope="global")
    session1_mgr.set_model("groq", "llama-3.3-70b-versatile", scope="global")
    session1_mgr.set_api_key("groq", "gsk_testsessionkey1234", scope="global")

    # Session 2: Fresh instance simulating next command / separate execution
    session2_mgr = ConfigManager(global_config_path=global_file)
    resolved = session2_mgr.get_resolved_config()

    assert resolved.active_provider == "groq"
    assert resolved.active_model == "llama-3.3-70b-versatile"
    assert resolved.active_api_key == "gsk_testsessionkey1234"
    assert resolved.source_origins["active_provider"] == "global"
    assert resolved.source_origins["active_model"] == "global"
    assert resolved.source_origins["active_api_key"] == "global"


# ==============================================================================
# 4. Local Config Overriding Global Config
# ==============================================================================


def test_local_config_overrides_global(tmp_path: Path):
    global_file = tmp_path / "global" / "config.json"
    repo_dir = tmp_path / "my_project"
    local_file = repo_dir / ".chronos" / "config.json"

    # Global config: Gemini defaults
    global_mgr = ConfigManager(global_config_path=global_file)
    global_mgr.set_active_provider("gemini", scope="global")
    global_mgr.set_model("gemini", "gemini-1.5-pro", scope="global")
    global_mgr.set_api_key("gemini", "AIzaGlobalGeminiKey123", scope="global")

    # Local repo config: Overrides to OpenAI
    local_mgr = ConfigManager(
        global_config_path=global_file, local_config_path=local_file
    )
    local_mgr.set_active_provider("openai", scope="local")
    local_mgr.set_model("openai", "gpt-4o", scope="local")
    local_mgr.set_api_key("openai", "sk-LocalOpenAIKey123", scope="local")

    # Resolve within repo
    repo_resolved = local_mgr.get_resolved_config()
    assert repo_resolved.active_provider == "openai"
    assert repo_resolved.active_model == "gpt-4o"
    assert repo_resolved.active_api_key == "sk-LocalOpenAIKey123"
    assert repo_resolved.source_origins["active_provider"] == "local"
    assert repo_resolved.source_origins["active_model"] == "local"
    assert repo_resolved.source_origins["active_api_key"] == "local"

    # Verify global Gemini key is still accessible in resolved providers
    assert (
        repo_resolved.providers["gemini"].api_key == "AIzaGlobalGeminiKey123"
    )
    assert repo_resolved.source_origins["providers.gemini.api_key"] == "global"


# ==============================================================================
# 5. Environment Variable Precedence Hierarchy
# ==============================================================================


def test_env_var_precedence(clean_config_env, monkeypatch: pytest.MonkeyPatch):
    global_file = clean_config_env["global_file"]
    mgr = ConfigManager(global_config_path=global_file)
    mgr.set_active_provider("groq", scope="global")
    mgr.set_api_key("groq", "gsk_file_key", scope="global")

    # 1. File key active initially
    res1 = mgr.get_resolved_config()
    assert res1.active_api_key == "gsk_file_key"
    assert res1.source_origins["active_api_key"] == "global"

    # 2. GROQ_API_KEY in environment overrides file key
    monkeypatch.setenv("GROQ_API_KEY", "gsk_env_override_key")
    res2 = mgr.get_resolved_config()
    assert res2.active_api_key == "gsk_env_override_key"
    assert res2.source_origins["active_api_key"] == "env"

    # 3. CHRONOS_PROVIDER overrides active_provider
    monkeypatch.setenv("CHRONOS_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaEnvGeminiKey")
    res3 = mgr.get_resolved_config()
    assert res3.active_provider == "gemini"
    assert res3.active_api_key == "AIzaEnvGeminiKey"
    assert res3.source_origins["active_provider"] == "env"
    assert res3.source_origins["active_api_key"] == "env"

    # 4. CHRONOS_MODEL overrides active model
    monkeypatch.setenv("CHRONOS_MODEL", "gemini-2.5-pro")
    res4 = mgr.get_resolved_config()
    assert res4.active_model == "gemini-2.5-pro"
    assert res4.source_origins["active_model"] == "env"


def test_cli_override_highest_precedence(clean_config_env, monkeypatch: pytest.MonkeyPatch):
    global_file = clean_config_env["global_file"]
    mgr = ConfigManager(global_config_path=global_file)
    mgr.set_active_provider("groq", scope="global")

    monkeypatch.setenv("CHRONOS_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaEnvKey")

    # CLI override should beat both env var and config file
    cli_overrides = {
        "provider": "openai",
        "model": "gpt-4o-mini",
        "api_key": "sk-CliOverrideKey",
    }
    resolved = mgr.get_resolved_config(cli_overrides=cli_overrides)

    assert resolved.active_provider == "openai"
    assert resolved.active_model == "gpt-4o-mini"
    assert resolved.active_api_key == "sk-CliOverrideKey"
    assert resolved.source_origins["active_provider"] == "cli"
    assert resolved.source_origins["active_model"] == "cli"
    assert resolved.source_origins["active_api_key"] == "cli"


def test_smart_provider_fallback_when_unconfigured(clean_config_env, monkeypatch: pytest.MonkeyPatch):
    mgr = ConfigManager(global_config_path=clean_config_env["global_file"])

    # 1. No keys -> mock provider
    res1 = mgr.get_resolved_config()
    assert res1.active_provider == "mock"
    assert res1.source_origins["active_provider"] == "default"

    # 2. Only single key present in env -> automatically routes to that provider
    monkeypatch.setenv("OPENAI_API_KEY", "sk-SingleKey")
    res2 = mgr.get_resolved_config()
    assert res2.active_provider == "openai"
    assert res2.active_api_key == "sk-SingleKey"


def test_precedence_full_5_tier_conflict_resolution(isolated_mgr, monkeypatch: pytest.MonkeyPatch):
    """Test 5 distinct tiers setting conflicting providers and models simultaneously."""
    mgr: ConfigManager = isolated_mgr["mgr"]

    # Tier 4: Global user config
    mgr.set_active_provider("openai", scope="global")
    mgr.set_model("openai", "gpt-4o", scope="global")
    mgr.set_api_key("openai", "sk-global-key", scope="global")

    # Tier 3: Local repo config
    mgr.set_active_provider("groq", scope="local")
    mgr.set_model("groq", "llama-3.1-8b-instant", scope="local")
    mgr.set_api_key("groq", "gsk_local_key", scope="local")

    # Tier 2: Environment variables
    monkeypatch.setenv("CHRONOS_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.0-flash")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaEnvKey")

    # Tier 1: CLI overrides
    cli_overrides = {
        "provider": "mock",
        "model": "mock-custom-model",
    }

    # With Tier 1 (CLI overrides)
    res = mgr.get_resolved_config(cli_overrides=cli_overrides)
    assert res.active_provider == "mock"
    assert res.active_model == "mock-custom-model"
    assert res.source_origins["active_provider"] == "cli"

    # Remove Tier 1 -> Tier 2 (Env) should win
    res2 = mgr.get_resolved_config(cli_overrides={})
    assert res2.active_provider == "gemini"
    assert res2.active_model == "gemini-2.0-flash"
    assert res2.active_api_key == "AIzaEnvKey"
    assert res2.source_origins["active_provider"] == "env"

    # Remove Tier 2 -> Tier 3 (Local) should win
    monkeypatch.delenv("CHRONOS_PROVIDER")
    monkeypatch.delenv("GEMINI_MODEL")
    monkeypatch.delenv("GEMINI_API_KEY")

    res3 = mgr.get_resolved_config(cli_overrides={})
    assert res3.active_provider == "groq"
    assert res3.active_model == "llama-3.1-8b-instant"
    assert res3.active_api_key == "gsk_local_key"
    assert res3.source_origins["active_provider"] == "local"

    # Remove Tier 3 -> Tier 4 (Global) should win
    mgr.unset_key("provider", scope="local")
    res4 = mgr.get_resolved_config(cli_overrides={})
    assert res4.active_provider == "openai"
    assert res4.active_model == "gpt-4o"
    assert res4.active_api_key == "sk-global-key"
    assert res4.source_origins["active_provider"] == "global"

    # Remove Tier 4 -> Tier 5 (Default) should win
    mgr.unset_key("provider", scope="global")
    mgr.unset_key("api_key.openai", scope="global")
    mgr.unset_key("api_key.groq", scope="local")
    res5 = mgr.get_resolved_config(cli_overrides={})
    assert res5.active_provider == "mock"
    assert res5.source_origins["active_provider"] == "default"


def test_cli_overrides_with_none_values(isolated_mgr):
    """Adversarial input: cli_overrides containing None values (common from CLI parsers)."""
    mgr: ConfigManager = isolated_mgr["mgr"]
    cli_overrides = {
        "provider": None,
        "model": None,
        "api_key": None,
        "gemini_api_key": None,
    }
    # This must not raise AttributeError: 'NoneType' object has no attribute 'lower'
    res = mgr.get_resolved_config(cli_overrides=cli_overrides)
    assert res.active_provider in SUPPORTED_PROVIDERS


def test_cli_overrides_with_whitespace_and_case(isolated_mgr):
    """Adversarial input: provider name with surrounding whitespace and mixed case."""
    mgr: ConfigManager = isolated_mgr["mgr"]
    cli_overrides = {
        "provider": "  GEMINI  ",
        "gemini_model": "  gemini-2.5-pro  ",
    }
    res = mgr.get_resolved_config(cli_overrides=cli_overrides)
    assert res.active_provider == "gemini"
    assert res.active_model == "gemini-2.5-pro"


def test_cli_overrides_active_provider_key_alias(isolated_mgr):
    """Test alias 'active_provider' in cli_overrides alongside generic 'api_key'."""
    mgr: ConfigManager = isolated_mgr["mgr"]
    cli_overrides = {
        "active_provider": "gemini",
        "api_key": "AIzaAliasKey12349z",
    }
    res = mgr.get_resolved_config(cli_overrides=cli_overrides)
    assert res.active_provider == "gemini"
    assert res.active_api_key == "AIzaAliasKey12349z"


def test_environment_variables_whitespace_and_empty(isolated_mgr, monkeypatch: pytest.MonkeyPatch):
    """Adversarial input: env vars set to empty string or whitespace."""
    mgr: ConfigManager = isolated_mgr["mgr"]
    monkeypatch.setenv("CHRONOS_PROVIDER", "   ")
    monkeypatch.setenv("CHRONOS_MODEL", "   ")
    monkeypatch.setenv("GEMINI_API_KEY", "   ")

    res = mgr.get_resolved_config()
    # Whitespace in CHRONOS_PROVIDER should NOT become active provider
    assert res.active_provider == "mock"
    assert res.providers["gemini"].api_key is None or res.providers["gemini"].api_key == ""


def test_smart_fallback_when_multiple_keys_and_no_active_provider(isolated_mgr, monkeypatch: pytest.MonkeyPatch):
    """When both Gemini and OpenAI keys exist but no active_provider is set, prefer Gemini."""
    mgr: ConfigManager = isolated_mgr["mgr"]
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test1234")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaTest1234")

    res = mgr.get_resolved_config()
    assert res.active_provider == "gemini"
    assert res.active_api_key == "AIzaTest1234"


def test_smart_fallback_groq_and_openai_only(isolated_mgr, monkeypatch: pytest.MonkeyPatch):
    """When Groq and OpenAI keys exist (no Gemini), prefer Groq over OpenAI."""
    mgr: ConfigManager = isolated_mgr["mgr"]
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test1234")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test1234")

    res = mgr.get_resolved_config()
    assert res.active_provider == "groq"
    assert res.active_api_key == "gsk_test1234"


def test_layered_masking_precedence(isolated_config_env, monkeypatch: pytest.MonkeyPatch):
    global_file = isolated_config_env["global_file"]
    local_file = isolated_config_env["local_file"]

    # 1. Global secret
    mgr = ConfigManager(global_config_path=global_file, local_config_path=local_file)
    mgr.set_api_key("gemini", "AIzaSyGlobalLayerSecret12349z", scope="global")

    res_g = runner.invoke(app, ["config", "get", "api_key.gemini"])
    assert "AIza••••••••9z" in res_g.output
    assert "GlobalLayerSecret" not in res_g.output

    # 2. Local secret overrides global
    mgr.set_api_key("gemini", "AIzaSyLocalLayerSecret56789z", scope="local")
    res_l = runner.invoke(app, ["config", "get", "api_key.gemini"])
    assert "AIza••••••••9z" in res_l.output
    assert "LocalLayerSecret" not in res_l.output
    assert "GlobalLayerSecret" not in res_l.output

    # Reveal shows the active LOCAL secret, never the overridden global one
    res_reveal_l = runner.invoke(app, ["config", "get", "api_key.gemini", "--reveal"])
    assert "AIzaSyLocalLayerSecret56789z" in res_reveal_l.output
    assert "GlobalLayerSecret" not in res_reveal_l.output

    # 3. Env var overrides local
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSyEnvLayerSecret99999z")
    res_env = runner.invoke(app, ["config", "get", "api_key.gemini"])
    assert "AIza••••••••9z" in res_env.output
    assert "EnvLayerSecret" not in res_env.output

    res_reveal_env = runner.invoke(app, ["config", "get", "api_key.gemini", "--reveal"])
    assert "AIzaSyEnvLayerSecret99999z" in res_reveal_env.output
    assert "LocalLayerSecret" not in res_reveal_env.output


# ==============================================================================
# 6. ConfigManager Key Get/Set/Unset API
# ==============================================================================


def test_config_manager_key_operations(clean_config_env):
    mgr = ConfigManager(global_config_path=clean_config_env["global_file"])

    # Test setting provider
    mgr.set_key("provider", "gemini")
    val, origin = mgr.get_key("provider")
    assert val == "gemini"
    assert origin == "global"

    # Test setting api_key.<provider>
    mgr.set_key("api_key.gemini", "AIzaKey123456789z")
    val, origin = mgr.get_key("api_key.gemini")
    assert val == "AIzaKey123456789z"
    assert origin == "global"

    # Test setting model.<provider>
    mgr.set_key("model.gemini", "gemini-2.0-flash")
    val, origin = mgr.get_key("model.gemini")
    assert val == "gemini-2.0-flash"
    assert origin == "global"

    # Test setting telemetry
    mgr.set_key("telemetry.show_context", "true")
    val, _ = mgr.get_key("telemetry.show_context")
    assert val is True

    # Test unsetting api_key
    mgr.unset_key("api_key.gemini")
    val, _ = mgr.get_key("api_key.gemini")
    assert val is None

    # Test invalid keys
    with pytest.raises(ValueError):
        mgr.set_key("nonexistent.invalid", "value")

    with pytest.raises(KeyError):
        mgr.get_key("nonexistent.invalid")


def test_case_insensitive_and_whitespace_key_get(isolated_config_env):
    mgr = ConfigManager()
    mgr.set_api_key("gemini", "AIzaSyCaseTestingKey12349z", scope="global")

    # Uppercase
    res_upper = runner.invoke(app, ["config", "get", "API_KEY.GEMINI"])
    assert res_upper.exit_code == 0
    assert "AIza••••••••9z" in res_upper.output
    assert "CaseTestingKey" not in res_upper.output

    # Mixed case
    res_mixed = runner.invoke(app, ["config", "get", "Api_Key.Gemini"])
    assert res_mixed.exit_code == 0
    assert "AIza••••••••9z" in res_mixed.output


def test_key_symmetry_config_manager_direct():
    """Verify bidirectional symmetry for active_model and active_api_key in ConfigManager."""
    mgr = ConfigManager()

    # 1. Initial defaults
    model_val, model_origin = mgr.get_key("active_model")
    assert model_val == DEFAULT_MODELS["mock"]
    assert model_origin == "default"

    api_val, api_origin = mgr.get_key("active_api_key")
    assert api_val is None
    assert api_origin == "default"

    # 2. Test active_model setter and getter symmetry (including active-model and model)
    mgr.set_key("active_model", "test-model-alpha")
    val, origin = mgr.get_key("active_model")
    assert val == "test-model-alpha"
    assert origin == "global"
    assert mgr.get_resolved_config().active_model == "test-model-alpha"

    # Alternate aliases
    assert mgr.get_key("active-model")[0] == "test-model-alpha"
    assert mgr.get_key("model")[0] == "test-model-alpha"

    # 3. Test active_api_key setter and getter symmetry (including active-api-key and api_key)
    mgr.set_key("active_api_key", "secret-test-key-12345")
    val, origin = mgr.get_key("active_api_key")
    assert val == "secret-test-key-12345"
    assert origin == "global"
    assert mgr.get_resolved_config().active_api_key == "secret-test-key-12345"

    # Alternate aliases
    assert mgr.get_key("active-api-key")[0] == "secret-test-key-12345"
    assert mgr.get_key("api_key")[0] == "secret-test-key-12345"

    # 4. Test unsetting active_api_key
    mgr.unset_key("active_api_key")
    val, origin = mgr.get_key("active_api_key")
    assert val is None
    assert origin == "default"

    # 5. Test unsetting active_model (resets to provider default model)
    mgr.unset_key("active_model")
    val, origin = mgr.get_key("active_model")
    assert val == DEFAULT_MODELS["mock"]
    assert origin in ("global", "default")


# ==============================================================================
# 7. CLI Subcommand Tests
# ==============================================================================


def test_cli_config_overview(clean_config_env):
    result = runner.invoke(app, ["config"])
    assert result.exit_code == 0
    assert "Chronos Configuration" in result.output
    assert "Active Provider" in result.output
    assert "Configured Providers" in result.output


def test_cli_config_json(clean_config_env):
    result = runner.invoke(app, ["config", "--json"])
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert "active_provider" in data
    assert "active_model" in data
    assert "providers" in data
    assert "paths" in data
    assert "global" in data["paths"]


def test_cli_config_show(clean_config_env):
    result = runner.invoke(app, ["config", "show"])
    assert result.exit_code == 0
    assert "Chronos Configuration" in result.output


def test_cli_config_provider_and_get(clean_config_env):
    # Set provider to groq
    set_res = runner.invoke(app, ["config", "provider", "groq"])
    assert set_res.exit_code == 0
    assert "Active provider set to" in set_res.output

    # Get provider
    get_res = runner.invoke(app, ["config", "get", "provider"])
    assert get_res.exit_code == 0
    assert "groq" in get_res.output

    # Test unsupported provider
    err_res = runner.invoke(app, ["config", "provider", "invalid_llm"])
    assert err_res.exit_code != 0
    assert "Unsupported provider" in err_res.output


def test_cli_config_model(clean_config_env):
    result = runner.invoke(
        app, ["config", "model", "llama-3.3-70b-versatile", "--provider", "groq"]
    )
    assert result.exit_code == 0
    assert "Model for" in result.output

    get_res = runner.invoke(app, ["config", "get", "model.groq"])
    assert get_res.exit_code == 0
    assert "llama-3.3-70b-versatile" in get_res.output


def test_cli_config_set_get_masked_and_reveal(clean_config_env):
    # Set API key
    set_res = runner.invoke(
        app, ["config", "set", "api_key.gemini", "AIzaSySecretTesting12349z"]
    )
    assert set_res.exit_code == 0
    assert "Configuration updated" in set_res.output
    # Output should show masked key, not the raw secret
    assert "AIzaSySecretTesting12349z" not in set_res.output

    # Default get must be masked
    get_masked = runner.invoke(app, ["config", "get", "api_key.gemini"])
    assert get_masked.exit_code == 0
    assert "••••••••" in get_masked.output
    assert "AIza" in get_masked.output
    assert "SecretTesting" not in get_masked.output

    # Get with --reveal shows raw value
    get_reveal = runner.invoke(app, ["config", "get", "api_key.gemini", "--reveal"])
    assert get_reveal.exit_code == 0
    assert "AIzaSySecretTesting12349z" in get_reveal.output


def test_cli_config_unset(clean_config_env):
    runner.invoke(app, ["config", "set", "api_key.groq", "gsk_test12345678"])
    unset_res = runner.invoke(app, ["config", "unset", "api_key.groq"])
    assert unset_res.exit_code == 0
    assert "Unset 'api_key.groq'" in unset_res.output

    get_res = runner.invoke(app, ["config", "get", "api_key.groq"])
    assert get_res.exit_code == 0
    assert "(not set)" in get_res.output


def test_cli_config_path(clean_config_env):
    result = runner.invoke(app, ["config", "path"])
    assert result.exit_code == 0
    assert "Configuration Paths:" in result.output
    assert "Global:" in result.output
    assert "Local:" in result.output


def test_cli_config_local_scope(clean_config_env):
    # Set provider locally in repo
    res = runner.invoke(app, ["config", "provider", "openai", "--local"])
    assert res.exit_code == 0
    assert "local scope" in res.output

    local_path = clean_config_env["local_file"]
    assert local_path.exists()
    content = json.loads(local_path.read_text(encoding="utf-8"))
    assert content["active_provider"] == "openai"


def test_get_config_function_helper(clean_config_env):
    cfg = get_config()
    assert isinstance(cfg, ResolvedConfig)
    assert cfg.active_provider in SUPPORTED_PROVIDERS


def test_empty_set_rejections(isolated_config_env):
    # Empty API key rejected
    res_empty_key = runner.invoke(app, ["config", "set", "api_key.gemini", ""])
    assert res_empty_key.exit_code != 0
    assert "cannot be empty" in res_empty_key.output.lower() or "missing" in res_empty_key.output.lower()

    # Whitespace-only API key rejected
    res_ws_key = runner.invoke(app, ["config", "set", "api_key.gemini", "   "])
    assert res_ws_key.exit_code != 0
    assert "cannot be empty" in res_ws_key.output.lower()

    # Empty model name rejected
    res_empty_mod = runner.invoke(app, ["config", "set", "model.gemini", ""])
    assert res_empty_mod.exit_code != 0


def test_setting_one_provider_preserves_other_provider_keys(isolated_config_env):
    mgr = ConfigManager()
    mgr.set_api_key("groq", "gsk_GroqSecretKey123456783a4b", scope="global")
    mgr.set_api_key("openai", "sk-OpenAISecretKey123456781a2b", scope="global")

    # Modify groq model
    mgr.set_model("groq", "llama-3.3-70b-versatile", scope="global")

    # Verify openai key is still preserved and masked
    res = runner.invoke(app, ["config", "--json"])
    assert res.exit_code == 0
    data = json.loads(res.output)
    assert data["providers"]["groq"]["api_key"] == "gsk_••••••••3a4b"
    assert data["providers"]["openai"]["api_key"] == "sk-••••••••1a2b"


def test_chronos_config_overview_never_contains_raw_keys(isolated_config_env):
    raw_gemini = "AIzaSyAdversarialGeminiSecret9z"
    raw_groq = "gsk_AdversarialGroqSecret123456783a4b"
    raw_openai = "sk-AdversarialOpenAISecret123456781a2b"

    mgr = ConfigManager()
    mgr.set_api_key("gemini", raw_gemini, scope="global")
    mgr.set_api_key("groq", raw_groq, scope="global")
    mgr.set_api_key("openai", raw_openai, scope="global")
    mgr.set_active_provider("gemini", scope="global")

    res = runner.invoke(app, ["config"])
    assert res.exit_code == 0
    assert raw_gemini not in res.output
    assert raw_groq not in res.output
    assert raw_openai not in res.output
    assert "AIza••••••••9z" in res.output
    assert "gsk_••••••••3a4b" in res.output
    assert "sk-••••••••1a2b" in res.output


def test_chronos_config_json_never_contains_raw_keys(isolated_config_env):
    raw_gemini = "AIzaSyAdversarialGeminiSecret9z"
    raw_groq = "gsk_AdversarialGroqSecret123456783a4b"
    raw_openai = "sk-AdversarialOpenAISecret123456781a2b"

    mgr = ConfigManager()
    mgr.set_api_key("gemini", raw_gemini, scope="global")
    mgr.set_api_key("groq", raw_groq, scope="global")
    mgr.set_api_key("openai", raw_openai, scope="global")
    mgr.set_active_provider("gemini", scope="global")

    res = runner.invoke(app, ["config", "--json"])
    assert res.exit_code == 0
    assert raw_gemini not in res.output
    assert raw_groq not in res.output
    assert raw_openai not in res.output

    data = json.loads(res.output)
    assert data["active_api_key"] == "AIza••••••••9z"
    assert data["providers"]["gemini"]["api_key"] == "AIza••••••••9z"
    assert data["providers"]["groq"]["api_key"] == "gsk_••••••••3a4b"
    assert data["providers"]["openai"]["api_key"] == "sk-••••••••1a2b"


@pytest.mark.parametrize(
    "key_param",
    [
        "api_key.gemini",
        "api-key.gemini",
        "gemini.api_key",
        "gemini.api-key",
        "api_key.groq",
        "api_key.openai",
        "api_key",
        "api-key",
    ],
)
def test_chronos_config_get_masked_without_reveal(isolated_config_env, key_param):
    raw_gemini = "AIzaSyAdversarialGeminiSecret9z"
    raw_groq = "gsk_AdversarialGroqSecret123456783a4b"
    raw_openai = "sk-AdversarialOpenAISecret123456781a2b"

    mgr = ConfigManager()
    mgr.set_api_key("gemini", raw_gemini, scope="global")
    mgr.set_api_key("groq", raw_groq, scope="global")
    mgr.set_api_key("openai", raw_openai, scope="global")
    mgr.set_active_provider("gemini", scope="global")

    res = runner.invoke(app, ["config", "get", key_param])
    assert res.exit_code == 0
    assert raw_gemini not in res.output
    assert raw_groq not in res.output
    assert raw_openai not in res.output
    assert "••••••••" in res.output


def test_chronos_config_provider_and_model_leak_prevention(isolated_config_env):
    raw_gemini = "AIzaSyAdversarialGeminiSecret9z"
    raw_groq = "gsk_AdversarialGroqSecret123456783a4b"

    mgr = ConfigManager()
    mgr.set_api_key("gemini", raw_gemini, scope="global")
    mgr.set_api_key("groq", raw_groq, scope="global")
    mgr.set_active_provider("gemini", scope="global")

    res_prov = runner.invoke(app, ["config", "provider"])
    assert res_prov.exit_code == 0
    assert raw_gemini not in res_prov.output
    assert raw_groq not in res_prov.output

    res_model = runner.invoke(app, ["config", "model"])
    assert res_model.exit_code == 0
    assert raw_gemini not in res_model.output


def test_cli_set_invalid_syntax_and_telemetry(isolated_mgr, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CHRONOS_GLOBAL_CONFIG_PATH", str(isolated_mgr["global_file"]))
    monkeypatch.setenv("CHRONOS_LOCAL_CONFIG_PATH", str(isolated_mgr["local_file"]))

    # 1. Invalid provider in set
    res1 = runner.invoke(app, ["config", "set", "api_key.nonexistent_provider", "some_key"])
    assert res1.exit_code != 0
    assert "Unsupported provider" in res1.output

    # 2. Invalid telemetry field
    res2 = runner.invoke(app, ["config", "set", "telemetry.fake_field", "true"])
    assert res2.exit_code != 0
    assert "Unknown telemetry field" in res2.output

    # 3. Valid telemetry set
    res3 = runner.invoke(app, ["config", "set", "telemetry.show_context", "yes"])
    assert res3.exit_code == 0
    assert "Configuration updated" in res3.output

    # 4. Get unknown key
    res4 = runner.invoke(app, ["config", "get", "totally_bogus_key"])
    assert res4.exit_code != 0


def test_provider_scriptable_case_insensitivity():
    """Verify all supported providers can be passed in uppercase, mixed case, or lowercase."""
    for prov in ("GEMINI", "Groq", "oPeNaI", "MOCK"):
        res = runner.invoke(app, ["config", "provider", prov])
        assert res.exit_code == 0, f"Failed for {prov}: {res.output}"
        cfg = get_config()
        assert cfg.active_provider == prov.lower()


def test_provider_scriptable_whitespace_trimming():
    """Verify whitespace around provider name is stripped cleanly."""
    res = runner.invoke(app, ["config", "provider", "  gemini  "])
    assert res.exit_code == 0
    cfg = get_config()
    assert cfg.active_provider == "gemini"


@pytest.mark.parametrize(
    "bad_provider",
    [
        "anthropic",
        "claude-3-opus",
        "cohere",
        "huggingface",
        "none",
        "null",
        "123",
        " ",
        "mock-provider",
        "../etc/passwd",
    ],
)
def test_provider_scriptable_unsupported_providers(bad_provider: str):
    """Verify unsupported or adversarial provider names produce clean BadParameter error."""
    res = runner.invoke(app, ["config", "provider", bad_provider])
    assert res.exit_code != 0
    assert "Unsupported provider" in res.output or "Error" in res.output


def test_provider_local_vs_global_scope(isolated_config_env):
    """Verify --local persists to repo .chronos/config.json while global remains untouched."""
    global_cfg = isolated_config_env["global_file"]
    local_cfg = isolated_config_env["local_file"]
    repo_dir = isolated_config_env["repo_dir"]

    # Set global provider to groq
    res_g = runner.invoke(app, ["config", "provider", "groq"])
    assert res_g.exit_code == 0
    assert global_cfg.exists()

    # Set local provider to gemini
    res_l = runner.invoke(
        app,
        ["config", "provider", "gemini", "--local"],
        env={"CHRONOS_LOCAL_CONFIG_PATH": str(local_cfg)},
    )
    assert res_l.exit_code == 0
    assert local_cfg.exists()

    # Resolution inside repo should be gemini
    cfg_repo = get_config(repo_path=repo_dir)
    assert cfg_repo.active_provider == "gemini"


def test_provider_interactive_default_selection():
    """Verify pressing Enter directly (empty string) selects default active provider."""
    runner.invoke(app, ["config", "provider", "openai"])
    res = runner.invoke(app, ["config", "provider"], input="\n")
    assert res.exit_code == 0
    assert "Active provider set to 'openai'" in res.output


def test_provider_non_interactive_no_args_displays_status(monkeypatch: pytest.MonkeyPatch):
    """Verify chronos config provider with no args in non-interactive environment prints status and exits 0."""
    monkeypatch.setattr("chronos.config.cli._is_interactive", lambda: False)
    res = runner.invoke(app, ["config", "provider"])
    assert res.exit_code == 0
    assert "Active provider:" in res.output


def test_provider_helpful_tip_behavior():
    """Verify tip is printed when provider has no key, but omitted for mock and when key exists."""
    res1 = runner.invoke(app, ["config", "provider", "gemini"])
    assert "Tip: Set your API key" in res1.output

    res2 = runner.invoke(app, ["config", "provider", "mock"])
    assert "Tip: Set your API key" not in res2.output

    runner.invoke(app, ["config", "set", "api_key.openai", "sk-proj-testkey123"])
    res3 = runner.invoke(app, ["config", "provider", "openai"])
    assert "Tip: Set your API key" not in res3.output


def test_model_scriptable_standard_and_custom():
    """Verify scriptable model command accepts standard and arbitrary custom model strings."""
    runner.invoke(app, ["config", "provider", "gemini"])
    models_to_test = [
        "gemini-1.5-pro",
        "gemini-2.5-pro",
        "custom-gemini-finetuned:v2",
        "models/gemini-experimental",
    ]
    for m in models_to_test:
        res = runner.invoke(app, ["config", "model", m])
        assert res.exit_code == 0, f"Failed for model {m}: {res.output}"
        cfg = get_config()
        assert cfg.providers["gemini"].model == m


def test_model_scriptable_empty_string_rejected():
    """Verify empty string or whitespace-only model name is rejected."""
    runner.invoke(app, ["config", "provider", "gemini"])
    res = runner.invoke(app, ["config", "model", "   "])
    assert res.exit_code != 0
    assert "Model name cannot be empty" in res.output


def test_model_scriptable_invalid_provider_flag():
    """Verify -p / --provider flag with unknown provider raises BadParameter."""
    res = runner.invoke(app, ["config", "model", "gpt-4o", "-p", "invalid_provider"])
    assert res.exit_code != 0
    assert "Unsupported provider 'invalid_provider'" in res.output


def test_model_interactive_recommended_all_providers():
    """Verify recommended model selection for all providers via index."""
    for prov in ("gemini", "groq", "openai", "mock"):
        runner.invoke(app, ["config", "provider", prov])
        recs = RECOMMENDED_MODELS[prov]
        for idx, expected_model in enumerate(recs, start=1):
            res = runner.invoke(app, ["config", "model"], input=f"{idx}\n")
            assert res.exit_code == 0, f"Failed on {prov} index {idx}: {res.output}"
            assert f"Model for '{prov}' set to '{expected_model}'" in res.output
            cfg = get_config()
            assert cfg.providers[prov].model == expected_model


def test_model_interactive_custom_option_empty_name_rejected():
    """Verify selecting custom option but entering empty name raises error."""
    runner.invoke(app, ["config", "provider", "openai"])
    recs = RECOMMENDED_MODELS["openai"]
    custom_idx = len(recs) + 1

    res = runner.invoke(app, ["config", "model"], input=f"{custom_idx}\n   \n")
    assert res.exit_code != 0
    assert "Model name cannot be empty" in res.output


def test_model_interactive_direct_custom_name_input():
    """Verify user can type an arbitrary model name directly into first prompt."""
    runner.invoke(app, ["config", "provider", "groq"])
    res = runner.invoke(app, ["config", "model"], input="mixtral-custom-instruct\n")
    assert res.exit_code == 0
    assert "Model for 'groq' set to 'mixtral-custom-instruct'" in res.output
    cfg = get_config()
    assert cfg.providers["groq"].model == "mixtral-custom-instruct"


def test_model_non_interactive_no_args_displays_current(monkeypatch: pytest.MonkeyPatch):
    """Verify chronos config model with no args in non-interactive environment outputs current model."""
    monkeypatch.setattr("chronos.config.cli._is_interactive", lambda: False)
    runner.invoke(app, ["config", "provider", "gemini"])
    res = runner.invoke(app, ["config", "model"])
    assert res.exit_code == 0
    assert "gemini-1.5-pro" in res.output


# ==============================================================================
# 8. Windows Console & CP1252 Encoding Safety Tests
# ==============================================================================


def test_get_symbols_encoding_resolution():
    """Verify dynamic symbol resolution between UTF-8 and legacy charmaps."""
    from chronos.config.cli import _get_symbols

    # UTF-8 terminal: returns rich Unicode glyphs
    bullet_u8, check_u8 = _get_symbols("utf-8")
    assert bullet_u8 == "●"
    assert check_u8 == "[bold green]✓[/bold green]"

    # CP1252 terminal: falls back to safe ASCII symbols
    bullet_cp, check_cp = _get_symbols("cp1252")
    assert bullet_cp == "*"
    assert check_cp == "[bold green][OK][/bold green]"

    # ASCII terminal: falls back to safe ASCII symbols
    bullet_asc, check_asc = _get_symbols("ascii")
    assert bullet_asc == "*"
    assert check_asc == "[bold green][OK][/bold green]"


@pytest.mark.parametrize(
    "args",
    [
        ["config"],
        ["config", "show"],
        ["config", "--json"],
        ["config", "path"],
        ["config", "provider", "groq"],
        ["config", "model", "llama-3.3-70b-versatile", "--provider", "groq"],
        ["config", "set", "api_key.gemini", "AIzaSyTestKey12349z"],
        ["config", "get", "api_key.gemini"],
        ["config", "unset", "api_key.gemini"],
    ],
)
def test_cli_subcommands_cp1252_encoding_safety(args, clean_config_env):
    """Verify all config CLI commands execute without UnicodeEncodeError in CP1252."""
    cp_runner = CliRunner(charset="cp1252")
    res = cp_runner.invoke(app, args)
    assert res.exit_code == 0, f"Command failed: {res.output}\nException: {res.exception}"
    assert res.exception is None
    # Verify the entire captured output cleanly encodes to cp1252 bytes without error
    encoded = res.output.encode("cp1252")
    assert len(encoded) > 0


@pytest.mark.parametrize("charset", ["cp437", "ascii", "iso-8859-1"])
@pytest.mark.parametrize(
    "args",
    [
        ["config"],
        ["config", "show"],
        ["config", "--json"],
        ["config", "path"],
        ["config", "provider", "groq"],
        ["config", "model", "llama-3.3-70b-versatile", "--provider", "groq"],
        ["config", "set", "api_key.gemini", "AIzaSyTestKey12349z"],
        ["config", "get", "api_key.gemini"],
        ["config", "unset", "api_key.gemini"],
    ],
)
def test_cli_subcommands_legacy_charsets_encoding_safety(charset, args, clean_config_env):
    """Verify all config CLI commands execute without UnicodeEncodeError in CP437, ASCII, and ISO-8859-1."""
    legacy_runner = CliRunner(charset=charset)
    res = legacy_runner.invoke(app, args)
    assert res.exit_code == 0, f"Command {args} failed under {charset}: {res.output}\nException: {res.exception}"
    assert res.exception is None
    # Verify the entire captured output cleanly encodes to target bytes without error
    encoded = res.output.encode(charset)
    assert len(encoded) > 0


def test_host_cp1252_all_commands_succeed(isolated_config_env):
    """Verify that under CP1252 all CLI commands run cleanly with exit code 0."""
    cp_runner = CliRunner(charset="cp1252")

    commands = [
        ["config"],
        ["config", "show"],
        ["config", "--json"],
        ["config", "path"],
        ["config", "provider", "gemini"],
        ["config", "model", "gemini-1.5-pro"],
        ["config", "set", "api_key.gemini", "AIzaSyHostKey12349z"],
        ["config", "get", "api_key.gemini"],
        ["config", "get", "api_key.gemini", "--reveal"],
        ["config", "set", "active_model", "gemini-2.0-flash"],
        ["config", "get", "active_model"],
        ["config", "set", "active_api_key", "AIzaActiveHost12349z"],
        ["config", "get", "active_api_key"],
        ["config", "unset", "api_key.gemini"],
        ["config", "unset", "active_model"],
        ["config", "unset", "active_api_key"],
    ]

    for cmd in commands:
        res = cp_runner.invoke(app, cmd)
        assert res.exit_code == 0, f"Failed on {cmd}: {res.output}\nException: {res.exception}"
        assert res.exception is None
        res.output.encode("cp1252")


# ==============================================================================
# 9. Upward Repository Discovery & Subdirectory Resolution Tests
# ==============================================================================


def test_discover_repo_path_upward_traversal(tmp_path: Path):
    """Verify _discover_repo_path finds repository root from arbitrary depth."""
    repo_root = tmp_path / "my_project"
    (repo_root / ".git").mkdir(parents=True)
    deep_subdir = repo_root / "src" / "package" / "subpackage" / "module"
    deep_subdir.mkdir(parents=True)

    # From deep nested subdir
    assert ConfigManager._discover_repo_path(start_path=deep_subdir) == repo_root.resolve()

    # From repo root
    assert ConfigManager._discover_repo_path(start_path=repo_root) == repo_root.resolve()

    # From non-repo dir
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    assert ConfigManager._discover_repo_path(start_path=outside_dir) is None


def test_discover_repo_path_explicit_override(tmp_path: Path):
    """Verify explicit repo_path overrides current directory discovery."""
    repo_a = tmp_path / "repo_a"
    (repo_a / ".git").mkdir(parents=True)
    nested_a = repo_a / "sub" / "dir"
    nested_a.mkdir(parents=True)

    repo_b = tmp_path / "repo_b"
    (repo_b / ".git").mkdir(parents=True)

    found = ConfigManager._discover_repo_path(start_path=nested_a, repo_path=repo_b)
    assert found == repo_b.resolve()


def test_discover_repo_path_git_worktree_file(tmp_path: Path):
    """Verify discovery succeeds when .git is a gitdir pointer file (worktree/submodule)."""
    worktree_root = tmp_path / "worktree_repo"
    worktree_root.mkdir(parents=True)
    (worktree_root / ".git").write_text("gitdir: /path/to/main/.git/worktrees/wt1\n", encoding="utf-8")
    nested_dir = worktree_root / "deep" / "nested"
    nested_dir.mkdir(parents=True)

    found = ConfigManager._discover_repo_path(start_path=nested_dir)
    assert found == worktree_root.resolve()


def test_discover_repo_path_excludes_home_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify ~/.chronos does not cause user home to be identified as a local repo."""
    fake_home = tmp_path / "fake_home"
    (fake_home / ".chronos").mkdir(parents=True)
    subfolder = fake_home / "Documents" / "project"
    subfolder.mkdir(parents=True)

    monkeypatch.setattr(Path, "home", lambda: fake_home)
    found = ConfigManager._discover_repo_path(start_path=subfolder)
    assert found is None


def test_config_manager_nested_subdir_loads_local_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Integration: ConfigManager and get_config() correctly load <repo>/.chronos/config.json from subdirs."""
    global_dir = tmp_path / "global"
    global_dir.mkdir()
    global_file = global_dir / "config.json"

    repo_root = tmp_path / "repo"
    (repo_root / ".git").mkdir(parents=True, exist_ok=True)
    (repo_root / ".chronos").mkdir(parents=True, exist_ok=True)
    local_file = repo_root / ".chronos" / "config.json"

    local_file.write_text(
        json.dumps({
            "version": 1,
            "active_provider": "gemini",
            "providers": {
                "gemini": {"model": "gemini-1.5-pro", "api_key": "AIzaLocalKey123"}
            }
        }),
        encoding="utf-8",
    )

    nested_subdir = repo_root / "src" / "package" / "module"
    nested_subdir.mkdir(parents=True)

    monkeypatch.delenv("CHRONOS_LOCAL_CONFIG_PATH", raising=False)
    monkeypatch.setenv("CHRONOS_GLOBAL_CONFIG_PATH", str(global_file))
    monkeypatch.chdir(nested_subdir)

    mgr = ConfigManager()
    assert mgr.repo_path == repo_root.resolve()
    assert mgr.local_config_path == local_file.resolve()

    resolved = mgr.get_resolved_config()
    assert resolved.active_provider == "gemini"
    assert resolved.active_model == "gemini-1.5-pro"
    assert resolved.active_api_key == "AIzaLocalKey123"
    assert resolved.source_origins["active_provider"] == "local"

    # get_config() helper verification
    resolved_helper = get_config()
    assert resolved_helper.active_provider == "gemini"
    assert resolved_helper.local_config_path == local_file.resolve()


def test_cli_config_path_and_local_write_from_nested_subdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """CLI: 'chronos config path' and 'chronos config ... --local' execute correctly from subdirs."""
    global_dir = tmp_path / "global"
    global_dir.mkdir()
    global_file = global_dir / "config.json"

    repo_root = tmp_path / "cli_repo"
    (repo_root / ".git").mkdir(parents=True)
    nested_subdir = repo_root / "nested" / "subfolder"
    nested_subdir.mkdir(parents=True)

    monkeypatch.delenv("CHRONOS_LOCAL_CONFIG_PATH", raising=False)
    monkeypatch.setenv("CHRONOS_GLOBAL_CONFIG_PATH", str(global_file))
    monkeypatch.chdir(nested_subdir)

    # 1. chronos config path detects repo root
    path_res = runner.invoke(app, ["config", "path"])
    assert path_res.exit_code == 0
    clean_out = path_res.output.replace("\n", "").replace(" ", "")
    clean_expected = str(repo_root / ".chronos" / "config.json").replace(" ", "")
    assert clean_expected in clean_out
    assert "(no repository detected)" not in path_res.output

    # 2. chronos config provider --local writes to repo root, NOT nested_subdir
    set_res = runner.invoke(app, ["config", "provider", "openai", "--local"])
    assert set_res.exit_code == 0

    root_config = repo_root / ".chronos" / "config.json"
    assert root_config.exists()
    root_data = json.loads(root_config.read_text(encoding="utf-8"))
    assert root_data["active_provider"] == "openai"

    # Ensure no orphan .chronos directory was created in nested_subdir
    assert not (nested_subdir / ".chronos").exists()


def test_upward_traversal_deep_hierarchy(tmp_path: Path):
    """Verify repo root is discovered from 10 levels of nested subdirectories."""
    repo_root = tmp_path / "root_repo"
    repo_root.mkdir()
    (repo_root / ".git").mkdir()

    current = repo_root
    for i in range(10):
        current = current / f"level_{i}"
        current.mkdir()

    discovered = ConfigManager._discover_repo_path(start_path=current)
    assert discovered == repo_root.resolve()


def test_upward_traversal_chronos_fallback_without_git(tmp_path: Path):
    """Verify repo root is discovered when .chronos directory exists without .git."""
    proj_root = tmp_path / "non_git_proj"
    proj_root.mkdir()
    (proj_root / ".chronos").mkdir()

    sub_dir = proj_root / "nested" / "folder"
    sub_dir.mkdir(parents=True)

    discovered = ConfigManager._discover_repo_path(start_path=sub_dir)
    assert discovered == proj_root.resolve()


def test_nested_subdir_local_config_write_targets_repo_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify writing --local from deep subdirectory creates config at repo root, not cwd."""
    monkeypatch.delenv("CHRONOS_LOCAL_CONFIG_PATH", raising=False)
    repo_root = tmp_path / "nested_repo"
    repo_root.mkdir(parents=True, exist_ok=True)
    (repo_root / ".git").mkdir(parents=True, exist_ok=True)

    nested = repo_root / "a" / "b" / "c"
    nested.mkdir(parents=True, exist_ok=True)

    mgr = ConfigManager(cwd=nested)
    assert mgr.repo_path == repo_root.resolve()
    assert mgr.local_config_path == repo_root.resolve() / ".chronos" / "config.json"

    mgr.set_key("active_provider", "groq", scope="local")
    assert (repo_root / ".chronos" / "config.json").exists()
    assert not (nested / ".chronos").exists()


# ==============================================================================
# 10. Secret Masking Short Entropy Protection Tests
# ==============================================================================


def test_mask_api_key_short_entropy_protection():
    """Verify aggressive masking on short keys (<=12 chars) to prevent entropy leakage."""
    # Length <= 8: completely masked
    assert mask_api_key("1") == "••••••••"
    assert mask_api_key("12345678") == "••••••••"

    # Length 9: reveals only 2 prefix and 2 suffix chars (4 chars total, 5 masked)
    m9 = mask_api_key("123456789")
    assert m9 == "12••••••••89"
    assert "34567" not in m9

    # Length 9 with provider prefix
    m9_gsk = mask_api_key("gsk_12345")
    assert m9_gsk == "gs••••••••45"
    assert "k_123" not in m9_gsk

    m9_sk = mask_api_key("sk-123456")
    assert m9_sk == "sk••••••••56"

    # Length 10 & 12
    assert mask_api_key("1234567890") == "12••••••••90"
    assert mask_api_key("abcdefghijkl") == "ab••••••••kl"

    # Verify no more than 4 plaintext characters exposed for short keys
    for length in range(1, 13):
        key = "x" * length
        masked = mask_api_key(key)
        revealed_chars = len(masked.replace("•", ""))
        assert revealed_chars <= 4


@pytest.mark.parametrize("length", range(0, 26))
def test_secret_masking_lengths_entropy(length: int):
    """Test secret masking across all lengths from 0 to 25 characters."""
    key = "X" * length
    masked = mask_api_key(key)

    if length == 0:
        assert masked == "(not set)"
        return

    # Key length 1 to 8: 100% masked
    if length <= 8:
        assert masked == "••••••••"
        assert "X" not in masked
        return

    # Key length 9 to 12: 2 prefix, 2 suffix
    if length <= 12:
        assert masked.startswith("XX")
        assert masked.endswith("XX")
        assert "••••••••" in masked
        assert masked == "XX••••••••XX"
        exposed_chars = 4
        masked_chars = length - exposed_chars
        assert masked_chars >= 5
        return

    # Key length > 12: generic key exposes 4 prefix, 4 suffix
    assert masked.startswith("XXXX")
    assert masked.endswith("XXXX")
    assert "••••••••" in masked
    exposed_chars = 8
    masked_chars = length - exposed_chars
    assert masked_chars >= 5


@pytest.mark.parametrize(
    "prefix",
    ["AIza", "gsk_", "sk-", "custom_prefix_"],
)
def test_secret_masking_provider_prefixes_across_lengths(prefix: str):
    """Test known and custom provider prefixes across lengths from len(prefix) to 30."""
    for total_len in range(len(prefix), 35):
        key = prefix + ("a" * (total_len - len(prefix)))
        masked = mask_api_key(key)

        assert isinstance(masked, str)
        assert len(masked) > 0

        # If length <= 8: always completely masked
        if total_len <= 8:
            assert masked == "••••••••"
            assert prefix not in masked or total_len == 0
            continue

        # If length <= 12: 2 prefix, 2 suffix
        if total_len <= 12:
            assert masked == f"{key[:2]}••••••••{key[-2:]}"
            continue

        # If length > 12:
        if key.startswith("gsk_"):
            assert masked.startswith("gsk_••••••••")
            assert masked.endswith(key[-4:])
        elif key.startswith("sk-"):
            assert masked.startswith("sk-••••••••")
            assert masked.endswith(key[-4:])
        elif key.startswith("AIza"):
            assert masked.startswith("AIza••••••••")
            assert masked.endswith(key[-2:])
        else:
            assert masked.startswith(key[:4])
            assert masked.endswith(key[-4:])


def test_secret_masking_special_characters_and_unicode():
    """Adversarial stress test with special characters, unicode, control characters, and emojis."""
    cases = [
        # Whitespace variations
        ("", "(not set)"),
        ("   ", "(not set)"),
        ("\t\n\r", "(not set)"),
        (None, "(not set)"),
        # Short keys with punctuation and symbols
        ("!@#$", "••••••••"),
        ("!@#$%^&*", "••••••••"),
        ("~`_+=-{}[]:;", "~`••••••••:;"),  # len 12
        # Emojis and unicode
        ("🔑12345678🔥", "🔑1••••••••8🔥"),  # len 10
        ("αβγδεζηθικλμ", "αβ••••••••λμ"),  # len 12 Greek unicode
        ("AIzaSy🔥Secret12349z", "AIza••••••••9z"),
        ("gsk_🔑SecretKey_3a4b", "gsk_••••••••3a4b"),
        ("sk-🔑OpenAISecret1a2b", "sk-••••••••1a2b"),
        # Surrounding whitespace gets stripped
        ("  AIzaSyDummy12349z  ", "AIza••••••••9z"),
        ("  12345678  ", "••••••••"),
    ]

    for input_key, expected_masked in cases:
        result = mask_api_key(input_key)
        assert result == expected_masked, f"Failed for input {input_key!r}: got {result!r}, expected {expected_masked!r}"


def test_secret_masking_entropy_leakage_audit():
    """Mathematical entropy and leakage audit: ensure middle content NEVER leaks."""
    for l in range(9, 50):
        raw_key = "".join(chr(65 + (i % 26)) + str(i % 10) for i in range(l))[:l]
        masked = mask_api_key(raw_key)

        parts = masked.split("••••••••")
        assert len(parts) == 2, f"Masking separator missing or repeated in {masked}"
        prefix, suffix = parts[0], parts[1]

        assert raw_key.startswith(prefix)
        assert raw_key.endswith(suffix)

        middle_secret = raw_key[len(prefix) : len(raw_key) - len(suffix)]
        assert len(middle_secret) >= 5, f"At length {l}, masked middle secret is too short: {middle_secret!r}"
        assert middle_secret not in masked


@pytest.mark.parametrize(
    "unusual_key,expected_prefix",
    [
        ("hf_1234567890abcdef", "hf_1"),                  # HuggingFace token
        ("ghp_1234567890abcdef", "ghp_"),                 # GitHub PAT
        ("xoxb-1234567890-abcdef", "xoxb"),               # Slack Bot token
        ("sec_1234567890abcdef", "sec_"),                 # Generic token
        ("custom-long-api-key-9999", "cust"),             # Custom dash key
    ],
)
def test_unusual_prefixes(unusual_key, expected_prefix):
    masked = mask_api_key(unusual_key)
    assert masked.startswith(expected_prefix)
    assert "••••••••" in masked
    assert unusual_key not in masked


def test_leading_trailing_whitespace_stripped():
    raw = "   AIzaSyDummyTestKey12349z\t\n"
    masked = mask_api_key(raw)
    assert masked.startswith("AIza••••••••")
    assert masked.endswith("9z")
    assert "DummyTestKey" not in masked


def test_internal_whitespace_handling():
    raw = "sk-proj- 123 456 789 9z"
    masked = mask_api_key(raw)
    assert masked.startswith("sk-••••••••")
    assert masked.endswith("9z")
    assert raw not in masked


def test_secret_masking_extreme_length():
    """10,000 character secret does not crash or expose middle entropy."""
    huge_secret = "AIza" + "x" * 9994 + "9z"
    masked = mask_api_key(huge_secret)
    assert masked.startswith("AIza••••••••")
    assert masked.endswith("9z")
    assert len(masked) < 25


# ==============================================================================
# 11. Atomic Write Tempfile Cleanup Tests
# ==============================================================================


def test_atomic_write_tempfile_cleanup_on_write_failure(tmp_path: Path):
    """Verify temporary files are unlinked in finally block if write fails."""
    from unittest.mock import patch

    target_path = tmp_path / "config.json"
    mgr = ConfigManager(global_config_path=target_path)
    cfg = ChronosConfigFile(active_provider="gemini")

    real_tmp = tempfile.NamedTemporaryFile(
        mode="w",
        dir=tmp_path,
        prefix="config_",
        suffix=".tmp",
        delete=False,
    )
    real_tmp_path = Path(real_tmp.name)

    class FailingTmp:
        name = real_tmp.name
        def __enter__(self):
            return self
        def __exit__(self, exc_type, exc_val, exc_tb):
            real_tmp.close()
            return False
        def write(self, content):
            raise OSError("Simulated disk full")
        def flush(self):
            pass

    with patch("tempfile.NamedTemporaryFile", return_value=FailingTmp()):
        with pytest.raises(OSError, match="Simulated disk full"):
            mgr.save_file(target_path, cfg)

    assert not real_tmp_path.exists(), "Temporary file was not cleaned up on write failure!"


def test_atomic_write_cleanup_on_flush_error(tmp_path: Path):
    """Simulate an I/O error during tmp_file.flush()."""
    target_dir = tmp_path / "atomic_test_2"
    target_file = target_dir / "config.json"
    mgr = ConfigManager()

    orig_named_tmp = tempfile.NamedTemporaryFile

    def failing_tmp(*args, **kwargs):
        f = orig_named_tmp(*args, **kwargs)
        def bad_flush(*a, **k):
            raise IOError("Simulated flush hardware error")
        f.flush = bad_flush
        return f

    with patch("tempfile.NamedTemporaryFile", side_effect=failing_tmp):
        with pytest.raises(IOError, match="Simulated flush hardware error"):
            mgr._atomic_write_json(target_file, {"test": "data"})

    tmp_files = list(target_dir.glob("*.tmp"))
    assert tmp_files == [], f"Found orphaned temp files: {tmp_files}"
    assert not target_file.exists()


def test_atomic_write_cleanup_on_replace_permission_error(tmp_path: Path):
    """Simulate PermissionError during tmp_path.replace(file_path)."""
    target_dir = tmp_path / "atomic_test_3"
    target_dir.mkdir(parents=True, exist_ok=True)
    target_file = target_dir / "config.json"
    original_content = '{"original": "unmodified"}\n'
    target_file.write_text(original_content, encoding="utf-8")

    mgr = ConfigManager()

    def failing_replace(self, target):
        raise PermissionError("Simulated Access Denied during atomic replace")

    with patch.object(Path, "replace", failing_replace):
        with pytest.raises(PermissionError, match="Simulated Access Denied"):
            mgr._atomic_write_json(target_file, {"corrupted": "new_data"})

    tmp_files = list(target_dir.glob("*.tmp"))
    assert tmp_files == [], f"Found orphaned temp files: {tmp_files}"
    assert target_file.read_text(encoding="utf-8") == original_content


def test_atomic_write_stress_multiple_failures(tmp_path: Path):
    """Stress test 25 sequential simulated failures and verify zero tempfile accumulation."""
    target_dir = tmp_path / "atomic_stress"
    target_file = target_dir / "config.json"
    mgr = ConfigManager()

    for i in range(25):
        with patch.object(Path, "replace", side_effect=OSError(f"Failure #{i}")):
            with pytest.raises(OSError):
                mgr._atomic_write_json(target_file, {"iteration": i})

    tmp_files = list(target_dir.glob("*.tmp"))
    assert tmp_files == [], f"Orphaned temp files accumulated: {tmp_files}"


# ==============================================================================
# 12. Key Path Symmetry Tests (active_model and active_api_key)
# ==============================================================================


def test_config_manager_active_model_and_active_api_key_symmetry(clean_config_env):
    """Verify first-class symmetry for active_model and active_api_key in ConfigManager."""
    mgr = ConfigManager(global_config_path=clean_config_env["global_file"])

    # 1. Active provider symmetry
    mgr.set_key("active_provider", "groq")
    prov, origin = mgr.get_key("active_provider")
    assert prov == "groq"
    prov_alias, _ = mgr.get_key("provider")
    assert prov_alias == "groq"

    # 2. Active model get/set symmetry
    mod, mod_origin = mgr.get_key("active_model")
    assert mod == DEFAULT_MODELS["groq"]

    mgr.set_key("active_model", "llama-3.1-8b-instant")
    mod_updated, _ = mgr.get_key("active_model")
    assert mod_updated == "llama-3.1-8b-instant"
    mod_sibling, _ = mgr.get_key("model")
    assert mod_sibling == "llama-3.1-8b-instant"

    # 3. Active API key get/set symmetry
    key_val, _ = mgr.get_key("active_api_key")
    assert key_val is None

    mgr.set_key("active_api_key", "gsk_active_test_key_12345678")
    key_updated, key_origin = mgr.get_key("active_api_key")
    assert key_updated == "gsk_active_test_key_12345678"
    assert key_origin == "global"
    key_sibling, _ = mgr.get_key("api_key")
    assert key_sibling == "gsk_active_test_key_12345678"

    # 4. Unset active_api_key
    mgr.unset_key("active_api_key")
    key_after_unset, _ = mgr.get_key("active_api_key")
    assert key_after_unset is None

    # 5. Unset active_model resets to provider default
    mgr.unset_key("active_model")
    mod_after_unset, _ = mgr.get_key("active_model")
    assert mod_after_unset == DEFAULT_MODELS["groq"]


def test_cli_config_set_get_unset_active_model_and_active_api_key(clean_config_env):
    """Verify CLI set/get/unset commands with active_model and active_api_key."""
    runner.invoke(app, ["config", "provider", "groq"])

    # Set and get active_model
    set_model_res = runner.invoke(app, ["config", "set", "active_model", "llama-3.1-8b-instant"])
    assert set_model_res.exit_code == 0
    assert "Configuration updated" in set_model_res.output

    get_model_res = runner.invoke(app, ["config", "get", "active_model"])
    assert get_model_res.exit_code == 0
    assert "llama-3.1-8b-instant" in get_model_res.output

    # Set and get active_api_key
    set_key_res = runner.invoke(app, ["config", "set", "active_api_key", "gsk_test1234567890abcdef"])
    assert set_key_res.exit_code == 0
    assert "gsk_test1234567890abcdef" not in set_key_res.output

    get_key_res = runner.invoke(app, ["config", "get", "active_api_key"])
    assert get_key_res.exit_code == 0
    assert "••••••••" in get_key_res.output
    assert "test123456" not in get_key_res.output

    get_key_reveal = runner.invoke(app, ["config", "get", "active_api_key", "--reveal"])
    assert get_key_reveal.exit_code == 0
    assert "gsk_test1234567890abcdef" in get_key_reveal.output

    # Unset keys
    unset_key_res = runner.invoke(app, ["config", "unset", "active_api_key"])
    assert unset_key_res.exit_code == 0

    get_unset_key = runner.invoke(app, ["config", "get", "active_api_key"])
    assert "(not set)" in get_unset_key.output

    unset_model_res = runner.invoke(app, ["config", "unset", "active_model"])
    assert unset_model_res.exit_code == 0


def test_cli_overrides_active_model_and_active_api_key(clean_config_env):
    """Verify get_resolved_config respects active_model and active_api_key CLI overrides."""
    mgr = ConfigManager(global_config_path=clean_config_env["global_file"])
    mgr.set_active_provider("openai", scope="global")

    resolved = mgr.get_resolved_config(
        cli_overrides={
            "active_model": "o3-mini",
            "active_api_key": "sk-TestActiveKey123456",
        }
    )
    assert resolved.active_model == "o3-mini"
    assert resolved.active_api_key == "sk-TestActiveKey123456"
    assert resolved.source_origins["active_model"] == "cli"
    assert resolved.source_origins["active_api_key"] == "cli"


def test_key_symmetry_provider_switch_propagation():
    """Verify that switching active_provider dynamically shifts active_model and active_api_key."""
    mgr = ConfigManager()

    # Configure Gemini and Groq
    mgr.set_key("model.gemini", "gemini-custom-pro")
    mgr.set_key("api_key.gemini", "AIzaSyGeminiKey999")
    mgr.set_key("model.groq", "llama-custom-70b")
    mgr.set_key("api_key.groq", "gsk_groqsecretkey123")

    # Set active provider to gemini
    mgr.set_active_provider("gemini")
    assert mgr.get_key("active_model")[0] == "gemini-custom-pro"
    assert mgr.get_key("active_api_key")[0] == "AIzaSyGeminiKey999"

    # Set active provider to groq
    mgr.set_active_provider("groq")
    assert mgr.get_key("active_model")[0] == "llama-custom-70b"
    assert mgr.get_key("active_api_key")[0] == "gsk_groqsecretkey123"

    # Modify via active_model and active_api_key while groq is active
    mgr.set_key("active_model", "llama-groq-modified")
    mgr.set_key("active_api_key", "gsk_groq_modified_key")

    assert mgr.get_key("active_model")[0] == "llama-groq-modified"
    assert mgr.get_key("active_api_key")[0] == "gsk_groq_modified_key"
    assert mgr.get_key("model.groq")[0] == "llama-groq-modified"
    assert mgr.get_key("api_key.groq")[0] == "gsk_groq_modified_key"

    # Switch back to gemini - ensure Gemini remained unaffected
    mgr.set_active_provider("gemini")
    assert mgr.get_key("active_model")[0] == "gemini-custom-pro"
    assert mgr.get_key("active_api_key")[0] == "AIzaSyGeminiKey999"


def test_active_model_unset_precedence_shadowing_caveat(tmp_path: Path):
    """Document and stress-test the behavior of unset_key('active_model', scope='local')."""
    g_file = tmp_path / "g_conf.json"
    l_file = tmp_path / "l_conf.json"
    mgr = ConfigManager(global_config_path=g_file, local_config_path=l_file)

    # Global configured with non-default model
    mgr.set_active_provider("gemini", scope="global")
    mgr.set_model("gemini", "gemini-2.5-pro", scope="global")

    # Local configured with another model
    mgr.set_key("active_model", "gemini-1.5-flash", scope="local")
    val, origin = mgr.get_key("active_model")
    assert val == "gemini-1.5-flash"
    assert origin == "local"

    # Now unset local active_model
    mgr.unset_key("active_model", scope="local")
    val_after, origin_after = mgr.get_key("active_model")

    # Empirically verify that it was reset to default model with origin 'local'
    assert val_after == DEFAULT_MODELS["gemini"]
    assert origin_after == "local"


# ==============================================================================
# Interactive CLI Menu Tests (Milestone M3)
# ==============================================================================


def test_cli_config_provider_interactive_numeric_selection(clean_config_env):
    """Verify selecting provider via numeric choice in interactive menu."""
    res = runner.invoke(app, ["config", "provider"], input="2\n")
    assert res.exit_code == 0
    assert "Active provider set to 'groq'" in res.output
    cfg = get_config()
    assert cfg.active_provider == "groq"


def test_cli_config_provider_interactive_name_selection(clean_config_env):
    """Verify selecting provider by typing name directly into prompt."""
    res = runner.invoke(app, ["config", "provider"], input="OpenAI\n")
    assert res.exit_code == 0
    assert "Active provider set to 'openai'" in res.output
    cfg = get_config()
    assert cfg.active_provider == "openai"


def test_cli_config_provider_interactive_invalid_choice(clean_config_env):
    """Verify invalid numeric or string choice produces error exit."""
    res = runner.invoke(app, ["config", "provider"], input="99\n")
    assert res.exit_code != 0
    assert "Unsupported provider" in res.output


def test_cli_config_model_interactive_recommended_selection(clean_config_env):
    """Verify selecting recommended model via number."""
    runner.invoke(app, ["config", "provider", "gemini"])
    res = runner.invoke(app, ["config", "model"], input="2\n")
    assert res.exit_code == 0
    assert "Model for 'gemini' set to 'gemini-2.5-pro'" in res.output
    cfg = get_config()
    assert cfg.providers["gemini"].model == "gemini-2.5-pro"


def test_cli_config_model_interactive_custom_option(clean_config_env):
    """Verify selecting 'Custom model...' and providing custom name."""
    runner.invoke(app, ["config", "provider", "gemini"])
    # Option 5 is Custom model... for Gemini (recs: 1: gemini-1.5-pro, 2: gemini-2.5-pro, 3: gemini-2.0-flash, 4: gemini-1.5-flash)
    res = runner.invoke(app, ["config", "model"], input="5\nmy-custom-model-v1\n")
    assert res.exit_code == 0
    assert "Model for 'gemini' set to 'my-custom-model-v1'" in res.output
    cfg = get_config()
    assert cfg.providers["gemini"].model == "my-custom-model-v1"


def test_cli_config_model_interactive_with_provider_flag(clean_config_env):
    """Verify setting model for a different provider via -p flag interactively."""
    res = runner.invoke(app, ["config", "model", "-p", "groq"], input="1\n")
    assert res.exit_code == 0
    assert "Model for 'groq' set to 'llama-3.3-70b-versatile'" in res.output
    cfg = get_config()
    assert cfg.providers["groq"].model == "llama-3.3-70b-versatile"


@pytest.mark.parametrize("invalid_choice", ["99", "-1", "0", "-5"])
def test_cli_config_model_interactive_invalid_number(clean_config_env, invalid_choice: str):
    """Verify invalid numeric selection (out of range, negative, zero) produces error."""
    runner.invoke(app, ["config", "provider", "gemini"])
    res = runner.invoke(app, ["config", "model"], input=f"{invalid_choice}\n")
    assert res.exit_code != 0
    assert "Invalid selection" in res.output


# ==============================================================================
# 13. Boundary Quarantine & Evidence Protection Tests
# ==============================================================================


def test_filesystem_collector_drops_local_chronos_config(repo_with_sensitive_config):
    repo = repo_with_sensitive_config["repo_dir"]
    config_file = repo_with_sensitive_config["config_file"]
    secret_key = repo_with_sensitive_config["secret_key"]

    buffer = EvidenceBuffer()
    collector = FileSystemCollector(str(repo), buffer)

    # 1. Direct check on _is_ignored
    assert collector._is_ignored(config_file) is True
    assert collector._is_ignored(repo / ".chronos") is True
    assert collector._is_ignored(repo / ".chronos" / "sub" / "file.py") is True

    # 2. Simulate file events on .chronos/config.json
    created_event = FileCreatedEvent(str(config_file))
    collector._record_event(created_event)

    modified_event = FileModifiedEvent(str(config_file))
    collector._record_event(modified_event)

    # Buffer must be completely empty
    buffered = buffer.get_buffered_items()
    assert len(buffered) == 0

    # Verify legitimate source files ARE collected
    legit_file = repo / "main.py"
    collector._record_event(FileModifiedEvent(str(legit_file)))
    assert len(buffer.get_buffered_items()) == 1
    item = buffer.get_buffered_items()[0]
    assert secret_key not in str(item.payload)


def test_symlink_evasion_attack_blocked(repo_with_sensitive_config):
    repo = repo_with_sensitive_config["repo_dir"]
    config_file = repo_with_sensitive_config["config_file"]

    symlink_file = repo / "symlink_leak.py"
    try:
        symlink_file.symlink_to(config_file)
        has_symlink = True
    except OSError:
        has_symlink = False

    buffer = EvidenceBuffer()
    collector = FileSystemCollector(str(repo), buffer)

    if has_symlink:
        # The actual symlink pointing into .chronos must be recognized as ignored
        assert collector._is_ignored(symlink_file) is True
        collector._record_event(FileModifiedEvent(str(symlink_file)))
        assert len(buffer.get_buffered_items()) == 0

    # Also verify via mock to guarantee verification regardless of OS privileges
    mock_path = MagicMock(spec=Path)
    mock_path.parts = ("repo", "symlink_leak.py")
    mock_path.is_symlink.return_value = True
    mock_path.parents = []
    mock_path.resolve.return_value = config_file.resolve()
    assert collector._is_ignored(mock_path) is True


def test_retrieval_services_never_scans_local_chronos_config(repo_with_sensitive_config):
    repo = repo_with_sensitive_config["repo_dir"]
    config_file = repo_with_sensitive_config["config_file"]
    secret_key = repo_with_sensitive_config["secret_key"]

    services = RetrievalServices(
        workspace_path=repo, collection=MagicMock(), memory_store=MagicMock()
    )

    # 1. _is_safe_source_path must reject .chronos/config.json
    assert services._is_safe_source_path(config_file, repo) is False

    # 2. query_matched_source_paths must never return .chronos/config.json
    matches = services.query_matched_source_paths("config", repo)
    for m in matches:
        assert ".chronos" not in m

    # 3. source_evidence with explicit candidate pointing to .chronos/config.json
    evidence = services.source_evidence(
        file_paths=[".chronos/config.json", str(config_file)],
        query="AIzaSyBoundarySecretTargetKey9z",
        workspace_path=repo,
    )
    assert len(evidence) == 0
    for ev in evidence:
        assert secret_key not in str(ev)


def test_activity_synthesizer_filters_out_chronos_paths():
    porcelain_status = (
        " M .chronos/config.json\n"
        "?? .chronos/logs/chronos.log\n"
        " M chronos/cli.py\n"
        "?? .chronos/storage.db\n"
    )
    meaningful = ActivitySynthesizer._meaningful_paths_from_status(porcelain_status)

    assert ".chronos/config.json" not in meaningful
    assert not any(".chronos" in p for p in meaningful)
    assert meaningful == ["chronos/cli.py"]


# ==============================================================================
# 14. High-Contention Concurrency & Thread Integrity Tests
# ==============================================================================


def test_concurrent_multithreaded_writes_integrity(isolated_mgr):
    """Stress test concurrent writes across threads to the same config file."""
    mgr: ConfigManager = isolated_mgr["mgr"]
    global_file: Path = isolated_mgr["global_file"]

    providers = ["gemini", "groq", "openai", "mock"]
    errors = []

    def worker_write(idx: int):
        try:
            prov = providers[idx % len(providers)]
            mgr.set_active_provider(prov, scope="global")
            mgr.set_model(prov, f"custom-model-{idx}", scope="global")
        except Exception as e:
            errors.append(e)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(worker_write, i) for i in range(30)]
        concurrent.futures.wait(futures)

    assert len(errors) == 0, f"Concurrent writes produced unhandled errors: {errors}"

    assert global_file.exists()
    data = json.loads(global_file.read_text(encoding="utf-8"))
    assert "active_provider" in data
    assert data["active_provider"] in SUPPORTED_PROVIDERS

    cfg = mgr.load_file(global_file)
    assert isinstance(cfg, ChronosConfigFile)


def test_concurrent_readers_and_writers(isolated_mgr):
    """Stress test simultaneous readers and writers."""
    mgr: ConfigManager = isolated_mgr["mgr"]
    global_file: Path = isolated_mgr["global_file"]

    # Initial write
    mgr.set_active_provider("groq", scope="global")

    stop_flag = False
    read_results = []
    read_errors = []

    def reader_loop():
        while not stop_flag:
            try:
                res = mgr.get_resolved_config()
                read_results.append(res.active_provider)
            except Exception as e:
                read_errors.append(e)

    def writer_loop():
        for i in range(25):
            p = "gemini" if i % 2 == 0 else "groq"
            mgr.set_active_provider(p, scope="global")

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        read_futures = [executor.submit(reader_loop) for _ in range(4)]
        write_future = executor.submit(writer_loop)
        try:
            write_future.result()
        finally:
            stop_flag = True
        for rf in read_futures:
            rf.result()

    assert len(read_errors) == 0
    assert len(read_results) > 0
    for p in read_results:
        assert p in SUPPORTED_PROVIDERS



