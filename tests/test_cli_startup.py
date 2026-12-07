"""Unit and integration tests for Chronos CLI startup flow, onboarding, and mock alerts."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import pytest
import typer
from typer.testing import CliRunner

from chronos.cli import (
    app,
    _ensure_groq_api_key,
    _ensure_provider_credentials,
    _render_mock_warning_banner,
)
from chronos.config import ConfigManager, get_config
from chronos.core.llm.mock import MockProvider
from chronos.core.llm.provider import LLMProvider
from chronos.core.telemetry import ExecutionTelemetry, LLMResponse, TokenUsage

runner = CliRunner()


@pytest.fixture(autouse=True)
def clean_startup_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolate configuration files and environment for startup tests."""
    global_dir = tmp_path / "global_chronos"
    global_dir.mkdir(parents=True, exist_ok=True)
    global_cfg = global_dir / "config.json"

    repo_dir = tmp_path / "repo"
    repo_chronos = repo_dir / ".chronos"
    repo_chronos.mkdir(parents=True, exist_ok=True)
    local_cfg = repo_chronos / "config.json"

    monkeypatch.setenv("CHRONOS_CONFIG_DIR", str(global_dir))
    monkeypatch.setenv("CHRONOS_GLOBAL_CONFIG_PATH", str(global_cfg))
    monkeypatch.setenv("CHRONOS_LOCAL_CONFIG_PATH", str(local_cfg))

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
        "global_cfg": global_cfg,
        "local_cfg": local_cfg,
        "repo_dir": repo_dir,
    }


def test_ensure_groq_api_key_backward_compat(monkeypatch: pytest.MonkeyPatch):
    """Verify legacy shim _ensure_groq_api_key remains intact and functioning."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("chronos.cli.sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("typer.prompt", lambda *a, **kw: "gsk_compat_test_key")

    _ensure_groq_api_key()
    assert os.environ["GROQ_API_KEY"] == "gsk_compat_test_key"
    monkeypatch.delenv("GROQ_API_KEY", raising=False)


def test_run_starts_with_gemini_without_groq_prompt(clean_startup_env, monkeypatch: pytest.MonkeyPatch):
    """When Gemini credentials exist, startup proceeds without prompting for Groq key."""
    repo_dir = clean_startup_env["repo_dir"]
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSyTest123456789")

    # Call _ensure_provider_credentials directly: must succeed without raising or prompting
    _ensure_provider_credentials(repo_dir)

    cfg = get_config(repo_path=repo_dir)
    assert cfg.active_provider == "gemini"
    assert cfg.active_api_key == "AIzaSyTest123456789"


def test_run_starts_with_explicit_mock_without_prompt(clean_startup_env, monkeypatch: pytest.MonkeyPatch):
    """When mock provider is explicitly configured, startup proceeds without prompting."""
    repo_dir = clean_startup_env["repo_dir"]
    mgr = ConfigManager(global_config_path=clean_startup_env["global_cfg"])
    mgr.set_active_provider("mock", scope="global")

    _ensure_provider_credentials(repo_dir)

    cfg = get_config(repo_path=repo_dir)
    assert cfg.active_provider == "mock"
    assert cfg.source_origins.get("active_provider") == "global"


def test_run_missing_key_for_active_provider_prompts_interactive(clean_startup_env, monkeypatch: pytest.MonkeyPatch):
    """When active provider has no API key in interactive session, prompt for provider-specific key."""
    repo_dir = clean_startup_env["repo_dir"]
    mgr = ConfigManager(global_config_path=clean_startup_env["global_cfg"])
    mgr.set_active_provider("openai", scope="global")

    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("chronos.cli.sys.stdin.isatty", lambda: True)
    prompts_seen = []

    def mock_prompt(prompt_text, **kwargs):
        prompts_seen.append(prompt_text)
        return "sk-proj-testkey123456"

    monkeypatch.setattr("typer.prompt", mock_prompt)

    _ensure_provider_credentials(repo_dir)

    assert any("Openai" in p or "OpenAI" in p for p in prompts_seen)
    assert os.environ.get("OPENAI_API_KEY") == "sk-proj-testkey123456"
    cfg = get_config(repo_path=repo_dir)
    assert cfg.providers["openai"].api_key == "sk-proj-testkey123456"


def test_run_missing_key_for_active_provider_non_interactive_raises(clean_startup_env, monkeypatch: pytest.MonkeyPatch):
    """When active provider has no key in non-interactive session, raise BadParameter."""
    repo_dir = clean_startup_env["repo_dir"]
    mgr = ConfigManager(global_config_path=clean_startup_env["global_cfg"])
    mgr.set_active_provider("gemini", scope="global")

    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    monkeypatch.setattr("chronos.cli.sys.stdin.isatty", lambda: False)

    with pytest.raises(typer.BadParameter, match="GEMINI_API_KEY must be set"):
        _ensure_provider_credentials(repo_dir)


def test_run_first_run_non_interactive_raises(clean_startup_env, monkeypatch: pytest.MonkeyPatch):
    """On unconfigured first run in non-interactive session, raise BadParameter instructing setup."""
    repo_dir = clean_startup_env["repo_dir"]
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    monkeypatch.setattr("chronos.cli.sys.stdin.isatty", lambda: False)

    with pytest.raises(typer.BadParameter, match="No LLM provider credentials configured"):
        _ensure_provider_credentials(repo_dir)


def test_run_first_run_interactive_onboarding_wizard_gemini(clean_startup_env, monkeypatch: pytest.MonkeyPatch):
    """On unconfigured first run in interactive session, launch onboarding wizard and save config."""
    repo_dir = clean_startup_env["repo_dir"]
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("chronos.cli.sys.stdin.isatty", lambda: True)

    prompt_responses = [
        "1",                    # Step 1: Gemini
        "AIzaSyWizardKey123",   # Step 2: API key
        "2",                    # Step 3: Model 2 (gemini-2.5-pro)
    ]

    def mock_prompt(prompt_text, **kwargs):
        if prompt_responses:
            return prompt_responses.pop(0)
        return ""

    monkeypatch.setattr("typer.prompt", mock_prompt)

    _ensure_provider_credentials(repo_dir)

    cfg = get_config(repo_path=repo_dir)
    assert cfg.active_provider == "gemini"
    assert cfg.providers["gemini"].api_key == "AIzaSyWizardKey123"
    assert cfg.providers["gemini"].model == "gemini-2.5-pro"
    assert os.environ.get("GEMINI_API_KEY") == "AIzaSyWizardKey123"


def test_run_first_run_interactive_onboarding_wizard_mock(clean_startup_env, monkeypatch: pytest.MonkeyPatch):
    """On unconfigured first run, onboarding wizard can select Mock mode."""
    repo_dir = clean_startup_env["repo_dir"]
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("chronos.cli.sys.stdin.isatty", lambda: True)

    prompt_responses = [
        "4",  # Step 1: Mock
    ]

    def mock_prompt(prompt_text, **kwargs):
        if prompt_responses:
            return prompt_responses.pop(0)
        return ""

    monkeypatch.setattr("typer.prompt", mock_prompt)

    _ensure_provider_credentials(repo_dir)

    cfg = get_config(repo_path=repo_dir)
    assert cfg.active_provider == "mock"


def test_render_mock_warning_banner_content(capsys):
    """Verify _render_mock_warning_banner displays offline mode warning and instructions."""
    _render_mock_warning_banner()
    captured = capsys.readouterr()
    assert "MOCK MODE ACTIVE (OFFLINE)" in captured.out
    assert "Offline Mode Warning" in captured.out
    assert "MockProvider" in captured.out
    assert "chronos config provider" in captured.out
    assert "GEMINI_API_KEY" in captured.out
    assert "GROQ_API_KEY" in captured.out
    assert "OPENAI_API_KEY" in captured.out
    assert "[!]" in captured.out


def test_render_mock_warning_banner_cp1252_encoding_safety(monkeypatch: pytest.MonkeyPatch):
    """Verify _render_mock_warning_banner renders cleanly to a CP1252 stream without UnicodeEncodeError."""
    import io
    from rich.console import Console
    import chronos.cli as cli_module

    # Simulate a Windows CP1252 terminal stream with strict encoding error handling
    raw_buffer = io.BytesIO()
    cp1252_stream = io.TextIOWrapper(raw_buffer, encoding="cp1252", errors="strict")
    test_console = Console(file=cp1252_stream, force_terminal=False, color_system=None)
    monkeypatch.setattr(cli_module, "console", test_console)

    # Must execute and write to stream without raising UnicodeEncodeError
    _render_mock_warning_banner()
    cp1252_stream.flush()

    output_bytes = raw_buffer.getvalue()
    assert len(output_bytes) > 0
    decoded_text = output_bytes.decode("cp1252")
    assert "MOCK MODE ACTIVE (OFFLINE)" in decoded_text
    assert "chronos config provider" in decoded_text
    assert "[!]" in decoded_text


def test_ask_renders_mock_warning_banner_when_mock_active(clean_startup_env, monkeypatch: pytest.MonkeyPatch):
    """Verify chronos ask displays Mock warning banner when MockProvider is active."""
    repo_dir = clean_startup_env["repo_dir"]
    subprocess.run(["git", "init"], cwd=repo_dir, check=True, capture_output=True)
    monkeypatch.chdir(repo_dir)

    res = runner.invoke(app, ["ask", "Why was SQLite chosen?"])
    assert res.exit_code == 0
    assert "MOCK MODE ACTIVE (OFFLINE)" in res.output
    assert "chronos config provider" in res.output


def test_codex_renders_mock_warning_banner_when_mock_active(clean_startup_env, monkeypatch: pytest.MonkeyPatch):
    """Verify chronos codex displays Mock warning banner when MockProvider is active."""
    repo_dir = clean_startup_env["repo_dir"]
    subprocess.run(["git", "init"], cwd=repo_dir, check=True, capture_output=True)
    monkeypatch.chdir(repo_dir)

    res = runner.invoke(app, ["codex", "Implement memory store"])
    assert res.exit_code == 0
    assert "MOCK MODE ACTIVE (OFFLINE)" in res.output
    assert "chronos config provider" in res.output


def test_explain_renders_mock_warning_banner_when_mock_active(clean_startup_env, monkeypatch: pytest.MonkeyPatch):
    """Verify chronos explain displays Mock warning banner when MockProvider is active."""
    repo_dir = clean_startup_env["repo_dir"]
    subprocess.run(["git", "init"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@test.com"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "commit", "--allow-empty", "-m", "initial"], cwd=repo_dir, check=True, capture_output=True)
    monkeypatch.chdir(repo_dir)

    res = runner.invoke(app, ["explain", "nonexistent.py"])
    assert res.exit_code == 0
    assert "MOCK MODE ACTIVE (OFFLINE)" in res.output
    assert "chronos config provider" in res.output


def test_ensure_provider_credentials_empty_key_prompt_raises(clean_startup_env, monkeypatch: pytest.MonkeyPatch):
    """Verify empty API key entered interactively raises BadParameter."""
    repo_dir = clean_startup_env["repo_dir"]
    mgr = ConfigManager(global_config_path=clean_startup_env["global_cfg"])
    mgr.set_active_provider("gemini", scope="global")

    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("chronos.cli.sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("typer.prompt", lambda *args, **kwargs: "   ")

    with pytest.raises(typer.BadParameter, match="GEMINI_API_KEY must be set before starting Chronos in run mode"):
        _ensure_provider_credentials(repo_dir)


def test_run_first_run_interactive_onboarding_wizard_empty_key_fallback(
    clean_startup_env, monkeypatch: pytest.MonkeyPatch, capsys
):
    """When user selects provider in onboarding wizard but enters an empty API key, fall back to Mock mode."""
    repo_dir = clean_startup_env["repo_dir"]
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("chronos.cli.sys.stdin.isatty", lambda: True)

    prompt_responses = [
        "1",    # Step 1: Gemini
        "   ",  # Step 2: Empty API key
    ]

    def mock_prompt(prompt_text, **kwargs):
        if prompt_responses:
            return prompt_responses.pop(0)
        return ""

    monkeypatch.setattr("typer.prompt", mock_prompt)

    _ensure_provider_credentials(repo_dir)

    cfg = get_config(repo_path=repo_dir)
    assert cfg.active_provider == "mock"
    assert cfg.providers.get("gemini", None) is None or cfg.providers["gemini"].api_key is None
    captured = capsys.readouterr()
    assert "No API key entered. Falling back to Mock mode." in captured.out


def test_run_first_run_interactive_onboarding_wizard_custom_model(
    clean_startup_env, monkeypatch: pytest.MonkeyPatch
):
    """On unconfigured first run, onboarding wizard supports selecting custom model string."""
    repo_dir = clean_startup_env["repo_dir"]
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("chronos.cli.sys.stdin.isatty", lambda: True)

    # Gemini recommended models list has 4 models; option 5 is "Custom model name"
    prompt_responses = [
        "1",                                # Step 1: Gemini
        "AIzaSyCustomModelTest123",         # Step 2: API key
        "5",                                # Step 3: Option 5 (Custom model name)
        "custom-gemini-ultra-experimental", # Step 3b: Custom model string
    ]

    def mock_prompt(prompt_text, **kwargs):
        if prompt_responses:
            return prompt_responses.pop(0)
        return ""

    monkeypatch.setattr("typer.prompt", mock_prompt)

    _ensure_provider_credentials(repo_dir)

    cfg = get_config(repo_path=repo_dir)
    assert cfg.active_provider == "gemini"
    assert cfg.providers["gemini"].model == "custom-gemini-ultra-experimental"
    assert cfg.providers["gemini"].api_key == "AIzaSyCustomModelTest123"
    assert os.environ.get("GEMINI_API_KEY") == "AIzaSyCustomModelTest123"


def test_ensure_groq_api_key_when_stdin_is_none(monkeypatch: pytest.MonkeyPatch):
    """Verify _ensure_groq_api_key cleanly raises BadParameter without AttributeError when sys.stdin is None."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr("sys.stdin", None)
    monkeypatch.setattr("chronos.cli.sys.stdin", None)
    with pytest.raises(typer.BadParameter, match="GROQ_API_KEY must be set"):
        _ensure_groq_api_key()


def test_ensure_provider_credentials_when_stdin_is_none(clean_startup_env, monkeypatch: pytest.MonkeyPatch):
    """Verify _ensure_provider_credentials cleanly raises BadParameter without AttributeError when sys.stdin is None."""
    repo_dir = clean_startup_env["repo_dir"]
    monkeypatch.setattr("sys.stdin", None)
    monkeypatch.setattr("chronos.cli.sys.stdin", None)
    with pytest.raises(typer.BadParameter, match="No LLM provider credentials configured"):
        _ensure_provider_credentials(repo_dir)


def test_startup_openai_without_groq_prompt(clean_startup_env, monkeypatch: pytest.MonkeyPatch):
    """When OPENAI_API_KEY is present, startup proceeds with OpenAI without Groq prompt."""
    repo_dir = clean_startup_env["repo_dir"]
    monkeypatch.setenv("OPENAI_API_KEY", "sk-proj-validOpenAIKey123")

    _ensure_provider_credentials(repo_dir)

    cfg = get_config(repo_path=repo_dir)
    assert cfg.active_provider == "openai"
    assert cfg.active_api_key == "sk-proj-validOpenAIKey123"


def test_startup_groq_without_extra_prompts(clean_startup_env, monkeypatch: pytest.MonkeyPatch):
    """When GROQ_API_KEY is present, startup proceeds with Groq cleanly."""
    repo_dir = clean_startup_env["repo_dir"]
    monkeypatch.setenv("GROQ_API_KEY", "gsk_validGroqKey123")

    _ensure_provider_credentials(repo_dir)

    cfg = get_config(repo_path=repo_dir)
    assert cfg.active_provider == "groq"
    assert cfg.active_api_key == "gsk_validGroqKey123"


@pytest.mark.parametrize("prov", ["gemini", "groq", "openai"])
def test_startup_missing_key_for_active_provider_non_interactive_raises(
    prov: str, clean_startup_env, monkeypatch: pytest.MonkeyPatch
):
    """When active provider has no API key and session is non-interactive, fail with clean BadParameter."""
    repo_dir = clean_startup_env["repo_dir"]
    mgr = ConfigManager(global_config_path=clean_startup_env["global_cfg"])
    mgr.set_active_provider(prov, scope="global")

    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    monkeypatch.setattr("chronos.cli.sys.stdin.isatty", lambda: False)

    expected_var = f"{prov.upper()}_API_KEY"
    with pytest.raises(typer.BadParameter, match=f"{expected_var} must be set"):
        _ensure_provider_credentials(repo_dir)


def test_startup_interactive_onboarding_wizard_openai_flow(
    clean_startup_env, monkeypatch: pytest.MonkeyPatch
):
    """Verify onboarding wizard when user chooses OpenAI, inputs key, and selects model."""
    repo_dir = clean_startup_env["repo_dir"]
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("chronos.cli.sys.stdin.isatty", lambda: True)

    prompt_answers = [
        "3",                     # Step 1: OpenAI
        "sk-proj-wizardTestKey", # Step 2: API key
        "1",                     # Step 3: Model (gpt-4o)
    ]
    monkeypatch.setattr("typer.prompt", lambda *a, **kw: prompt_answers.pop(0))

    _ensure_provider_credentials(repo_dir)

    cfg = get_config(repo_path=repo_dir)
    assert cfg.active_provider == "openai"
    assert cfg.providers["openai"].api_key == "sk-proj-wizardTestKey"
    assert cfg.providers["openai"].model == "gpt-4o"
    assert os.environ.get("OPENAI_API_KEY") == "sk-proj-wizardTestKey"


def test_startup_interactive_onboarding_wizard_groq_flow(
    clean_startup_env, monkeypatch: pytest.MonkeyPatch
):
    """Verify onboarding wizard when user chooses Groq."""
    repo_dir = clean_startup_env["repo_dir"]
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("chronos.cli.sys.stdin.isatty", lambda: True)

    prompt_answers = [
        "2",                   # Step 1: Groq
        "gsk_wizardGroqKey",   # Step 2: API key
        "1",                   # Step 3: Model (llama-3.3-70b-versatile)
    ]
    monkeypatch.setattr("typer.prompt", lambda *a, **kw: prompt_answers.pop(0))

    _ensure_provider_credentials(repo_dir)

    cfg = get_config(repo_path=repo_dir)
    assert cfg.active_provider == "groq"
    assert cfg.providers["groq"].api_key == "gsk_wizardGroqKey"
    assert os.environ.get("GROQ_API_KEY") == "gsk_wizardGroqKey"


def test_startup_interactive_onboarding_invalid_provider_falls_back_to_gemini(
    clean_startup_env, monkeypatch: pytest.MonkeyPatch
):
    """Invalid provider selection in onboarding defaults to Gemini gracefully."""
    repo_dir = clean_startup_env["repo_dir"]
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("chronos.cli.sys.stdin.isatty", lambda: True)

    prompt_answers = [
        "99",                  # Invalid provider -> defaults to Gemini
        "AIzaFallbackKey",     # API key
        "1",                   # Default model
    ]
    monkeypatch.setattr("typer.prompt", lambda *a, **kw: prompt_answers.pop(0))

    _ensure_provider_credentials(repo_dir)

    cfg = get_config(repo_path=repo_dir)
    assert cfg.active_provider == "gemini"
    assert cfg.providers["gemini"].api_key == "AIzaFallbackKey"


def test_chronos_run_cli_non_interactive_missing_credentials_fails_cleanly(
    clean_startup_env, monkeypatch: pytest.MonkeyPatch
):
    """Invoking 'chronos run' in a non-interactive shell without credentials exits with code 1 and clean error."""
    repo_dir = clean_startup_env["repo_dir"]
    subprocess.run(["git", "init"], cwd=repo_dir, check=True, capture_output=True)
    monkeypatch.chdir(repo_dir)

    # In CliRunner, sys.stdin.isatty() is False
    res = runner.invoke(app, ["run"])
    assert res.exit_code == 1
    assert "No LLM provider credentials configured" in res.output
    # Ensure no unhandled python traceback was dumped
    assert "Traceback (most recent call last)" not in res.output


def test_onboarding_and_missing_key_prompt_hide_input():
    """Verify prompt calls for API keys enforce hide_input=True to prevent terminal echo."""
    import inspect
    from chronos.cli import _ensure_provider_credentials, _run_onboarding_wizard
    src_cred = inspect.getsource(_ensure_provider_credentials)
    src_wiz = inspect.getsource(_run_onboarding_wizard)

    assert "hide_input=True" in src_cred, "_ensure_provider_credentials must hide API key input"
    assert "hide_input=True" in src_wiz, "_run_onboarding_wizard must hide API key input"


def test_mock_warning_banner_suppressed_when_live_provider_configured(monkeypatch: pytest.MonkeyPatch):
    """Verify warning banner does NOT appear when a live provider (e.g. Gemini) is configured."""
    class FakeGeminiProvider(LLMProvider):
        model = "gemini-1.5-pro"
        last_telemetry = ExecutionTelemetry(
            provider="gemini",
            model="gemini-1.5-pro",
            tokens=TokenUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
            latency_seconds=0.75,
        )
        def answer_question(self, system_prompt: str, context: str, question: str) -> LLMResponse:
            return LLMResponse("Live Gemini answer", telemetry=self.last_telemetry)
        def extract_memories(self, *a, **k): return "{}"

    import chronos.cli
    monkeypatch.setattr(chronos.cli, "get_llm_provider", lambda *args, **kwargs: FakeGeminiProvider())

    res = runner.invoke(app, ["ask", "What is the architecture?"])
    assert res.exit_code == 0
    assert "MOCK MODE ACTIVE (OFFLINE)" not in res.output
    assert "Live Gemini answer" in res.output
    assert "gemini" in res.output.lower()
    assert "150" in res.output

