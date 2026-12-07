"""Unit and integration tests for Chronos CLI execution telemetry and context visibility."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import textwrap
import pytest
from typer.testing import CliRunner

from chronos.cli import app, _extract_execution_telemetry
from chronos.core.context_engine import ContextRequest, ContextResult
from chronos.core.llm.mock import MockProvider
from chronos.core.llm.provider import LLMProvider
from chronos.core.query import SupportingEvidence
from chronos.core.telemetry import (
    ContextTelemetry,
    ExecutionTelemetry,
    LLMResponse,
    TokenUsage,
    parse_context_telemetry,
)
from chronos.memory.models import EngineeringMemory, Evidence, MemoryType
from chronos.utils.renderer import ContextRenderer

runner = CliRunner()


@pytest.fixture(autouse=True)
def clean_telemetry_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolate repository and configuration environment for telemetry tests."""
    global_dir = tmp_path / "global_chronos"
    global_dir.mkdir(parents=True, exist_ok=True)
    global_cfg = global_dir / "config.json"

    repo_dir = tmp_path / "repo"
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "TelemetryTester"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "tester@chronos.local"], cwd=repo_dir, check=True, capture_output=True)

    dummy_file = repo_dir / "architecture.py"
    dummy_file.write_text("class Store:\n    pass\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "feat: initial store architecture decision using SQLite"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )

    monkeypatch.setenv("CHRONOS_CONFIG_DIR", str(global_dir))
    monkeypatch.setenv("CHRONOS_GLOBAL_CONFIG_PATH", str(global_cfg))
    monkeypatch.setenv("CHRONOS_PROVIDER", "mock")

    for key in ("GEMINI_API_KEY", "GROQ_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(key, raising=False)

    monkeypatch.chdir(repo_dir)

    return {
        "repo_dir": repo_dir,
        "global_cfg": global_cfg,
    }


def test_ask_renders_answer_and_telemetry_badge_without_context_by_default(clean_telemetry_env):
    """chronos ask should render answer and telemetry footer, but suppress raw context panel by default."""
    res = runner.invoke(app, ["ask", "Why was SQLite chosen?"])
    assert res.exit_code == 0
    assert "Chronos Answer" in res.output
    assert "Execution Telemetry" in res.output
    assert "Tokens:" in res.output
    assert "Latency:" in res.output
    # Raw context panel must NOT be displayed by default
    assert "Chronos Context" not in res.output


def test_ask_shows_context_with_show_context_flag(clean_telemetry_env):
    """chronos ask --show-context reveals the retrieved engineering context panel."""
    res = runner.invoke(app, ["ask", "Why was SQLite chosen?", "--show-context"])
    assert res.exit_code == 0
    assert "Chronos Answer" in res.output
    assert "Execution Telemetry" in res.output
    assert "Chronos Context" in res.output


def test_ask_shows_context_with_verbose_flag(clean_telemetry_env):
    """chronos ask -v / --verbose reveals the retrieved engineering context panel."""
    res = runner.invoke(app, ["ask", "Why was SQLite chosen?", "-v"])
    assert res.exit_code == 0
    assert "Chronos Answer" in res.output
    assert "Execution Telemetry" in res.output
    assert "Chronos Context" in res.output

    res_long = runner.invoke(app, ["ask", "Why was SQLite chosen?", "--verbose"])
    assert res_long.exit_code == 0
    assert "Chronos Context" in res_long.output


def test_codex_renders_telemetry_badge_without_context_by_default(clean_telemetry_env):
    """chronos codex should render output and telemetry badge, suppressing raw context by default."""
    res = runner.invoke(app, ["codex", "Implement SQLite connection helper"])
    assert res.exit_code == 0
    assert "Chronos-Enriched Codex Output" in res.output
    assert "Execution Telemetry" in res.output
    assert "Tokens:" in res.output
    assert "Latency:" in res.output
    assert "Chronos Context" not in res.output


def test_codex_shows_context_with_show_context_flag(clean_telemetry_env):
    """chronos codex --show-context reveals the retrieved engineering context panel."""
    res = runner.invoke(app, ["codex", "Implement SQLite connection helper", "--show-context"])
    assert res.exit_code == 0
    assert "Chronos-Enriched Codex Output" in res.output
    assert "Execution Telemetry" in res.output
    assert "Chronos Context" in res.output


def test_codex_shows_context_with_verbose_flag(clean_telemetry_env):
    """chronos codex -v reveals the retrieved engineering context panel."""
    res = runner.invoke(app, ["codex", "Implement SQLite connection helper", "-v"])
    assert res.exit_code == 0
    assert "Chronos Context" in res.output


def test_index_reports_mining_tokens_and_duration(clean_telemetry_env):
    """chronos index reports total mining tokens and elapsed indexing duration in Stage 4/4."""
    res = runner.invoke(app, ["index", "."])
    assert res.exit_code == 0
    assert "Stage 1/4:" in res.output
    assert "Stage 2/4:" in res.output
    assert "Stage 3/4:" in res.output
    assert "Stage 4/4:" in res.output
    assert "Finished indexing in" in res.output
    assert "Mining tokens:" in res.output
    assert re.search(r"Finished indexing in \d+\.\d+s", res.output)


def test_telemetry_badge_plain_string_double_resilience(clean_telemetry_env, monkeypatch: pytest.MonkeyPatch):
    """chronos ask handles string responses gracefully even when answer is a bare string without telemetry."""
    from chronos.core.llm.mock import MockProvider

    def fake_answer(*args, **kwargs):
        # Return plain python str instead of LLMResponse
        return "This is a plain string answer from a test double."

    monkeypatch.setattr(MockProvider, "answer_question", fake_answer)

    res = runner.invoke(app, ["ask", "What is the store design?"])
    assert res.exit_code == 0
    assert "This is a plain string answer from a test double." in res.output
    assert "Execution Telemetry" in res.output
    assert "Tokens:" in res.output


def test_context_renderer_render_telemetry_badge_unit():
    """Unit test ContextRenderer.render_telemetry_badge layout and formatting."""
    telem = ExecutionTelemetry(
        provider="gemini",
        model="gemini-1.5-pro",
        tokens=TokenUsage(prompt_tokens=420, completion_tokens=85, total_tokens=505),
        context=ContextTelemetry(retrieved_memories=4, files_count=2, git_diffs_count=1),
        latency_seconds=1.45,
    )
    panel = ContextRenderer.render_telemetry_badge(telem)
    assert panel.title == "[dim]Execution Telemetry[/dim]"


def test_context_renderer_render_context_panel_unit():
    """Unit test ContextRenderer.render_context_panel with string and ContextResult."""
    # Test with string
    p1 = ContextRenderer.render_context_panel("## DECISION\n- SQLite selected")
    assert p1.title == "Chronos Context"

    # Test with ContextResult
    cr = ContextResult(
        request=ContextRequest(operation="edit", prompt="test"),
        memories=[
            EngineeringMemory(
                type=MemoryType.DECISION,
                statement="SQLite chosen for zero-config persistence",
                confidence_score=0.9,
                evidence=Evidence(
                    commit_hash="abc12345",
                    source_type="git_commit",
                    files_affected=["db.py"],
                ),
            )
        ],
        evidence=SupportingEvidence(),
        warnings=[],
    )
    p2 = ContextRenderer.render_context_panel(cr, title="Custom Title")
    assert p2.title == "Custom Title"


def test_ask_combined_flags_idempotency(clean_telemetry_env):
    """Verify passing both --show-context and -v does not crash or double-render abnormally."""
    res = runner.invoke(app, ["ask", "Why was SQLite chosen?", "--show-context", "-v"])
    assert res.exit_code == 0
    assert "Chronos Answer" in res.output
    assert "Chronos Context" in res.output
    assert res.output.count("Chronos Context") == 1


def test_telemetry_resilience_zero_tokens_mock_provider():
    """Verify telemetry badge renders cleanly with zero tokens (MockProvider standard)."""
    from rich.console import Console

    telemetry = ExecutionTelemetry(
        provider="mock",
        model="mock-deterministic",
        tokens=TokenUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
        context=ContextTelemetry(retrieved_memories=0, files_count=0, git_diffs_count=0),
        latency_seconds=0.0,
    )
    panel = ContextRenderer.render_telemetry_badge(telemetry)
    c = Console(record=True, width=120)
    c.print(panel)
    output = " ".join(c.export_text().split())
    assert "mock" in output
    assert "0 total" in output
    assert "0 memories, 0 files, 0 diffs" in output
    assert "0.00s" in output


def test_telemetry_resilience_high_latency_and_large_tokens():
    """Stress-test telemetry badge with extreme latency and millions of tokens."""
    from rich.console import Console

    telemetry = ExecutionTelemetry(
        provider="gemini",
        model="gemini-1.5-pro",
        tokens=TokenUsage(
            prompt_tokens=1_250_000,
            completion_tokens=350_000,
            total_tokens=1_600_000,
        ),
        context=ContextTelemetry(
            retrieved_memories=999,
            files_count=450,
            git_diffs_count=88,
        ),
        latency_seconds=86400.1234,  # ~24 hours
    )
    panel = ContextRenderer.render_telemetry_badge(telemetry)
    c = Console(record=True, width=160)
    c.print(panel)
    output = c.export_text()
    assert "1,600,000 total" in output
    assert "1,250,000 prompt" in output
    assert "350,000 completion" in output
    assert "999 memories" in output
    assert "86400.12s" in output


def test_telemetry_resilience_none_fields_and_missing_metrics():
    """Verify ContextRenderer.render_telemetry_badge handles None tokens or None context objects."""
    from rich.console import Console

    class BareTelemetry:
        provider = "custom"
        model = "v1"
        tokens = None
        context = None
        latency_seconds = 0.5

    panel = ContextRenderer.render_telemetry_badge(BareTelemetry())  # type: ignore
    c = Console(record=True, width=120)
    c.print(panel)
    output = " ".join(c.export_text().split())
    assert "custom" in output
    assert "0 total" in output
    assert "0 memories, 0 files, 0 diffs" in output
    assert "0.50s" in output


def test_extract_execution_telemetry_with_context_fallback():
    """Verify _extract_execution_telemetry populates context evidence counts from ContextResult."""
    cr = ContextResult(
        request=ContextRequest(operation="edit", prompt="test"),
        memories=[
            EngineeringMemory(
                type=MemoryType.DECISION,
                statement="Decision 1",
                confidence_score=0.9,
                evidence=Evidence(commit_hash="h1", source_type="git_commit", files_affected=["a.py"]),
            ),
            EngineeringMemory(
                type=MemoryType.CONSTRAINT,
                statement="Constraint 1",
                confidence_score=0.8,
                evidence=Evidence(commit_hash="h2", source_type="git_commit", files_affected=["b.py"]),
            ),
        ],
        evidence=SupportingEvidence(),
        warnings=[],
    )
    rendered = ContextRenderer.render_to_markdown(cr)

    class DummyProvider(LLMProvider):
        last_telemetry = None
        def answer_question(self, *a, **k): return LLMResponse("ok")
        def extract_memories(self, *a, **k): return "{}"

    dummy_prov = DummyProvider()
    resp = "plain string"

    telem = _extract_execution_telemetry(resp, dummy_prov, context=cr, rendered_context=rendered)
    assert telem.context.retrieved_memories == 2


def test_parse_context_telemetry_adversarial_markdown():
    """Verify parse_context_telemetry handles malformed, empty, and unusual markdown input."""
    # 1. Empty string
    t_empty = parse_context_telemetry("")
    assert t_empty.retrieved_memories == 0
    assert t_empty.files_count == 0
    assert t_empty.git_diffs_count == 0

    # 2. None or non-string
    t_none = parse_context_telemetry(None)  # type: ignore
    assert t_none.retrieved_memories == 0

    # 3. Canonical unindented Markdown as produced by ContextRenderer
    canonical = textwrap.dedent("""
    Random prefix text
    ## DECISION
    - Decision A
    - Decision B
    ## CONSTRAINT
    - Constraint C
    ## FAILURE
    - Failure D
    ## PATTERN
    - Pattern E
    ## UNKNOWN SECTION
    - Should not count as memory
    ## SOURCE EVIDENCE
    ### `src/main.py`
    Some code snippet
    ### `config/settings.json`
    Config snippet
    ```diff
    - old line
    + new line
    ```
    ```diff
    @@ -1,2 +1,2 @@
    ```
    """).strip()
    t_parsed = parse_context_telemetry(canonical)
    assert t_parsed.retrieved_memories == 5
    assert t_parsed.files_count == 2
    assert t_parsed.git_diffs_count == 2


def test_adversarial_vulnerability_none_context_on_telemetry():
    """Adversarial stress-test: verify _extract_execution_telemetry behavior when telemetry.context is None.
    
    Demonstrates that duck-typed objects lacking a non-None .context trigger AttributeError,
    identifying that _extract_execution_telemetry assumes telemetry.context is a ContextTelemetry instance.
    """
    class BadTelemetry:
        provider = "mock"
        model = "mock"
        context = None
        tokens = TokenUsage()
        latency_seconds = 0.1

    resp = LLMResponse("test", telemetry=BadTelemetry())  # type: ignore
    prov = MockProvider()
    with pytest.raises(AttributeError, match="'NoneType' object has no attribute 'retrieved_memories'"):
        _extract_execution_telemetry(resp, prov)


def test_adversarial_vulnerability_none_latency_seconds_on_telemetry():
    """Adversarial stress-test: verify render_telemetry_badge behavior when latency_seconds is None.
    
    Demonstrates that telemetry with latency_seconds=None triggers TypeError during format string interpolation.
    """
    class BadTelemetry:
        provider = "mock"
        model = "mock"
        context = ContextTelemetry()
        tokens = TokenUsage()
        latency_seconds = None

    with pytest.raises(TypeError, match="unsupported format string"):
        ContextRenderer.render_telemetry_badge(BadTelemetry())  # type: ignore


def test_index_stage_4_mining_token_accumulation_and_elapsed_time(monkeypatch: pytest.MonkeyPatch, clean_telemetry_env):
    """Verify chronos index accumulates tokens across multiple commits in Stage 4/4."""
    repo_dir = clean_telemetry_env["repo_dir"]

    # Create additional commits
    for i in range(1, 4):
        f = repo_dir / f"module_{i}.py"
        f.write_text(f"def func_{i}(): pass\n", encoding="utf-8")
        subprocess.run(["git", "add", "."], cwd=repo_dir, check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", f"feat: add module {i} with decision"], cwd=repo_dir, check=True, capture_output=True)

    # Instrument provider to simulate token accumulation during memory extraction
    call_count = 0
    class InstrumentedTestProvider(MockProvider):
        def extract_memories(self, system_prompt: str, content: str) -> str:
            nonlocal call_count
            call_count += 1
            # Simulate 120 prompt tokens, 30 completion tokens per commit
            self.last_telemetry = ExecutionTelemetry(
                provider="mock",
                model="mock",
                tokens=TokenUsage(prompt_tokens=120, completion_tokens=30, total_tokens=150),
                latency_seconds=0.05,
            )
            payload = {
                "memories": [
                    {
                        "type": "decision",
                        "statement": f"Simulated memory {call_count}",
                        "confidence_score": 0.9,
                        "rationale": "Testing accumulation",
                    }
                ]
            }
            return json.dumps(payload)

    instrumented = InstrumentedTestProvider()
    import chronos.cli
    monkeypatch.setattr(chronos.cli, "get_llm_provider", lambda *a, **k: instrumented)

    res = runner.invoke(app, ["index", "."])
    assert res.exit_code == 0
    assert call_count >= 4  # Total commits mined

    # Check Stage 4/4 output
    clean_output = " ".join(res.output.split())
    assert "Stage 4/4:" in clean_output
    assert "Finished indexing in" in clean_output
    assert "Mining tokens:" in clean_output

    # Check that accumulated tokens match call_count * tokens
    expected_prompt = call_count * 120
    expected_completion = call_count * 30
    expected_total = call_count * 150

    assert f"{expected_prompt:,} prompt" in clean_output
    assert f"{expected_completion:,} completion" in clean_output
    assert f"{expected_total:,} total" in clean_output

    # Verify elapsed time regex matches non-negative float
    match = re.search(r"Finished indexing in (\d+\.\d+)s", res.output)
    assert match is not None
    elapsed_val = float(match.group(1))
    assert elapsed_val >= 0.0

