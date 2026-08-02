"""Regression coverage for autonomous selective Git staging."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chronos.core.evidence.base import EvidenceBuffer
from chronos.core.llm.mock import MockProvider
from chronos.core.reasoning import ReasoningEngine
from chronos.core.synthesizer import ActivitySynthesizer
from chronos.memory.schema import MemoryStore


def test_runtime_only_status_yields_no_staging_paths() -> None:
    status = (
        "?? .chronos/chronos.db\n"
        "?? .pytest_cache/v/cache/nodeids\n"
        "?? package.egg-info/PKG-INFO\n"
        " M build/output.py\n"
    )
    assert ActivitySynthesizer._meaningful_paths_from_status(status) == []


def test_mixed_status_returns_only_source_paths() -> None:
    status = (
        "?? .chronos/chronos.db\n"
        " M chronos/core/synthesizer.py\n"
        "?? tests/test_selective_staging.py\n"
        "?? node_modules/library/index.js\n"
    )
    assert ActivitySynthesizer._meaningful_paths_from_status(status) == [
        "chronos/core/synthesizer.py",
        "tests/test_selective_staging.py",
    ]


def test_commit_stages_only_meaningful_paths(tmp_path, monkeypatch) -> None:
    calls: list[list[str]] = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return type("Result", (), {"stdout": "", "stderr": ""})()

    monkeypatch.setattr("chronos.core.synthesizer.subprocess.run", fake_run)
    with MemoryStore(str(tmp_path / "chronos.db")) as store:
        provider = MockProvider()
        synthesizer = ActivitySynthesizer(
            EvidenceBuffer(), store, provider, ReasoningEngine(store, provider)
        )
        assert synthesizer._commit_activity(
            "Selective stage", ["chronos/core/synthesizer.py", "tests/test_engine.py"]
        )

    assert calls == [
        [
            "git",
            "add",
            "--",
            "chronos/core/synthesizer.py",
            "tests/test_engine.py",
        ],
        ["git", "commit", "-m", "feat: Selective stage"],
    ]
