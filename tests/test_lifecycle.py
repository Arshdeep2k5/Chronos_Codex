"""Lifecycle state tests for the project-local Chronos daemon manager."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chronos.core.lifecycle import LifecycleManager


def test_state_creation_and_stale_pid_cleanup(tmp_path: Path, monkeypatch) -> None:
    manager = LifecycleManager(tmp_path)
    monkeypatch.setattr(manager, "is_pid_alive", lambda pid: pid == 12345)
    manager.state_dir.mkdir(parents=True)
    manager.pid_path.write_text("12345", encoding="utf-8")
    manager._write_state({"status": "running", "pid": 12345})
    assert manager.status()["running"]

    manager.pid_path.write_text("999999", encoding="utf-8")
    state = manager.status(clean_stale=True)
    assert not state["running"]
    assert not manager.pid_path.exists()
    assert manager._read_state()["status"] == "stopped"


def test_stop_reports_no_running_process(tmp_path: Path) -> None:
    assert not LifecycleManager(tmp_path).stop()


def test_status_recovers_from_non_object_state(tmp_path: Path) -> None:
    manager = LifecycleManager(tmp_path)
    manager.state_dir.mkdir(parents=True)
    manager.state_path.write_text("[]", encoding="utf-8")

    state = manager.status(clean_stale=True)

    assert state["running"] is False
    assert state["status"] == "stopped"
    assert manager._read_state()["status"] == "stopped"
