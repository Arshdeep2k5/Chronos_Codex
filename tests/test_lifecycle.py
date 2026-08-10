"""Lifecycle state tests for the project-local Chronos daemon manager."""

from __future__ import annotations

from pathlib import Path
import os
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


def test_mark_running_records_mode_and_buffered_count(tmp_path: Path, monkeypatch) -> None:
    manager = LifecycleManager(tmp_path)
    monkeypatch.setattr("chronos.core.lifecycle.os.getpid", lambda: 4321)

    manager.mark_running(mode="dry-run")
    manager.note_buffered_evidence(7)

    state = manager._read_state()
    assert state["mode"] == "dry-run"
    assert state["buffered_evidence_count"] == 7


def test_windows_liveness_probe_handles_live_and_missing_pids() -> None:
    """The Windows API probe avoids the unsupported os.kill(pid, 0) call."""
    if os.name != "nt":
        return

    assert LifecycleManager.is_pid_alive(os.getpid())
    assert not LifecycleManager.is_pid_alive(2_147_483_647)


def test_stop_handles_permission_error_without_traceback(tmp_path: Path, monkeypatch) -> None:
    """A daemon owned by another permission context should not crash lifecycle commands."""
    manager = LifecycleManager(tmp_path)
    manager.state_dir.mkdir(parents=True)
    manager.pid_path.write_text("12345", encoding="utf-8")
    manager._write_state({"status": "running", "pid": 12345})
    monkeypatch.setattr(manager, "is_pid_alive", lambda pid: True)

    def deny_signal(pid: int, signal_number: int) -> None:
        raise PermissionError

    monkeypatch.setattr("chronos.core.lifecycle.os.kill", deny_signal)

    assert manager.stop() is False
