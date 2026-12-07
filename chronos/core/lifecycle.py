"""Project-local process state for the Chronos daemon."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import tempfile
from threading import RLock
import time

from filelock import FileLock, Timeout


class LifecycleManager:
    """Read, write, and clean up one project's Chronos daemon state."""

    def __init__(self, project_path: Path, version: str = "0.1.0") -> None:
        self.project_path = project_path.resolve()
        self.state_dir = self.project_path / ".chronos"
        self.state_path = self.state_dir / "state.json"
        self.pid_path = self.state_dir / "chronos.pid"
        self.lock_path = self.state_dir / "chronos.lock"
        self.version = version
        self._lock = RLock()
        self._file_lock: FileLock | None = None

    def acquire_lock(self, timeout: float = 0.1) -> None:
        """Acquire inter-process lock for daemon lifecycle."""
        self.state_dir.mkdir(parents=True, exist_ok=True)
        if self._file_lock is None:
            self._file_lock = FileLock(str(self.lock_path), timeout=timeout)
        if not self._file_lock.is_locked:
            self._file_lock.acquire(timeout=timeout)

    def release_lock(self) -> None:
        """Release inter-process daemon lock if held."""
        if self._file_lock is not None and self._file_lock.is_locked:
            try:
                self._file_lock.release()
            except Exception:
                pass

    def prepare_start(self) -> None:
        """Reject a second daemon or clean stale state before starting one."""
        self.state_dir.mkdir(parents=True, exist_ok=True)
        status = self.status(clean_stale=True)
        if status["running"]:
            raise RuntimeError(f"Chronos is already running (PID {status['pid']}).")
        try:
            self.acquire_lock(timeout=0.1)
        except Timeout:
            raise RuntimeError("Chronos is already running (file lock held).")

    def mark_running(self, mode: str = "collect") -> None:
        """Persist the current process as the running project daemon."""
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.pid_path.write_text(str(os.getpid()), encoding="utf-8")
        self._write_state(
            {
                "status": "running",
                "pid": os.getpid(),
                "started_at": datetime.now(timezone.utc).isoformat(),
                "project": self.project_path.name,
                "version": self.version,
                "mode": mode,
                "last_status": "Chronos started successfully.",
            }
        )

    def note_provider_mode(self, provider_mode: str) -> None:
        """Record which provider mode is currently active."""
        state = self._read_state()
        state["provider_mode"] = provider_mode
        state["provider_mode_at"] = datetime.now(timezone.utc).isoformat()
        self._write_state(state)

    def mark_stopped(self) -> None:
        """Persist a stopped state and remove the live PID marker."""
        state = self._read_state()
        state.update({"status": "stopped", "pid": None, "stopped_at": datetime.now(timezone.utc).isoformat()})
        self._write_state(state)
        self.pid_path.unlink(missing_ok=True)
        self.release_lock()

    def note_activity(self, summary: str) -> None:
        """Record the most recent committed activity for status reporting."""
        state = self._read_state()
        state["last_activity"] = summary
        state["last_activity_at"] = datetime.now(timezone.utc).isoformat()
        state["last_status"] = f"Latest synthesized activity: {summary}"
        self._write_state(state)

    def note_buffered_evidence(self, count: int) -> None:
        """Record the amount of buffered evidence seen by the daemon."""
        state = self._read_state()
        state["buffered_evidence_count"] = max(int(count), 0)
        state["buffered_evidence_at"] = datetime.now(timezone.utc).isoformat()
        self._write_state(state)

    def note_failure(self, message: str) -> None:
        """Record the last user-visible failure for diagnosis."""
        state = self._read_state()
        state["last_failure"] = message
        state["last_failure_at"] = datetime.now(timezone.utc).isoformat()
        state["last_status"] = message
        self._write_state(state)

    def status(self, clean_stale: bool = True) -> dict[str, object]:
        """Return persisted state plus liveness; remove stale PID files safely."""
        state = self._read_state()
        pid = self._read_pid()
        running = pid is not None and self.is_pid_alive(pid)
        stale = pid is not None and not running
        if stale and clean_stale:
            self.mark_stopped()
            state = self._read_state()
        state.update({"pid": pid if running else None, "running": running, "stale": stale})
        return state

    def stop(self, timeout_seconds: float = 10) -> bool:
        """Request graceful shutdown and wait until the daemon exits."""
        status = self.status(clean_stale=True)
        if not status["running"]:
            return False
        pid = int(status["pid"])
        if not self._verify_process_identity(pid):
            return False
        state = self._read_state()
        state["status"] = "stopping"
        self._write_state(state)
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            self.mark_stopped()
            return True
        except (PermissionError, OSError):
            return False
        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            if not self.is_pid_alive(pid):
                self.mark_stopped()
                return True
            time.sleep(0.1)
        return False

    @staticmethod
    def is_pid_alive(pid: int) -> bool:
        """Return whether a process exists without terminating or modifying it."""
        if pid <= 1:
            return False
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            process_query_limited_information = 0x1000
            still_active = 259
            handle = ctypes.windll.kernel32.OpenProcess(
                process_query_limited_information, False, pid
            )
            if not handle:
                return False
            try:
                exit_code = wintypes.DWORD()
                if not ctypes.windll.kernel32.GetExitCodeProcess(
                    handle, ctypes.byref(exit_code)
                ):
                    return False
                return exit_code.value == still_active
            finally:
                ctypes.windll.kernel32.CloseHandle(handle)
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    @staticmethod
    def _get_process_image(pid: int) -> str | None:
        if pid <= 1:
            return None
        if os.name == "nt":
            try:
                import ctypes
                from ctypes import wintypes

                handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
                if not handle:
                    return None
                try:
                    buf = ctypes.create_unicode_buffer(1024)
                    size = wintypes.DWORD(len(buf))
                    if ctypes.windll.kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
                        return buf.value
                    return None
                finally:
                    ctypes.windll.kernel32.CloseHandle(handle)
            except Exception:
                return None
        else:
            try:
                exe_link = Path(f"/proc/{pid}/exe")
                if exe_link.exists():
                    return str(exe_link.resolve())
            except Exception:
                pass
            return None

    def _verify_process_identity(self, pid: int) -> bool:
        """Verify target process PID > 1, is alive, and represents a Python/Chronos process."""
        if pid <= 1:
            return False
        if not self.is_pid_alive(pid):
            return False
        image = self._get_process_image(pid)
        if image is not None:
            image_lower = image.lower()
            if not ("python" in image_lower or "chronos" in image_lower):
                return False
        return True

    def _read_pid(self) -> int | None:
        try:
            pid = int(self.pid_path.read_text(encoding="utf-8").strip())
            if pid <= 1:
                return None
            return pid
        except (FileNotFoundError, ValueError):
            return None

    def _read_state(self) -> dict[str, object]:
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            data = None

        if isinstance(data, dict):
            return data

        return {"status": "stopped", "project": self.project_path.name, "version": self.version}

    def _write_state(self, state: dict[str, object]) -> None:
        with self._lock:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            content = json.dumps(state, indent=2).encode("utf-8")
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=self.state_dir,
                prefix="state_",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_file.write(content)
                tmp_path = Path(tmp_file.name)
            try:
                tmp_path.replace(self.state_path)
            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise

