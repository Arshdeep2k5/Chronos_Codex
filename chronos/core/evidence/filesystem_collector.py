"""Watch a workspace and turn text-file changes into normalized evidence."""

from __future__ import annotations

from pathlib import Path
import re

from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

from .base import EvidenceBuffer, EvidenceCollector
from .models import EvidenceItem, EvidenceKind


class FileSystemCollector(EvidenceCollector):
    """Collect non-binary file modifications from a workspace recursively."""

    collector_id = "filesystem_collector"
    # Binary files and dependency/cache folders are excluded from collection.
    _IGNORED_DIRECTORIES = {
        ".chronos",
        ".git",
        ".mypy_cache",
        ".pytest_cache",
        ".venv",
        "__pycache__",
        "build",
        "dist",
        "node_modules",
        "venv",
    }
    _CONTEXT_EXTENSIONS = {
        ".c",
        ".cpp",
        ".go",
        ".java",
        ".js",
        ".md",
        ".py",
        ".rb",
        ".rs",
        ".ts",
        ".tsx",
    }
    _MAX_CONTEXT_CHARS = 3_000
    _MAX_SYMBOLS = 20

    def __init__(self, workspace_path: str, buffer: EvidenceBuffer) -> None:
        self.workspace_path = Path(workspace_path).resolve()
        if not self.workspace_path.is_dir():
            raise ValueError(f"Workspace path does not exist or is not a directory: {workspace_path}")
        self.buffer = buffer
        self._observer = Observer()
        self._started = False

    def start(self) -> None:
        """Start the watchdog observer in its background thread."""
        if self._started:
            return
        self._observer.schedule(_WorkspaceEventHandler(self), str(self.workspace_path), recursive=True)
        self._observer.start()
        self._started = True

    def stop(self) -> None:
        """Stop and join the background watchdog observer."""
        if not self._started:
            return
        self._observer.stop()
        self._observer.join()
        self._started = False

    def _record_event(self, event: FileSystemEvent) -> None:
        """Normalize one eligible watchdog event and stage it in the buffer."""
        if event.is_directory or event.event_type not in {"created", "modified", "deleted", "moved"}:
            return

        event_path = getattr(event, "dest_path", None) or event.src_path
        path = Path(event_path)
        if self._is_ignored(path) or self._is_binary(path, event.event_type):
            return

        try:
            normalized_path = path.resolve().relative_to(self.workspace_path).as_posix()
        except ValueError:
            return

        payload: dict[str, object] = {
            "operation": event.event_type,
            "path": normalized_path,
        }
        if path.exists():
            stat = path.stat()
            payload.update({"size_bytes": stat.st_size, "modified_at": stat.st_mtime})
            preview, symbols = self._text_context(path)
            if preview:
                payload["content_preview"] = preview
            if symbols:
                payload["symbols"] = symbols

        self.buffer.add_item(
            EvidenceItem(
                collector_id=self.collector_id,
                kind=EvidenceKind.FILE_MODIFICATION,
                payload=payload,
            )
        )

    def _is_ignored(self, path: Path) -> bool:
        """Return whether the path is in an excluded workspace directory."""
        if any(
            part.lower() in self._IGNORED_DIRECTORIES or "pycache" in part.lower()
            for part in path.parts
        ):
            return True
        try:
            resolved_path = path.resolve()
            resolved_workspace = Path(self.workspace_path).resolve()
            rel = resolved_path.relative_to(resolved_workspace)
            if any(part.startswith(".") for part in rel.parts):
                return True
        except (ValueError, RuntimeError, OSError):
            return True
        try:
            if path.is_symlink() or any(p.is_symlink() for p in path.parents):
                try:
                    path.resolve().relative_to(Path(self.workspace_path).resolve())
                except ValueError:
                    return True
        except Exception:
            return True
        return False

    @staticmethod
    def _is_binary(path: Path, event_type: str) -> bool:
        """Skip deleted files and files containing a NUL byte in their header."""
        if event_type == "deleted" or not path.is_file():
            return False
        try:
            with path.open("rb") as file:
                return b"\x00" in file.read(8192)
        except OSError:
            return True

    @classmethod
    def _text_context(cls, path: Path) -> tuple[str, list[str]]:
        """Return bounded source context and declared symbols for relevant text files."""
        if path.suffix.lower() not in cls._CONTEXT_EXTENSIONS:
            return "", []
        try:
            with path.open("r", encoding="utf-8", errors="replace") as file:
                preview = file.read(cls._MAX_CONTEXT_CHARS)
        except OSError:
            return "", []

        symbols = re.findall(
            r"^\s*(?:async\s+def|def|class|function|interface|type)\s+([A-Za-z_]\w*)",
            preview,
            flags=re.MULTILINE,
        )
        return preview, symbols[: cls._MAX_SYMBOLS]


class _WorkspaceEventHandler(FileSystemEventHandler):
    """Adapt watchdog callbacks to a ``FileSystemCollector`` instance."""

    def __init__(self, collector: FileSystemCollector) -> None:
        super().__init__()
        self.collector = collector

    def on_any_event(self, event: FileSystemEvent) -> None:
        """Forward every relevant filesystem event for normalization."""
        self.collector._record_event(event)
