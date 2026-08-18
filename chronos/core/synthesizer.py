"""Synthesize buffered evidence into activities and durable memory."""

from __future__ import annotations

import json
import logging
from pathlib import Path
import subprocess
import sys

from rich.console import Console

from chronos.core.evidence.base import EvidenceBuffer
from chronos.core.evidence.boundary import ActivityBoundaryDetector
from chronos.core.evidence.models import EngineeringActivity, EvidenceItem, EvidenceKind
from chronos.core.llm.consistency import ConsistencyEngine
from chronos.core.llm.provider import LLMProvider
from chronos.core.reasoning import ReasoningEngine
from chronos.memory.schema import MemoryStore

logger = logging.getLogger(__name__)
console = Console()
_SIGNIFICANT_FILE_BATCH_SIZE = 3
_RUNTIME_PATH_PARTS = {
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
_SYNTHESIS_PROMPT = """You synthesize raw developer-work evidence into one
engineering activity. Return exactly JSON: {"summary": "...", "intent_reasoning": "..."}.
Both fields must be concise, factual, and based only on supplied evidence.
Describe the engineering intent and rationale, not a list of files or events.
Use code context, changed symbols, and diffs when present to explain why the
work was necessary. Do not summarize activity as "modified X.py" or "updated
files" unless the evidence contains no stronger engineering fact."""
_MAX_GIT_DIFF_CHARS = 12_000


class ActivitySynthesizer:
    """Turn meaningful evidence batches into stored activities and memories.

    Synthesis is deliberately semantic rather than timer-only: an explicit MCP
    explanation or a detected Git commit forms an immediate activity boundary,
    while a sufficiently broad batch of file modifications is treated as a
    coherent unit of work. This preserves high-signal engineering intent while
    avoiding a database record for every individual filesystem event.
    """

    def __init__(
        self,
        buffer: EvidenceBuffer,
        db_store: MemoryStore,
        llm_provider: LLMProvider,
        reasoning_engine: ReasoningEngine,
        workspace_path: str = ".",
        commit_enabled: bool = False,
    ) -> None:
        self.buffer = buffer
        self.db_store = db_store
        self.llm_provider = llm_provider
        self.reasoning_engine = reasoning_engine
        self.workspace_path = Path(workspace_path).resolve()
        self.commit_enabled = commit_enabled

    def should_synthesize(self) -> bool:
        """Evaluate semantic boundaries before creating an engineering activity.
        Git commits and explicit reports seal meaningful units of work.
        This prevents noisy commits for isolated single-file edits.
        """
        return any(
            self._block_has_enough_evidence(block)
            for block in ActivityBoundaryDetector().detect_boundaries(
                self.buffer.get_buffered_items()
            )
        )

    @staticmethod
    def _block_has_enough_evidence(items: list[EvidenceItem]) -> bool:
        """Determine whether a task block has crossed a synthesis threshold."""
        if any(item.kind == EvidenceKind.EXPLICIT_EXPLANATION for item in items):
            return True
        if any(item.kind == EvidenceKind.GIT_COMMIT for item in items):
            return True
        modified_paths = {
            str(item.payload.get("path", ""))
            for item in items
            if item.kind == EvidenceKind.FILE_MODIFICATION and item.payload.get("path")
        }
        return len(modified_paths) >= _SIGNIFICANT_FILE_BATCH_SIZE

    def synthesize_activity(self) -> EngineeringActivity | None:
        """Synthesize every eligible semantic task block in the evidence buffer."""
        buffered_items = self.buffer.get_buffered_items()
        detector = ActivityBoundaryDetector()
        task_blocks = detector.detect_boundaries(buffered_items)
        eligible_blocks = [
            block for block in task_blocks if self._block_has_enough_evidence(block)
        ]
        if not eligible_blocks:
            return None
        meaningful_paths = self._meaningful_repository_paths()
        if meaningful_paths is None:
            return None
        if not meaningful_paths:
            self.buffer.clear_items(
                [item.id for block in eligible_blocks for item in block]
            )
            logger.info("No meaningful repository changes detected.")
            return None
        if self.commit_enabled and not self._tests_pass():
            return None

        last_activity: EngineeringActivity | None = None

        for items in eligible_blocks:

            provenance = (
                "ACTIVE_CAPTURE"
                if any(item.kind == EvidenceKind.EXPLICIT_EXPLANATION for item in items)
                else "INFERRED_INTENT"
            )
            files_affected = sorted(
                {
                    str(item.payload["path"])
                    for item in items
                    if isinstance(item.payload.get("path"), str)
                }
            )
            manifest = self._build_manifest(
                items, provenance, files_affected, meaningful_paths
            )

            try:
                response = self.llm_provider.extract_memories(
                    _SYNTHESIS_PROMPT, json.dumps(manifest)
                )
                result = json.loads(response)
                summary = result["summary"]
                intent_reasoning = result["intent_reasoning"]
                if not isinstance(summary, str) or not isinstance(intent_reasoning, str):
                    raise ValueError("summary and intent_reasoning must be strings")
            except Exception as exc:
                console.print(
                    f"[bold red]Chronos synthesis provider error:[/bold red] {exc}"
                )
                logger.exception("Unable to synthesize evidence activity")
                continue

            activity_payload = {
                "provenance": provenance,
                "files_affected": files_affected,
                "summary": summary,
                "intent_reasoning": intent_reasoning,
            }
            confidence = ConsistencyEngine.calculate_confidence(activity_payload, items)
            if self.commit_enabled and not self._commit_activity(summary, meaningful_paths):
                continue

            activity = EngineeringActivity(
                session_id=self._session_id(items),
                summary=summary,
                intent_reasoning=intent_reasoning,
                provenance=provenance,
                evidence_ids=[item.id for item in items],
                files_affected=files_affected,
            )
            self.db_store.save_activity(activity)
            self.reasoning_engine.derive_memories_from_activity(activity)
            self.buffer.clear_items(activity.evidence_ids)
            logger.info(
                "Synthesized activity %s with ECM confidence %.2f", activity.id, confidence
            )
            last_activity = activity

        return last_activity

    def _meaningful_repository_paths(self) -> list[str] | None:
        """Return filtered Git-status paths, excluding runtime artifacts."""
        try:
            result = subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=self.workspace_path,
                capture_output=True,
                text=True,
                check=True,
            )
        except (FileNotFoundError, subprocess.CalledProcessError) as exc:
            details = getattr(exc, "stderr", "") or str(exc)
            console.print(f"[bold red]Chronos Git status error:[/bold red] {details}")
            logger.warning("Unable to determine meaningful Git changes: %s", details)
            return None
        return self._meaningful_paths_from_status(result.stdout)

    def _has_meaningful_repository_changes(self) -> bool | None:
        """Retain the existing Boolean status check for callers and tests."""
        paths = self._meaningful_repository_paths()
        return None if paths is None else bool(paths)

    @staticmethod
    def _status_has_meaningful_changes(status_output: str) -> bool:
        """Return whether porcelain output contains a non-runtime project path."""
        return bool(ActivitySynthesizer._meaningful_paths_from_status(status_output))

    @staticmethod
    def _meaningful_paths_from_status(status_output: str) -> list[str]:
        """Extract the existing filtered repository paths from porcelain output."""
        paths: list[str] = []
        for line in status_output.splitlines():
            if len(line) < 4:
                continue
            path = line[3:].strip().strip('"').replace("\\", "/")
            if " -> " in path:
                path = path.rsplit(" -> ", 1)[-1]
            path_parts = set(part.lower() for part in path.split("/") if part)
            if path_parts.intersection(_RUNTIME_PATH_PARTS):
                continue
            if any(part.endswith(".egg-info") for part in path_parts):
                continue
            paths.append(path)
        return paths

    def _tests_pass(self) -> bool:
        """Run the workspace test suite and report failures without raising."""
        try:
            result = subprocess.run(
                ["pytest"],
                cwd=self.workspace_path,
                capture_output=True,
                text=True,
                check=False,
            )
        except FileNotFoundError:
            result = subprocess.run(
                [sys.executable, "-m", "pytest"],
                cwd=self.workspace_path,
                capture_output=True,
                text=True,
                check=False,
            )

        if result.returncode == 0:
            return True

        details = (result.stderr or result.stdout).strip()
        console.print(
            "[bold yellow]Chronos synthesis aborted: tests failed; evidence remains buffered.[/bold yellow]"
        )
        if details:
            logger.warning("Automatic test verification failed: %s", details)
        return False

    def _commit_activity(self, summary: str, meaningful_paths: list[str]) -> bool:
        """Stage the workspace and create the activity's autonomous Git commit."""
        meaningful_paths = [p for p in meaningful_paths if not p.startswith("-")]
        if not meaningful_paths:
            logger.info("No meaningful repository changes detected.")
            return True
        commit_message = f"feat: {summary.strip()}"
        try:
            subprocess.run(
                ["git", "add", "--", *meaningful_paths],
                cwd=self.workspace_path,
                capture_output=True,
                text=True,
                check=True,
            )
            subprocess.run(
                ["git", "commit", "-m", commit_message],
                cwd=self.workspace_path,
                capture_output=True,
                text=True,
                check=True,
            )
        except (FileNotFoundError, subprocess.CalledProcessError) as exc:
            stdout = getattr(exc, "stdout", "") or ""
            stderr = getattr(exc, "stderr", "") or ""
            details = "\n".join(
                part for part in ("Git stdout:\n" + stdout if stdout else "", "Git stderr:\n" + stderr if stderr else "") if part
            ) or str(exc)
            console.print(
                "[bold yellow]Chronos synthesis aborted: autonomous Git commit failed; "
                "evidence remains buffered.[/bold yellow]"
            )
            console.print(f"[yellow]{details}[/yellow]")
            logger.warning("Automatic Git commit failed: %s", details)
            return False
        return True

    def _build_manifest(
        self,
        items: list[EvidenceItem],
        provenance: str,
        files_affected: list[str],
        meaningful_paths: list[str],
    ) -> dict[str, object]:
        """Compile a bounded Evidence Manifest suitable for an LLM request."""
        MAX_PAYLOAD_CHARS = 25000
        truncation_note = {
            "note": "Further evidence truncated to fit LLM context limits."
        }
        normalized_payloads: list[dict[str, object]] = []
        for item in items:
            normalized_item = item.model_dump(mode="json")
            candidate = {
                "provenance": provenance,
                "files_affected": files_affected,
                "evidence": normalized_payloads + [normalized_item],
            }
            if len(json.dumps(candidate)) > MAX_PAYLOAD_CHARS:
                while normalized_payloads and len(
                    json.dumps(
                        {
                            "provenance": provenance,
                            "files_affected": files_affected,
                            "evidence": normalized_payloads + [truncation_note],
                        }
                    )
                ) > MAX_PAYLOAD_CHARS:
                    normalized_payloads.pop()
                normalized_payloads.append(truncation_note)
                break
            normalized_payloads.append(normalized_item)
        return {
            "provenance": provenance,
            "files_affected": files_affected,
            "evidence": normalized_payloads,
            "git_diff": self._filtered_git_diff(meaningful_paths),
        }

    def _filtered_git_diff(self, meaningful_paths: list[str]) -> str:
        """Return a bounded diff for already-approved source paths only."""
        if not meaningful_paths:
            return ""
        try:
            result = subprocess.run(
                ["git", "diff", "--no-ext-diff", "--unified=3", "--", *meaningful_paths],
                cwd=self.workspace_path,
                capture_output=True,
                text=True,
                check=False,
            )
        except OSError:
            return ""
        diff = result.stdout
        if len(diff) <= _MAX_GIT_DIFF_CHARS:
            return diff
        return (
            diff[:_MAX_GIT_DIFF_CHARS]
            + "\n[Further Git diff content truncated for LLM context.]"
        )

    @staticmethod
    def _session_id(items: list[EvidenceItem]) -> str:
        """Use collector-provided session metadata when present, else default."""
        for item in items:
            session_id = item.payload.get("session_id")
            if isinstance(session_id, str) and session_id:
                return session_id
        return "default_session"
