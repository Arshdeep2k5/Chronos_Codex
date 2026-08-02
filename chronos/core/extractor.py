"""Convert raw Git commit context into validated engineering memories."""

from __future__ import annotations

import json
import logging

from pydantic import ValidationError

from chronos.core.archaeology import RawCommitContext
from chronos.core.llm.provider import LLMProvider
from chronos.memory.models import EngineeringMemory, Evidence, normalize_memory_type
from chronos.utils.prompts import EXTRACTION_PROMPT

logger = logging.getLogger(__name__)


class MemoryExtractor:
    """Use an LLM provider to extract validated memory from Git commits."""

    def __init__(self, llm_provider: LLMProvider) -> None:
        self.llm_provider = llm_provider

    def process_commit(self, commit: RawCommitContext) -> list[EngineeringMemory]:
        """Extract valid engineering memories from one commit.

        Invalid provider JSON or individual malformed memory records are logged
        and skipped so that a single bad response cannot stop repository mining.
        """
        formatted_commit = self._format_commit(commit)
        raw_response = self.llm_provider.extract_memories(
            EXTRACTION_PROMPT, formatted_commit
        )

        try:
            payload = json.loads(raw_response)
        except json.JSONDecodeError:
            logger.warning("Skipping commit %s: LLM returned invalid JSON", commit.commit_hash)
            return []

        if not isinstance(payload, dict) or not isinstance(payload.get("memories"), list):
            logger.warning(
                "Skipping commit %s: LLM response lacks a valid memories array",
                commit.commit_hash,
            )
            return []

        memories: list[EngineeringMemory] = []
        for item in payload["memories"]:
            try:
                if not isinstance(item, dict):
                    raise ValueError("memory entry must be a JSON object")

                memory_type = normalize_memory_type(item.get("type"))
                if memory_type is None:
                    raise ValueError("memory type is not supported")
                memory = EngineeringMemory(
                    type=memory_type,
                    statement=item["statement"],
                    confidence_score=item["confidence_score"],
                    evidence=Evidence(
                        commit_hash=commit.commit_hash,
                        files_affected=list(commit.diffs.keys()),
                        source_type="commit",
                    ),
                )
            except (KeyError, TypeError, ValueError, ValidationError) as exc:
                logger.warning(
                    "Skipping malformed memory from commit %s: %s",
                    commit.commit_hash,
                    exc,
                )
                continue
            memories.append(memory)

        return memories

    @staticmethod
    def _format_commit(commit: RawCommitContext) -> str:
        """Render a commit and all file patches for the extraction prompt."""
        sections = [
            f"Commit: {commit.commit_hash}",
            f"Author: {commit.author}",
            f"Date: {commit.date}",
            "Commit message:",
            commit.message,
            "File diffs:",
        ]
        for file_path, diff_text in commit.diffs.items():
            sections.extend((f"--- {file_path} ---", diff_text))

        if not commit.diffs:
            sections.append("(No parent diff is available for this commit.)")
        return "\n".join(sections)
