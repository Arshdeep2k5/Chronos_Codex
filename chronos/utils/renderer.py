"""Compact Markdown rendering for structured Chronos context."""

from __future__ import annotations

from collections import defaultdict

from chronos.core.context_engine import ContextResult


class ContextRenderer:
    """Render selected memory objects into concise grouped Markdown."""

    @staticmethod
    def render_to_markdown(result: ContextResult) -> str:
        groups: dict[str, list[str]] = defaultdict(list)
        for memory in result.memories:
            provenance = memory.evidence.source_type
            files = ", ".join(memory.evidence.files_affected)
            suffix = f" — {provenance}" + (f"; {files}" if files else "")
            groups[memory.type.value.upper()].append(f"- {memory.statement}{suffix}")
        blocks = [f"## {kind}\n" + "\n".join(items) for kind, items in groups.items()]
        if result.warnings:
            blocks.append("\n".join(f"> {warning}" for warning in result.warnings))
        return "\n\n".join(blocks)
