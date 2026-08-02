"""Compact Markdown rendering for structured Chronos context."""

from __future__ import annotations

from collections import defaultdict

from chronos.core.context_engine import ContextResult


class ContextRenderer:
    """Render selected memory objects into concise grouped Markdown."""

    @staticmethod
    def render_to_markdown(result: ContextResult) -> str:
        """Render canonical facts together with directly attributable evidence."""
        groups: dict[str, list[str]] = defaultdict(list)
        for memory in result.memories:
            provenance = memory.evidence.source_type
            files = ", ".join(memory.evidence.files_affected)
            suffix = f" — {provenance}" + (f"; {files}" if files else "")
            groups[memory.type.value.upper()].append(f"- {memory.statement}{suffix}")
        blocks = [f"## {kind}\n" + "\n".join(items) for kind, items in groups.items()]

        if result.evidence.activities:
            timeline = []
            for activity in sorted(result.evidence.activities, key=lambda item: item.created_at):
                files = ", ".join(activity.files_affected) or "no file evidence"
                timeline.append(
                    f"- **{activity.summary}** — {activity.intent_reasoning} "
                    f"_(inferred activity; {activity.provenance}; {files})_"
                )
            blocks.append("## ENGINEERING ACTIVITY TIMELINE\n" + "\n".join(timeline))

        if result.evidence.relationships:
            blocks.append(
                "## RELATED COMPONENTS\n"
                + "\n".join(f"- `{edge}`" for edge in result.evidence.relationships)
            )

        if result.evidence.source_evidence:
            source_blocks = []
            for source in result.evidence.source_evidence:
                symbols = ", ".join(source.symbols) or "no declared symbols detected"
                source_blocks.append(
                    f"### `{source.file_path}`\n"
                    f"Symbols: {symbols}\n"
                    "```text\n"
                    f"{source.snippet}\n"
                    "```"
                )
            blocks.append("## SOURCE EVIDENCE\n" + "\n\n".join(source_blocks))

        if result.evidence.git_evidence:
            git_blocks = []
            for evidence in result.evidence.git_evidence:
                files = ", ".join(evidence.files_affected) or "no affected files recorded"
                block = (
                    f"### `{evidence.commit_hash[:8]}` — {evidence.message}\n"
                    f"Direct Git evidence: {evidence.author}; {evidence.date}; {files}"
                )
                if evidence.diff_excerpt:
                    block += f"\n```diff\n{evidence.diff_excerpt}\n```"
                git_blocks.append(block)
            blocks.append("## GIT EVIDENCE\n" + "\n\n".join(git_blocks))

        if result.warnings:
            blocks.append("\n".join(f"> {warning}" for warning in result.warnings))
        return "\n\n".join(blocks)
