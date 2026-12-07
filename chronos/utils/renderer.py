"""Compact Markdown rendering for structured Chronos context."""

from __future__ import annotations

import re
from collections import defaultdict

from rich.panel import Panel
from rich.table import Table

from chronos.core.context_engine import ContextResult
from chronos.core.telemetry import ExecutionTelemetry


class ContextRenderer:
    """Render selected memory objects into concise grouped Markdown."""

    @staticmethod
    def _fence_for(text: str) -> str:
        runs = [len(m.group(0)) for m in re.finditer(r"`+", text)]
        max_run = max(runs) if runs else 0
        return "`" * max(3, max_run + 1)

    @staticmethod
    def _sanitize_snippet(text: str) -> str:
        """Neutralize leading markdown header markers in untrusted code excerpts."""
        return re.sub(r"(?m)^(#+)", r"\\\1", text)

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
                clean_snippet = ContextRenderer._sanitize_snippet(source.snippet)
                fence = ContextRenderer._fence_for(clean_snippet)
                source_blocks.append(
                    f"### `{source.file_path}`\n"
                    f"Symbols: {symbols}\n"
                    f"{fence}text\n"
                    f"{clean_snippet}\n"
                    f"{fence}"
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
                    clean_diff = ContextRenderer._sanitize_snippet(evidence.diff_excerpt)
                    fence = ContextRenderer._fence_for(clean_diff)
                    block += f"\n{fence}diff\n{clean_diff}\n{fence}"
                git_blocks.append(block)
            blocks.append("## GIT EVIDENCE\n" + "\n\n".join(git_blocks))

        if result.warnings:
            blocks.append("\n".join(f"> {warning}" for warning in result.warnings))
        return "\n\n".join(blocks)

    @staticmethod
    def render_telemetry_badge(telemetry: ExecutionTelemetry) -> Panel:
        """Render a clean, responsive diagnostic badge/footer panel for LLM telemetry."""
        # 1. Provider & Model
        provider_str = getattr(telemetry, "provider", "unknown")
        model_str = getattr(telemetry, "model", "unknown")
        prov_display = f"[bold cyan]{provider_str}[/bold cyan] ([dim]{model_str}[/dim])"

        # 2. Latency
        latency = getattr(telemetry, "latency_seconds", 0.0)
        lat_display = f"[bold green]{latency:.2f}s[/bold green]"

        # 3. Token Metrics
        tokens = getattr(telemetry, "tokens", None)
        if tokens:
            tot = getattr(tokens, "total_tokens", 0)
            prm = getattr(tokens, "prompt_tokens", 0)
            cmp = getattr(tokens, "completion_tokens", 0)
            tokens_display = f"[bold]{tot:,}[/bold] total ([dim]{prm:,} prompt, {cmp:,} completion[/dim])"
        else:
            tokens_display = "[dim]0 total[/dim]"

        # 4. Context Metrics
        ctx = getattr(telemetry, "context", None)
        if ctx:
            mem = getattr(ctx, "retrieved_memories", 0)
            fil = getattr(ctx, "files_count", 0)
            dif = getattr(ctx, "git_diffs_count", 0)
            ctx_display = f"[bold]{mem}[/bold] memories, [bold]{fil}[/bold] files, [bold]{dif}[/bold] diffs"
        else:
            ctx_display = "[dim]0 memories, 0 files, 0 diffs[/dim]"

        # 2-Row Rich Grid Layout
        grid = Table.grid(expand=True, padding=(0, 2))
        grid.add_column("Col1", ratio=1)
        grid.add_column("Col2", ratio=1)

        grid.add_row(
            f"[dim]Provider:[/dim] {prov_display}",
            f"[dim]Latency:[/dim] {lat_display}",
        )
        grid.add_row(
            f"[dim]Tokens:[/dim] {tokens_display}",
            f"[dim]Context:[/dim] {ctx_display}",
        )

        return Panel(
            grid,
            title="[dim]Execution Telemetry[/dim]",
            border_style="dim",
            padding=(0, 1),
        )

    @staticmethod
    def render_context_panel(context: ContextResult | str, title: str = "Chronos Context") -> Panel:
        """Render retrieved engineering context into a standard styled Rich Panel."""
        content = context if isinstance(context, str) else ContextRenderer.render_to_markdown(context)
        return Panel(
            content,
            title=title,
            border_style="cyan",
        )

