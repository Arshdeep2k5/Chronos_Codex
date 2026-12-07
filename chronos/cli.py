"""Command-line interface for indexing and querying Chronos memory."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import os
from threading import Event, Thread
import signal
import subprocess
import time
import sys

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from chronos.core.archaeology import ArchaeologyEngine, ensure_repository
from chronos.core.context_engine import ContextEngine, ContextRequest
from chronos.core.evidence.base import EvidenceBuffer
from chronos.core.evidence.filesystem_collector import FileSystemCollector
from chronos.core.extractor import MemoryExtractor
from chronos.core.llm.provider import LLMProvider, get_llm_provider
from chronos.core.lifecycle import LifecycleManager
from chronos.core.query import QueryEngine
from chronos.core.reasoning import ReasoningEngine
from chronos.core.synthesizer import ActivitySynthesizer
from chronos.memory.models import EngineeringMemory, MemoryType
from chronos.config.cli import config_app
from chronos.memory.schema import MemoryStore
from chronos.utils.prompts import ANSWER_PROMPT
from chronos.utils.renderer import ContextRenderer
from chronos.core.telemetry import ExecutionTelemetry

app = typer.Typer(
    help=(
        "Turn Git history into searchable engineering knowledge.\n\n"
        "Examples:\n"
        "  chronos index .\n"
        "  chronos ask \"Why was SQLite chosen?\"\n"
        "  chronos explain chronos/core/query.py\n"
        "  chronos run --dry-run\n"
        "  chronos status\n"
        "  chronos stop"
    ),
    rich_markup_mode="markdown",
)
app.add_typer(config_app, name="config", help="Manage Chronos configuration and credentials.")
console = Console()


def _storage_paths(project_path: Path | None = None) -> tuple[str, str]:
    """Create and return Chronos storage paths for one detected project."""
    storage_dir = (project_path or Path.cwd()).resolve() / ".chronos"
    storage_dir.mkdir(parents=True, exist_ok=True)
    return str(storage_dir / "chronos.db"), str(storage_dir / "chroma_store")


def _build_query_engine(
    llm_provider: LLMProvider, project_path: Path | None = None
) -> QueryEngine:
    if project_path is None:
        try:
            project_path = _detect_project()
        except typer.BadParameter:
            pass
    db_path, chroma_path = _storage_paths(project_path)
    return QueryEngine(db_path, chroma_path, llm_provider)


def _detect_project(path: str = ".") -> Path:
    """Resolve a workspace path, creating its Git repository on first use."""
    repository = ensure_repository(path)
    if repository.working_tree_dir is None:
        raise ValueError("Chronos does not support bare Git repositories.")
    return Path(repository.working_tree_dir).resolve()


def _ensure_groq_api_key() -> None:
    """Prompt for a Groq API key when run mode needs one but none is configured."""
    existing_key = os.environ.get("GROQ_API_KEY")
    if not (sys.stdin and getattr(sys.stdin, "isatty", lambda: False)()):
        if existing_key:
            return
        raise typer.BadParameter(
            "GROQ_API_KEY must be set before starting Chronos in run mode."
        )
    api_key = typer.prompt(
        "Enter your Groq API key",
        default=existing_key,
        hide_input=True,
        show_default=False,
    ).strip()
    if not api_key:
        raise typer.BadParameter(
            "GROQ_API_KEY must be set before starting Chronos in run mode."
        )
    os.environ["GROQ_API_KEY"] = api_key


def _render_mock_warning_banner() -> None:
    """Display an explicit, non-silent warning banner when running in MockProvider mode."""
    lines = [
        "[bold yellow][!] MOCK MODE ACTIVE (OFFLINE)[/bold yellow]",
        "",
        "Chronos is operating with [bold]MockProvider[/bold] because live AI credentials are not configured.",
        "Responses are generated from local deterministic heuristics rather than a live LLM.",
        "",
        "[bold]To activate live AI responses:[/bold]",
        "  * Run: [bold cyan]chronos config provider[/bold cyan] (interactive setup)",
        "  * Or set an environment variable:",
        "      [dim]export GEMINI_API_KEY=\"AIza...\"[/dim]    (Google Gemini Pro/Flash)",
        "      [dim]export GROQ_API_KEY=\"gsk_...\"[/dim]       (Groq Llama 3.3 70B)",
        "      [dim]export OPENAI_API_KEY=\"sk-...\"[/dim]      (OpenAI GPT-4o)",
    ]
    console.print(
        Panel(
            "\n".join(lines),
            title="[yellow]Offline Mode Warning[/yellow]",
            border_style="yellow",
        )
    )


def _run_onboarding_wizard(project_path: Path) -> None:
    """Clean interactive onboarding wizard for first run when no credentials exist."""
    from chronos.config import ConfigManager
    from chronos.config.models import (
        DEFAULT_MODELS,
        RECOMMENDED_MODELS,
        SUPPORTED_PROVIDERS,
    )

    console.print(
        Panel(
            "[bold cyan]Welcome to Chronos![/bold cyan]\n\n"
            "No LLM provider is currently configured for engineering memory extraction.\n"
            "Configure a provider now to power intelligent memory synthesis and Q&A.",
            title="Initial Setup Wizard",
            border_style="cyan",
        )
    )

    console.print("[bold]Step 1/3: Choose an LLM Provider:[/bold]")
    console.print("  [cyan]1) Gemini[/cyan]   (Recommended: Gemini 1.5 Pro, 2.5 Pro, 2.0 Flash)")
    console.print("  [cyan]2) Groq[/cyan]     (High-speed: Llama 3.3 70B, Mixtral)")
    console.print("  [cyan]3) OpenAI[/cyan]   (GPT-4o, GPT-4o-mini)")
    console.print("  [cyan]4) Mock[/cyan]     (Offline simulation / no API key required)")

    choice = typer.prompt("Select a provider [1-4 or name]", default="1").strip().lower()
    provider_map = {"1": "gemini", "2": "groq", "3": "openai", "4": "mock"}
    selected_provider = provider_map.get(choice, choice)
    if selected_provider not in SUPPORTED_PROVIDERS:
        console.print(f"[yellow]Invalid selection '{choice}', defaulting to Gemini.[/yellow]")
        selected_provider = "gemini"

    mgr = ConfigManager(repo_path=project_path)

    if selected_provider == "mock":
        mgr.set_active_provider("mock", scope="global")
        console.print(
            Panel(
                "[green][OK] Mock mode activated.[/green]\nChronos will operate in offline simulation mode.",
                title="Configuration Saved",
                border_style="green",
            )
        )
        return

    # Step 2: Prompt for API Key
    console.print(f"\n[bold]Step 2/3: Enter {selected_provider.title()} API Key:[/bold]")
    api_key = typer.prompt(
        f"API key for {selected_provider.title()}",
        hide_input=True,
    ).strip()
    if not api_key:
        console.print("[yellow]No API key entered. Falling back to Mock mode.[/yellow]")
        mgr.set_active_provider("mock", scope="global")
        return

    # Step 3: Model Selection
    recs = RECOMMENDED_MODELS.get(selected_provider, [])
    default_model = DEFAULT_MODELS.get(selected_provider, "default-model")
    console.print(f"\n[bold]Step 3/3: Choose Model for {selected_provider.title()}:[/bold]")
    for idx, m in enumerate(recs, start=1):
        is_default = " [dim](default)[/dim]" if m == default_model else ""
        console.print(f"  {idx}) {m}{is_default}")
    console.print(f"  {len(recs) + 1}) Custom model name")

    model_choice = typer.prompt("Select model number or press Enter for default", default="1").strip()
    if model_choice.isdigit() and 1 <= int(model_choice) <= len(recs):
        selected_model = recs[int(model_choice) - 1]
    elif model_choice.isdigit() and int(model_choice) == len(recs) + 1:
        selected_model = typer.prompt("Enter custom model name").strip()
    elif model_choice in recs:
        selected_model = model_choice
    else:
        selected_model = default_model

    # Persist choices globally and update process environment
    mgr.set_active_provider(selected_provider, scope="global")
    mgr.set_api_key(selected_provider, api_key, scope="global")
    mgr.set_model(selected_provider, selected_model, scope="global")
    os.environ[f"{selected_provider.upper()}_API_KEY"] = api_key

    console.print(
        Panel(
            f"[bold green][OK] Configuration Saved Successfully![/bold green]\n\n"
            f"* Provider: [bold cyan]{selected_provider}[/bold cyan]\n"
            f"* Model:    [bold cyan]{selected_model}[/bold cyan]\n"
            f"* Location: [dim]{mgr.global_config_path}[/dim]\n\n"
            "Starting Chronos daemon...",
            title="Setup Complete",
            border_style="green",
        )
    )


def _ensure_provider_credentials(project_path: Path) -> None:
    """Ensure valid credentials exist for the active provider; prompt or onboard as needed."""
    from chronos.config import get_config, ConfigManager

    config = get_config(repo_path=project_path)
    active = config.active_provider
    active_origin = config.source_origins.get("active_provider", "default")
    has_key = bool(config.active_api_key and config.active_api_key.strip())

    # Case A: Active provider is a real LLM and has valid credentials
    if active in ("gemini", "groq", "openai") and has_key:
        return

    # Case B: Active provider is explicitly configured as Mock
    if active == "mock" and active_origin != "default":
        return

    # Check if any provider has credentials
    has_any_keys = any(
        bool(settings.api_key and settings.api_key.strip())
        for p, settings in config.providers.items()
        if p != "mock"
    )

    # Case C: Active provider is configured, but its specific API key is missing
    if active in ("gemini", "groq", "openai") and not has_key:
        key_env_var = f"{active.upper()}_API_KEY"
        if not (sys.stdin and getattr(sys.stdin, "isatty", lambda: False)()):
            raise typer.BadParameter(
                f"{key_env_var} must be set before starting Chronos in run mode."
            )
        existing_key = os.environ.get(key_env_var)
        api_key = typer.prompt(
            f"Enter your {active.title()} API key",
            default=existing_key,
            hide_input=True,
            show_default=False,
        ).strip()
        if not api_key:
            raise typer.BadParameter(
                f"{key_env_var} must be set before starting Chronos in run mode."
            )
        ConfigManager(repo_path=project_path).set_api_key(active, api_key, scope="global")
        os.environ[key_env_var] = api_key
        return

    # Case D: First run / Unconfigured state (active is mock by default, no keys anywhere)
    if active == "mock":
        if not has_any_keys and active_origin == "default":
            if not (sys.stdin and getattr(sys.stdin, "isatty", lambda: False)()):
                raise typer.BadParameter(
                    "No LLM provider credentials configured. Run 'chronos config' or set GEMINI_API_KEY / GROQ_API_KEY / OPENAI_API_KEY before starting Chronos in run mode."
                )
            _run_onboarding_wizard(project_path)
            return
        return


def _extract_execution_telemetry(
    response: Any,
    provider: LLMProvider,
    context: ContextResult | None = None,
    rendered_context: str = "",
) -> ExecutionTelemetry:
    """Safely extract or construct ExecutionTelemetry with fallback resilience."""
    telemetry = getattr(response, "telemetry", None)
    if telemetry is None:
        telemetry = getattr(provider, "last_telemetry", None)

    if telemetry is None:
        prov_name = _provider_name(provider).lower()
        model_name = getattr(provider, "model", getattr(provider, "model_name", "unknown"))
        telemetry = ExecutionTelemetry(
            provider=prov_name,
            model=str(model_name),
        )

    # Populate context telemetry if omitted by provider
    if (
        telemetry.context.retrieved_memories == 0
        and telemetry.context.files_count == 0
        and telemetry.context.git_diffs_count == 0
    ):
        if rendered_context:
            from chronos.core.telemetry import parse_context_telemetry
            telemetry.context = parse_context_telemetry(rendered_context)
        elif context:
            from chronos.core.telemetry import ContextTelemetry
            telemetry.context = ContextTelemetry(
                retrieved_memories=len(context.memories),
                files_count=len(context.evidence.source_evidence),
                git_diffs_count=len(context.evidence.git_evidence),
            )

    return telemetry


def _startup_message(project_path: Path, memory_loaded: bool, mode: str) -> str:
    """Render a Unicode-rich startup summary with a legacy-console fallback."""
    encoding = sys.stdout.encoding or "utf-8"
    try:
        "✓─".encode(encoding)
        checkmark, rule = "✓", "────────────"
    except UnicodeEncodeError:
        checkmark, rule = "[ok]", "------------"

    memory_state = f"{checkmark} loaded" if memory_loaded else f"{checkmark} initialized"
    return (
        "[bold green]Chronos[/bold green]\n"
        f"{rule}\n\n"
        f"Project: {project_path.name}\n"
        f"Repository: {checkmark} detected\n"
        f"Memory: {memory_state}\n"
        f"Mode: {mode}\n"
        f"Watcher: {checkmark} active\n\n"
        "[bold]Chronos is watching...[/bold]"
    )


def _provider_name(provider: LLMProvider) -> str:
    """Return a short provider label for CLI diagnostics."""
    return provider.__class__.__name__.removesuffix("Provider")


def _provider_mode_name(provider: LLMProvider) -> str:
    """Return a human-readable provider mode label."""
    provider_name = _provider_name(provider)
    if provider_name == "Mock":
        return f"{provider_name} (mock/offline)"
    return f"{provider_name} (real)"


def _status_panel_text(state: dict[str, object], project_name: str) -> str:
    """Render a human-friendly daemon state summary."""
    mode_label = "Mode" if state.get("running") else "Last mode"
    lines = [
        f"Project: {project_name}",
        "",
        f"State: {'[green]Running[/green]' if state['running'] else '[yellow]Stopped[/yellow]'}",
        f"{mode_label}: {state.get('mode') or 'collect'}",
        f"PID: {state.get('pid') or '-'}",
        f"Started: {state.get('started_at') or '-'}",
        f"Last activity: {state.get('last_activity') or '-'}",
        f"Last status: {state.get('last_status') or '-'}",
        f"Last failure: {state.get('last_failure') or '-'}",
        f"Provider mode: {state.get('provider_mode') or 'unknown'}",
        f"Buffered evidence: {state.get('buffered_evidence_count', 0)}",
    ]
    if not state.get("running"):
        lines.extend(
            [
                "",
                "Next step: run `chronos index .` to build memories, then `chronos ask \"Why was this design chosen?\"`.",
            ]
        )
    return "\n".join(lines)


def _top_memory_preview(memories: list[EngineeringMemory]) -> str:
    """Summarize the most useful extracted memories for first-run feedback."""
    if not memories:
        return "No durable engineering memories were extracted."
    preview = []
    for memory in memories[:3]:
        file_hint = memory.evidence.files_affected[0] if memory.evidence.files_affected else "no file hint"
        preview.append(f"- [{memory.type.value}] {memory.statement} ({file_hint})")
    return "\n".join(preview)


@app.command()
def index(repo_path: str = typer.Argument(".")) -> None:
    """Mine a repository's commits and index their engineering memories."""
    try:
        archaeology = ArchaeologyEngine(repo_path)
        project_path = _detect_project(repo_path)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    llm_provider = get_llm_provider()
    console.print("[bold cyan]Stage 1/4:[/bold cyan] Detecting repository and loading provider...")
    query_engine = _build_query_engine(llm_provider, project_path)
    extractor = MemoryExtractor(query_engine.llm_provider)
    all_memories: list[EngineeringMemory] = []
    start_time = time.perf_counter()
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_tokens = 0
    try:
        commits = archaeology.mine_commits()
        total_commits = len(commits)
        console.print(f"[bold cyan]Stage 2/4:[/bold cyan] Mining {total_commits} commit(s)...")
        for index_count, commit in enumerate(commits, start=1):
            console.print(
                f"[cyan]  * Commit {index_count}/{total_commits}[/cyan] {commit.commit_hash[:7]}"
            )
            extracted = extractor.process_commit(commit)
            if extracted:
                console.print(f"[green]    extracted {len(extracted)} memory/memories[/green]")
            all_memories.extend(extracted)
            last_telem = getattr(llm_provider, "last_telemetry", None)
            if last_telem and last_telem.tokens:
                total_prompt_tokens += last_telem.tokens.prompt_tokens
                total_completion_tokens += last_telem.tokens.completion_tokens
                total_tokens += last_telem.tokens.total_tokens
        console.print(f"[bold cyan]Stage 3/4:[/bold cyan] Indexing {len(all_memories)} extracted memories...")
        query_engine.index_memories(all_memories)
        elapsed = max(0.0, time.perf_counter() - start_time)
        console.print(
            f"[bold cyan]Stage 4/4:[/bold cyan] Finished indexing in {elapsed:.2f}s "
            f"([dim]Mining tokens: {total_prompt_tokens:,} prompt, {total_completion_tokens:,} completion, {total_tokens:,} total[/dim])."
        )
    finally:
        query_engine.close()

    counts = Counter(memory.type for memory in all_memories)
    table = Table(title="Chronos Memory Catalog")
    table.add_column("Memory Type", style="cyan")
    table.add_column("Cataloged", justify="right", style="green")
    for memory_type in MemoryType:
        table.add_row(memory_type.value.title(), str(counts[memory_type]))
    console.print(table)
    if all_memories:
        primary = all_memories[0]
        file_hint = primary.evidence.files_affected[0] if primary.evidence.files_affected else "chronos/core/query.py"
        console.print(
            Panel(
                "Try next:\n"
                f"* `chronos ask \"Why was {file_hint} changed?\"`\n"
                f"* `chronos explain {file_hint}`",
                title="Next Steps",
                border_style="cyan",
            )
        )
        console.print(
            Panel(
                _top_memory_preview(all_memories),
                title="Useful Memories",
                border_style="green",
            )
        )
    else:
        console.print(
            Panel(
                "No durable engineering memories were extracted.\n"
                f"Provider mode: {_provider_mode_name(llm_provider)}\n"
                "That usually means the history is too small, too noisy, or the provider returned no usable memories.\n"
                "Try a repo with rationale-bearing commits, then run `chronos index .` again.",
                title="Index Result",
                border_style="yellow",
            )
        )


@app.command()
def explain(file_path: str) -> None:
    """Explain the recorded engineering history for a file."""
    llm_provider = get_llm_provider()
    if _provider_name(llm_provider) == "Mock":
        _render_mock_warning_banner()
    query_engine = _build_query_engine(llm_provider)
    try:
        context = ContextEngine(query_engine).generate_context(
            ContextRequest(
                operation="explain",
                active_files=[file_path],
                prompt=f"Explain engineering history for {file_path}",
            )
        )
    finally:
        query_engine.close()

    if not context.memories and not context.evidence.source_evidence and not context.evidence.git_evidence:
        console.print(
            Panel(
                f"No engineering memory found for [bold]{file_path}[/bold].\n"
                "What this means: Chronos did not find strong historical evidence for that file yet.\n"
                "Try `chronos index .` on a repo with more rationale-bearing history, or ask about a different file.",
                title="No History Found",
                border_style="yellow",
            )
        )
        return

    history = ContextRenderer.render_to_markdown(context)
    console.print(
        Panel(
            history,
            title=f"File History: {file_path}",
            border_style="cyan",
        )
    )


@app.command()
def ask(
    question: str = typer.Argument(..., help="Question regarding codebase architecture, decisions, or constraints"),
    show_context: bool = typer.Option(
        False,
        "--show-context",
        help="Display full retrieved engineering context and evidence.",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Enable verbose diagnostics and display full retrieved context.",
    ),
) -> None:
    """Answer a question using semantically retrieved engineering history."""
    llm_provider = get_llm_provider()
    if _provider_name(llm_provider) == "Mock":
        _render_mock_warning_banner()
    query_engine = _build_query_engine(llm_provider)
    try:
        with console.status("[bold cyan]Searching engineering history..."):
            context = ContextEngine(query_engine).generate_context(
                ContextRequest(operation="edit", prompt=question)
            )
            rendered_context = ContextRenderer.render_to_markdown(context)
            answer = llm_provider.answer_question(
                ANSWER_PROMPT, rendered_context, question
            )
    finally:
        query_engine.close()

    telemetry = _extract_execution_telemetry(
        answer, llm_provider, context=context, rendered_context=rendered_context
    )

    console.print(
        Panel(
            answer,
            title="Chronos Answer",
            border_style="green",
        )
    )
    console.print(ContextRenderer.render_telemetry_badge(telemetry))

    if show_context or verbose:
        console.print(ContextRenderer.render_context_panel(rendered_context))

    if context.warnings:
        console.print(
            Panel(
                "\n".join(context.warnings)
                + "\n\nTry asking about a specific file, decision, constraint, or failure.",
                title="Evidence Note",
                border_style="yellow",
            )
        )


@app.command()
def codex(
    prompt: str = typer.Argument(..., help="Code generation or editing prompt to enrich with engineering memory"),
    show_context: bool = typer.Option(
        False,
        "--show-context",
        help="Display full retrieved engineering context and evidence.",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Enable verbose diagnostics and display full retrieved context.",
    ),
) -> None:
    """Generate a response enriched with relevant engineering history."""
    llm_provider = get_llm_provider()
    if _provider_name(llm_provider) == "Mock":
        _render_mock_warning_banner()
    query_engine = _build_query_engine(llm_provider)
    try:
        with console.status(
            "[bold cyan]Retrieving historical constraints & orchestrating Codex..."
        ):
            context = ContextEngine(query_engine).generate_context(
                ContextRequest(operation="edit", prompt=prompt)
            )
            rendered_context = ContextRenderer.render_to_markdown(context)
            response = llm_provider.answer_question(
                ANSWER_PROMPT, rendered_context, prompt
            )
    finally:
        query_engine.close()

    telemetry = _extract_execution_telemetry(
        response, llm_provider, context=context, rendered_context=rendered_context
    )

    console.print(
        Panel(
            response,
            title="[bold green]Chronos-Enriched Codex Output[/bold green]",
            border_style="green",
        )
    )
    console.print(ContextRenderer.render_telemetry_badge(telemetry))

    if show_context or verbose:
        console.print(ContextRenderer.render_context_panel(rendered_context))



@app.command()
# Initiates the background evidence-collection daemon.
def run(
    path: str = ".",
    background: bool = typer.Option(False, "--background", "-b"),
    commit: bool = typer.Option(False, "--commit", help="Allow Chronos to create Git commits."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Synthesize activities without writing Git commits."),
    worker: bool = typer.Option(False, "--_worker", hidden=True),
) -> None:
    """Run the local Chronos evidence-collection daemon until interrupted."""
    try:
        project_path = _detect_project(path)
    except ValueError as exc:
        console.print(f"[bold red]{exc}[/bold red]")
        raise typer.Exit(code=1) from exc
    if commit and dry_run:
        console.print("[bold red]Use either --commit or --dry-run, not both.[/bold red]")
        raise typer.Exit(code=2)
    try:
        _ensure_provider_credentials(project_path)
    except typer.BadParameter as exc:
        console.print(f"[bold red]{exc}[/bold red]")
        raise typer.Exit(code=1) from exc

    memory_database = project_path / ".chronos" / "chronos.db"
    memory_loaded = memory_database.exists()
    db_path, chroma_path = _storage_paths(project_path)
    lifecycle = LifecycleManager(project_path)
    try:
        lifecycle.prepare_start()
    except RuntimeError as exc:
        console.print(f"[bold yellow]{exc}[/bold yellow]")
        lifecycle.note_failure(str(exc))
        raise typer.Exit(code=1) from exc

    if background and not worker:
        logs_dir = project_path / ".chronos" / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        with (logs_dir / "chronos.log").open("a", encoding="utf-8") as log_file:
            process = subprocess.Popen(
                [sys.executable, "-m", "chronos.cli", "run", "--_worker"],
                cwd=project_path,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "DETACHED_PROCESS", 0),
            )
        console.print(
            f"[bold green]Chronos started[/bold green]\n\nPID: {process.pid}\n"
            f"Project: {project_path.name}\n\nUse: chronos status"
        )
        return
    llm_provider = get_llm_provider()
    provider_mode = _provider_mode_name(llm_provider)
    buffer = EvidenceBuffer()
    collector = FileSystemCollector(str(project_path), buffer)
    stop_event = Event()
    mode = "commit-enabled" if commit and not dry_run else "dry-run" if dry_run else "collect"

    def synthesis_loop() -> None:
        """Run synthesis and semantic indexing on an isolated store connection."""
        query_engine = QueryEngine(db_path, chroma_path, llm_provider)
        db_store = query_engine.memory_store
        reasoning_engine = ReasoningEngine(db_store, llm_provider, query_engine)
        synthesizer = ActivitySynthesizer(
            buffer,
            db_store,
            llm_provider,
            reasoning_engine,
            workspace_path=str(project_path),
            commit_enabled=commit and not dry_run,
        )
        try:
            while not stop_event.is_set():
                if synthesizer.should_synthesize():
                    activity = synthesizer.synthesize_activity()
                    if activity is not None:
                        lifecycle.note_activity(activity.summary)
                        lifecycle.note_buffered_evidence(len(buffer.get_buffered_items()))
                        if commit and not dry_run:
                            console.print(
                                "[bold green][OK] Autonomous Git Commit created: "
                                f"{activity.summary}[/bold green]"
                            )
                        else:
                            console.print(
                                "[bold green][OK] Chronos synthesized activity: "
                                f"{activity.summary}[/bold green]"
                            )
                stop_event.wait(1)
        finally:
            query_engine.close()

    synthesis_thread = Thread(target=synthesis_loop, daemon=True)
    collector.start()
    synthesis_thread.start()
    lifecycle.mark_running(mode=mode)
    lifecycle.note_provider_mode(provider_mode)
    lifecycle.note_buffered_evidence(len(buffer.get_buffered_items()))
    console.print(_startup_message(project_path, memory_loaded, mode))
    console.print(f"[bold cyan]Provider mode:[/bold cyan] {provider_mode}")
    if not commit and not dry_run:
        console.print(
            Panel(
                "Chronos is in safe collection mode.\n"
                "Use `chronos run --dry-run` to inspect synthesis without writes, or `chronos run --commit` to allow Git commits.",
                title="Mode",
                border_style="cyan",
            )
        )

    def request_stop(_signum: int, _frame: object) -> None:
        stop_event.set()

    previous_sigterm = signal.signal(signal.SIGTERM, request_stop)
    try:
        with console.status(
            "[bold green]Chronos daemon running. Collecting evidence silently...[/bold green]"
        ):
            while not stop_event.is_set():
                time.sleep(1)
    except KeyboardInterrupt:
        console.print("[yellow]Chronos daemon stopped.[/yellow]")
    finally:
        stop_event.set()
        synthesis_thread.join()
        collector.stop()
        lifecycle.mark_stopped()
        signal.signal(signal.SIGTERM, previous_sigterm)


def _reserved_command(command_name: str) -> None:
    """Report a reserved CLI command without introducing partial behavior."""
    console.print(
        f"[yellow]chronos {command_name} is reserved for a future release.[/yellow]"
    )


@app.command()
def init(path: str = typer.Argument(".")) -> None:
    """Initialize Git and Chronos storage for a project."""
    try:
        project_path = _detect_project(path)
        _storage_paths(project_path)
    except ValueError as exc:
        console.print(f"[bold red]{exc}[/bold red]")
        raise typer.Exit(code=1) from exc
    console.print(f"[bold green]Chronos initialized[/bold green] in {project_path}")


@app.command()
def status() -> None:
    """Show lifecycle state for the current Git project."""
    try:
        project_path = _detect_project()
    except ValueError as exc:
        console.print(f"[bold red]{exc}[/bold red]")
        raise typer.Exit(code=1) from exc
    state = LifecycleManager(project_path).status(clean_stale=True)
    state["provider_mode"] = _provider_mode_name(get_llm_provider())
    console.print(Panel(_status_panel_text(state, project_path.name), title="Chronos Status"))


@app.command()
def stop() -> None:
    """Gracefully stop the Chronos daemon for the current Git project."""
    try:
        project_path = _detect_project()
    except ValueError as exc:
        console.print(f"[bold red]{exc}[/bold red]")
        raise typer.Exit(code=1) from exc
    console.print("Stopping Chronos...")
    if LifecycleManager(project_path).stop():
        console.print("[bold green]Process stopped; state cleaned.[/bold green]")
    else:
        console.print("[yellow]Chronos is not running.[/yellow]")


@app.command()
def doctor() -> None:
    """Inspect readiness, provider status, and daemon state for this project."""
    try:
        project_path = _detect_project()
    except ValueError as exc:
        console.print(f"[bold red]{exc}[/bold red]")
        raise typer.Exit(code=1) from exc
    provider = get_llm_provider()
    state = LifecycleManager(project_path).status(clean_stale=True)
    db_path, chroma_path = _storage_paths(project_path)
    mode_label = "Mode" if state.get("running") else "Last mode"
    lines = [
        f"Repo: [green]OK[/green] ({project_path.name})",
        f"Provider: [green]OK[/green] ({_provider_mode_name(provider)})",
        f"Daemon: {'[green]Running[/green]' if state['running'] else '[yellow]Stopped[/yellow]'}",
        f"{mode_label}: {state.get('mode') or 'collect'}",
        f"State DB: {db_path}",
        f"Chroma store: {chroma_path}",
    ]
    if not state.get("running"):
        lines.append(
            "Hint: run `chronos index .` or `chronos run --dry-run` to populate memories."
        )
    console.print(Panel("\n".join(lines), title="Chronos Doctor", border_style="cyan"))


@app.command()
def diagnose() -> None:
    """Alias for `doctor`."""
    doctor()


def main() -> None:
    """Run the Typer application used by the installed ``chronos`` command."""
    app()


if __name__ == "__main__":
    main()
