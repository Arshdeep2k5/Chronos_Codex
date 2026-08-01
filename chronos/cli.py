"""Command-line interface for indexing and querying Chronos memory."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from threading import Event, Thread
import time

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from chronos.core.archaeology import ArchaeologyEngine
from chronos.core.evidence.base import EvidenceBuffer
from chronos.core.evidence.filesystem_collector import FileSystemCollector
from chronos.core.extractor import MemoryExtractor
from chronos.core.llm.provider import LLMProvider, get_llm_provider
from chronos.core.orchestrator import ContextOrchestrator
from chronos.core.query import QueryEngine
from chronos.core.reasoning import ReasoningEngine
from chronos.core.synthesizer import ActivitySynthesizer
from chronos.memory.models import EngineeringMemory, MemoryType
from chronos.memory.schema import MemoryStore

app = typer.Typer(help="Turn Git history into searchable engineering knowledge.")
console = Console()


def _storage_paths() -> tuple[str, str]:
    """Create and return Chronos's local SQLite and Chroma storage paths."""
    storage_dir = Path.cwd() / ".chronos"
    storage_dir.mkdir(parents=True, exist_ok=True)
    return str(storage_dir / "chronos.db"), str(storage_dir / "chroma_store")


def _build_query_engine(llm_provider: LLMProvider) -> QueryEngine:
    """Create a query engine backed by storage in the current directory."""
    db_path, chroma_path = _storage_paths()
    return QueryEngine(db_path, chroma_path, llm_provider)


@app.command()
def index(repo_path: str = ".") -> None:
    """Mine a repository's commits and index their engineering memories."""
    try:
        archaeology = ArchaeologyEngine(repo_path)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    llm_provider = get_llm_provider()
    query_engine = _build_query_engine(llm_provider)
    extractor = MemoryExtractor(query_engine.llm_provider)
    all_memories: list[EngineeringMemory] = []
    try:
        with console.status("[bold cyan]Mining Git history and extracting memories..."):
            for commit in archaeology.mine_commits():
                all_memories.extend(extractor.process_commit(commit))
            query_engine.index_memories(all_memories)
    finally:
        query_engine.close()

    counts = Counter(memory.type for memory in all_memories)
    table = Table(title="Chronos Memory Catalog")
    table.add_column("Memory Type", style="cyan")
    table.add_column("Cataloged", justify="right", style="green")
    for memory_type in MemoryType:
        table.add_row(memory_type.value.title(), str(counts[memory_type]))
    console.print(table)


@app.command()
def explain(file_path: str) -> None:
    """Explain the recorded engineering history for a file."""
    query_engine = _build_query_engine(get_llm_provider())
    try:
        memories = query_engine.explain_file(file_path)
    finally:
        query_engine.close()

    if not memories:
        console.print(Panel(f"No engineering memory found for [bold]{file_path}[/bold]."))
        return

    history = "\n\n".join(
        f"[bold cyan]{memory.type.value.title()}[/bold cyan] "
        f"([yellow]{memory.confidence_score:.2f}[/yellow])\n"
        f"{memory.statement}\n"
        f"[dim]Commit: {memory.evidence.commit_hash} | Files: "
        f"{', '.join(memory.evidence.files_affected)}[/dim]"
        for memory in memories
    )
    console.print(Panel(history, title=f"Engineering History: {file_path}", border_style="cyan"))


@app.command()
def ask(question: str) -> None:
    """Answer a question using semantically retrieved engineering history."""
    llm_provider = get_llm_provider()
    query_engine = _build_query_engine(llm_provider)
    try:
        with console.status("[bold cyan]Searching engineering history..."):
            answer = query_engine.ask_question(question)
    finally:
        query_engine.close()
    console.print(Panel(answer, title="Chronos Answer", border_style="green"))


@app.command()
def codex(prompt: str) -> None:
    """Generate a response enriched with relevant engineering history."""
    llm_provider = get_llm_provider()
    query_engine = _build_query_engine(llm_provider)
    orchestrator = ContextOrchestrator(query_engine, llm_provider)
    try:
        with console.status(
            "[bold cyan]Retrieving historical constraints & orchestrating Codex..."
        ):
            response = orchestrator.answer(prompt)
    finally:
        query_engine.close()
    console.print(
        Panel(
            response,
            title="[bold green]Chronos-Enriched Codex Output[/bold green]",
            border_style="green",
        )
    )


@app.command()
# Initiates the background evidence-collection daemon.
def run(path: str = ".") -> None:
    """Run the local Chronos evidence-collection daemon until interrupted."""
    db_path, _ = _storage_paths()
    llm_provider = get_llm_provider()
    buffer = EvidenceBuffer()
    collector = FileSystemCollector(path, buffer)
    stop_event = Event()

    def synthesis_loop() -> None:
        """Run SQLite-backed synthesis on its own thread-safe DB connection."""
        db_store = MemoryStore(db_path)
        reasoning_engine = ReasoningEngine(db_store, llm_provider)
        synthesizer = ActivitySynthesizer(
            buffer, db_store, llm_provider, reasoning_engine, workspace_path=path
        )
        try:
            while not stop_event.is_set():
                if synthesizer.should_synthesize():
                    activity = synthesizer.synthesize_activity()
                    if activity is not None:
                        console.print(
                            "[bold green]✓ Autonomous Git Commit created: "
                            f"{activity.summary}[/bold green]"
                        )
                stop_event.wait(1)
        finally:
            db_store.close()

    synthesis_thread = Thread(target=synthesis_loop, daemon=True)
    collector.start()
    synthesis_thread.start()
    try:
        with console.status(
            "[bold green]Chronos daemon running. Collecting evidence silently...[/bold green]"
        ):
            while True:
                time.sleep(1)
    except KeyboardInterrupt:
        console.print("[yellow]Chronos daemon stopped.[/yellow]")
    finally:
        stop_event.set()
        synthesis_thread.join()
        collector.stop()


if __name__ == "__main__":
    app()
