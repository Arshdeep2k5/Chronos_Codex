import json
import sqlite3
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()
conn = sqlite3.connect(".chronos/chronos.db")
cursor = conn.cursor()

console.print(
    "\n[bold green]================ CHRONOS DATABASE INSPECTOR ================[/bold green]\n"
)

# 1. Inspect Immutable Activities Table
cursor.execute(
    "SELECT id, summary, intent_reasoning, provenance, files_affected, created_at FROM activities"
)
activities = cursor.fetchall()

if not activities:
    console.print(
        "[yellow]Activities Staging Table: Empty (No trigger event logged yet)[/yellow]"
    )
else:
    console.print(
        f"[bold cyan]IMMUTABLE ACTIVITIES LOGGED ({len(activities)}):[/bold cyan]"
    )
    for act in activities:
        act_id, summary, reasoning, prov, files, created = act
        console.print(
            Panel(
                f"[bold cyan]Summary:[/bold cyan] {summary}\n\n"
                f"[bold yellow]Reasoning & Intent:[/bold yellow] {reasoning}\n\n"
                f"[bold dim]Provenance: {prov} | Files: {files} | Recorded: {created}[/bold dim]",
                title=f"[bold white]Activity ID: {act_id[:8]}[/bold white]",
                border_style="cyan",
            )
        )

console.print("\n")

# 2. Inspect Derived Canonical Memories Table
cursor.execute(
    "SELECT id, type, statement, confidence_score, status FROM memories"
)
memories = cursor.fetchall()

if not memories:
    console.print("[yellow]Memories Table: Empty[/yellow]")
else:
    table = Table(
        title=f"DERIVED CANONICAL MEMORIES ({len(memories)})",
        border_style="green",
    )
    table.add_column("Type", style="bold yellow", width=12)
    table.add_column("Statement / Engineering Fact", style="white")
    table.add_column("Confidence", style="cyan", width=12)
    table.add_column("Status", style="magenta", width=12)

    for mem in memories:
        m_id, m_type, stmt, conf, status = mem
        table.add_row(m_type.upper(), stmt, f"{conf:.2f}", status)

    console.print(table)

conn.close()
