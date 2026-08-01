"""Minimal FastMCP proof of concept for explicit Chronos activity reports.

Run directly with ``python tests/poc_mcp_server.py`` and connect an MCP client
over standard input/output.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from uuid import uuid4

from mcp.server.fastmcp import FastMCP


DATABASE_PATH = Path(__file__).with_name("chronos_poc.db")
ALLOWED_KINDS = ("decision", "bugfix", "refactor", "feature", "cleanup")

mcp = FastMCP("Chronos PoC")


def initialize_database() -> None:
    """Create the local activity staging table when it does not yet exist."""
    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS activities (
                id TEXT PRIMARY KEY,
                session_id TEXT DEFAULT 'default_session',
                source_client TEXT DEFAULT 'unknown',
                provenance TEXT DEFAULT 'EXPLICIT_AGENT_REPORT',
                kind TEXT NOT NULL CHECK (kind IN (
                    'decision', 'bugfix', 'refactor', 'feature', 'cleanup'
                )),
                summary TEXT NOT NULL,
                reasoning TEXT NOT NULL,
                confidence REAL NOT NULL,
                files_affected TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )


initialize_database()


@mcp.tool()
def record_activity(
    kind: str,
    summary: str,
    reasoning: str,
    confidence: float,
    files_affected: list[str],
    session_id: str = "default_session",
    source_client: str = "unknown",
) -> str:
    """Record an explicit engineering activity in Chronos's staging database."""
    if kind not in ALLOWED_KINDS:
        raise ValueError(
            "Invalid kind. Allowed: decision, bugfix, refactor, feature, cleanup"
        )
    if len(reasoning.strip()) < 10 or len(summary.strip()) < 10:
        raise ValueError("Reasoning and summary must be at least 10 characters long.")

    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.execute(
            """
            INSERT INTO activities (
                id, session_id, source_client, provenance, kind, summary,
                reasoning, confidence, files_affected
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(uuid4()),
                session_id,
                source_client,
                "EXPLICIT_AGENT_REPORT",
                kind,
                summary,
                reasoning,
                confidence,
                json.dumps(files_affected),
            ),
        )
    return "Success: Activity recorded into Chronos staging."


if __name__ == "__main__":
    mcp.run(transport="stdio")
