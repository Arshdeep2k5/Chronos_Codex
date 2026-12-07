"""SQLite persistence for Chronos engineering memories."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import TYPE_CHECKING

from .models import EngineeringMemory, Evidence

if TYPE_CHECKING:
    from chronos.core.evidence.models import EngineeringActivity


class MemoryStore:
    """Persist and retrieve engineering memories from a local SQLite database."""

    def __init__(self, db_path: str) -> None:
        """Open the database and create Chronos tables when first used."""
        self.db_path = db_path
        if db_path != ":memory:":
            Path(db_path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)

        self._connection = sqlite3.connect(db_path, timeout=30.0)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA foreign_keys = ON")
        self._connection.execute("PRAGMA busy_timeout = 5000")
        if db_path != ":memory:":
            self._connection.execute("PRAGMA journal_mode = WAL")
            self._connection.execute("PRAGMA synchronous = NORMAL")
        self._create_tables()

    def _create_tables(self) -> None:
        """Create the normalized persistence schema if it does not exist."""
        with self._connection:
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    type TEXT NOT NULL,
                    statement TEXT NOT NULL,
                    confidence_score REAL NOT NULL,
                    status TEXT NOT NULL,
                    commit_hash TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    related_memories TEXT NOT NULL
                )
                """
            )
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS evidence_files (
                    memory_id TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    FOREIGN KEY (memory_id) REFERENCES memories(id) ON DELETE CASCADE,
                    PRIMARY KEY (memory_id, file_path)
                )
                """
            )
            self._connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_evidence_files_memory_id
                ON evidence_files(memory_id)
                """
            )
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS activities (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    intent_reasoning TEXT NOT NULL,
                    provenance TEXT NOT NULL,
                    evidence_ids TEXT NOT NULL,
                    files_affected TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS activity_memories (
                    activity_id TEXT NOT NULL,
                    memory_id TEXT NOT NULL,
                    PRIMARY KEY (activity_id, memory_id),
                    FOREIGN KEY (activity_id) REFERENCES activities(id) ON DELETE CASCADE,
                    FOREIGN KEY (memory_id) REFERENCES memories(id) ON DELETE CASCADE
                )
                """
            )

    def save_memory(self, memory: EngineeringMemory) -> None:
        """Insert or replace a memory and its affected-file evidence atomically."""
        payload = (
            memory.id,
            memory.type.value,
            memory.statement,
            memory.confidence_score,
            memory.status.value,
            memory.evidence.commit_hash,
            memory.evidence.source_type,
            json.dumps(memory.related_memories),
        )

        with self._connection:
            self._connection.execute(
                """
                INSERT INTO memories (
                    id, type, statement, confidence_score, status,
                    commit_hash, source_type, related_memories
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    type = excluded.type,
                    statement = excluded.statement,
                    confidence_score = excluded.confidence_score,
                    status = excluded.status,
                    commit_hash = excluded.commit_hash,
                    source_type = excluded.source_type,
                    related_memories = excluded.related_memories
                """,
                payload,
            )
            self._connection.execute(
                "DELETE FROM evidence_files WHERE memory_id = ?", (memory.id,)
            )
            self._connection.executemany(
                "INSERT INTO evidence_files (memory_id, file_path) VALUES (?, ?)",
                [(memory.id, file_path) for file_path in memory.evidence.files_affected],
            )

    def get_memory(self, memory_id: str) -> EngineeringMemory | None:
        """Return a validated memory by ID, or ``None`` when it is absent."""
        row = self._connection.execute(
            "SELECT * FROM memories WHERE id = ?", (memory_id,)
        ).fetchone()
        if row is None:
            return None
        return self._memory_from_row(row)

    def get_memories_by_file(self, file_path: str) -> list[EngineeringMemory]:
        """Return all memories whose evidence references ``file_path``."""
        rows = self._connection.execute(
            """
            SELECT DISTINCT memories.*
            FROM memories
            INNER JOIN evidence_files
                ON evidence_files.memory_id = memories.id
            WHERE evidence_files.file_path = ?
            ORDER BY memories.rowid ASC
            """,
            (file_path,),
        ).fetchall()
        return [self._memory_from_row(row) for row in rows]

    def get_active_memories(self) -> list[EngineeringMemory]:
        """Return canonical memories trusted enough for duplicate comparison."""
        rows = self._connection.execute(
            "SELECT * FROM memories WHERE status = ? ORDER BY rowid ASC", ("ACTIVE",)
        ).fetchall()
        return [self._memory_from_row(row) for row in rows]

    def get_retrievable_memories(self) -> list[EngineeringMemory]:
        """Return canonical memories eligible for non-vector retrieval fallback."""
        rows = self._connection.execute(
            """
            SELECT * FROM memories
            WHERE status != ? AND confidence_score >= ?
            ORDER BY rowid ASC
            """,
            ("IGNORED", 0.5),
        ).fetchall()
        return [self._memory_from_row(row) for row in rows]

    def get_activities_for_memory_ids(
        self, memory_ids: list[str], limit: int = 8
    ) -> list["EngineeringActivity"]:
        """Return immutable activities that produced the supplied memories."""
        if not memory_ids or limit <= 0:
            return []
        placeholders = ", ".join("?" for _ in memory_ids)
        rows = self._connection.execute(
            f"""
            SELECT DISTINCT activities.*
            FROM activities
            INNER JOIN activity_memories
                ON activity_memories.activity_id = activities.id
            WHERE activity_memories.memory_id IN ({placeholders})
            ORDER BY activities.created_at DESC
            LIMIT ?
            """,
            (*memory_ids, limit),
        ).fetchall()
        return [self._activity_from_row(row) for row in rows]

    def get_activities_by_files(
        self, file_paths: list[str], limit: int = 8
    ) -> list["EngineeringActivity"]:
        """Return recent activities whose recorded files intersect ``file_paths``."""
        if not file_paths or limit <= 0:
            return []
        candidates = self._connection.execute(
            "SELECT * FROM activities ORDER BY created_at DESC LIMIT ?", (limit * 8,)
        ).fetchall()
        requested = set(file_paths)
        matches = []
        for row in candidates:
            activity = self._activity_from_row(row)
            if requested.intersection(activity.files_affected):
                matches.append(activity)
            if len(matches) >= limit:
                break
        return matches

    def save_activity(self, activity: "EngineeringActivity") -> None:
        """Persist an immutable synthesized activity without overwriting prior data."""
        with self._connection:
            self._connection.execute(
                """
                INSERT OR IGNORE INTO activities (
                    id, session_id, summary, intent_reasoning, provenance,
                    evidence_ids, files_affected, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    activity.id,
                    activity.session_id,
                    activity.summary,
                    activity.intent_reasoning,
                    activity.provenance,
                    json.dumps(activity.evidence_ids),
                    json.dumps(activity.files_affected),
                    activity.created_at.isoformat(),
                ),
            )

    def link_activity_memory(self, activity_id: str, memory_id: str) -> None:
        """Record that a durable memory was derived from an activity."""
        with self._connection:
            self._connection.execute(
                "INSERT OR IGNORE INTO activity_memories (activity_id, memory_id) VALUES (?, ?)",
                (activity_id, memory_id),
            )

    def _memory_from_row(self, row: sqlite3.Row) -> EngineeringMemory:
        """Reconstitute a validated model and all relational file evidence."""
        file_rows = self._connection.execute(
            "SELECT file_path FROM evidence_files WHERE memory_id = ? ORDER BY rowid",
            (row["id"],),
        ).fetchall()
        files_affected = [file_row["file_path"] for file_row in file_rows]

        return EngineeringMemory(
            id=row["id"],
            type=row["type"],
            statement=row["statement"],
            confidence_score=row["confidence_score"],
            status=row["status"],
            related_memories=json.loads(row["related_memories"]),
            evidence=Evidence(
                commit_hash=row["commit_hash"],
                files_affected=files_affected,
                source_type=row["source_type"],
            ),
        )

    @staticmethod
    def _activity_from_row(row: sqlite3.Row) -> "EngineeringActivity":
        """Reconstitute an immutable activity from its normalized row."""
        from chronos.core.evidence.models import EngineeringActivity

        return EngineeringActivity(
            id=row["id"],
            session_id=row["session_id"],
            summary=row["summary"],
            intent_reasoning=row["intent_reasoning"],
            provenance=row["provenance"],
            evidence_ids=json.loads(row["evidence_ids"]),
            files_affected=json.loads(row["files_affected"]),
            created_at=row["created_at"],
        )

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._connection.close()

    def __enter__(self) -> "MemoryStore":
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.close()
