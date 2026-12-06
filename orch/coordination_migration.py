from __future__ import annotations

import sqlite3
from pathlib import Path

from orch.storage import PostgresBlackboardStore

COORDINATION_TABLES = (
    "blackboard_events",
    "file_locks",
    "shared_workspace_state",
    "shared_workspace_artifacts",
    "coordination_rate_limits",
)


def migrate_sqlite_coordination_to_postgres(
    sqlite_path: Path, target: PostgresBlackboardStore, *, batch_size: int = 1000
) -> dict[str, int]:
    """Copy coordination data into an empty PostgreSQL backend in one transaction."""
    if not 1 <= batch_size <= 10000:
        raise ValueError("batch_size must be between 1 and 10000")
    sqlite_path = sqlite_path.expanduser().resolve()
    if not sqlite_path.is_file():
        raise FileNotFoundError(sqlite_path)

    source = sqlite3.connect(sqlite_path)
    source.row_factory = sqlite3.Row
    try:
        available = {
            row["name"] for row in source.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        tables = [table for table in COORDINATION_TABLES if table in available]
        if not tables:
            raise ValueError("source SQLite database has no coordination tables")

        counts: dict[str, int] = {}
        with target._connect() as destination:
            nonempty = [
                table for table in COORDINATION_TABLES
                if int(destination.execute(f"SELECT COUNT(*) AS count FROM {table}").fetchone()["count"]) > 0
            ]
            if nonempty:
                raise ValueError(f"target PostgreSQL tables must be empty: {', '.join(nonempty)}")

            destination.execute("BEGIN")
            try:
                for table in tables:
                    cursor = source.execute(f"SELECT * FROM {table}")
                    columns = [item[0] for item in cursor.description]
                    names = ", ".join(f'"{name}"' for name in columns)
                    placeholders = ", ".join("?" for _ in columns)
                    insert = f"INSERT INTO {table} ({names}) VALUES ({placeholders})"
                    copied = 0
                    while rows := cursor.fetchmany(batch_size):
                        destination.executemany(insert, [tuple(row) for row in rows])
                        copied += len(rows)
                    counts[table] = copied

                destination.execute(
                    "UPDATE blackboard_events SET coordination_namespace=split_part(agent_id, '|', 1) "
                    "WHERE coordination_namespace IS NULL AND position('|' in agent_id)>0 "
                    "AND split_part(agent_id, '|', 1) ~ '^(repo|workspace):'"
                )
                for table, column in (("blackboard_events", "id"),):
                    destination.execute(
                        f"SELECT setval(pg_get_serial_sequence('{table}', '{column}'), "
                        f"COALESCE(MAX({column}), 1), MAX({column}) IS NOT NULL) FROM {table}"
                    )
                destination.execute("COMMIT")
            except Exception:
                destination.execute("ROLLBACK")
                raise
        return counts
    finally:
        source.close()
