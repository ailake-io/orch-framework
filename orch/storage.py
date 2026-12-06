from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from orch.security import SecretRedactor


@dataclass
class HistoryRecord:
    session_id: str
    task_id: str
    agent_id: str
    role: str
    provider: str
    auth_mode: str
    requested_model: str
    routed_model: str
    action_type: str
    summary: str
    files_touched: list[str] = field(default_factory=list)
    diff_stat: str = ""
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: int = 0
    status: str = "completed"
    parent_event_id: int | None = None


class SharedStateConflict(RuntimeError):
    """Raised when a compare-and-swap update used a stale workspace revision."""


class BlackboardStore:
    """SQLite WAL state store for shared Blackboard events, file locks, and per-model history."""

    def __init__(self, db_path: Path, redactor: SecretRedactor | None = None) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.redactor = redactor or SecretRedactor()
        self._subscribers: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]] = []
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS blackboard_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    agent_id TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    contract_key TEXT,
                    payload_json TEXT NOT NULL,
                    redacted_count INTEGER DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS file_locks (
                    file_path TEXT PRIMARY KEY,
                    agent_id TEXT NOT NULL,
                    intent TEXT NOT NULL,
                    lease_expires_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS model_history (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    session_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    parent_event_id INTEGER,
                    agent_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    auth_mode TEXT NOT NULL,
                    requested_model TEXT NOT NULL,
                    routed_model TEXT NOT NULL,
                    action_type TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    files_touched_json TEXT NOT NULL,
                    diff_stat TEXT NOT NULL,
                    prompt_tokens INTEGER DEFAULT 0,
                    cached_tokens INTEGER DEFAULT 0,
                    completion_tokens INTEGER DEFAULT 0,
                    cost_usd REAL DEFAULT 0.0,
                    latency_ms INTEGER DEFAULT 0,
                    status TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS shared_workspace_state (
                    namespace TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    revision INTEGER NOT NULL,
                    state_json TEXT NOT NULL,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY(namespace, run_id)
                );

                CREATE TABLE IF NOT EXISTS shared_workspace_artifacts (
                    namespace TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    artifact_path TEXT NOT NULL,
                    content BLOB NOT NULL,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY(namespace, run_id, task_id, artifact_path)
                );

                CREATE INDEX IF NOT EXISTS idx_bb_agent ON blackboard_events(agent_id);
                CREATE INDEX IF NOT EXISTS idx_hist_model ON model_history(provider, routed_model);
                CREATE INDEX IF NOT EXISTS idx_hist_session ON model_history(session_id);
                """
            )

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._subscribers.append((loop, q))
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscribers = [(loop, queue) for loop, queue in self._subscribers if queue is not q]

    @staticmethod
    def _enqueue_notification(q: asyncio.Queue[dict[str, Any]], event: dict[str, Any]) -> None:
        q.put_nowait(event)

    def _notify(self, event: dict[str, Any]) -> None:
        for loop, q in list(self._subscribers):
            try:
                loop.call_soon_threadsafe(self._enqueue_notification, q, event)
            except RuntimeError:
                self.unsubscribe(q)

    def publish_event(
        self,
        agent_id: str,
        provider: str,
        model: str,
        event_type: str,
        payload: dict[str, Any],
        contract_key: str | None = None,
    ) -> int:
        raw_json = json.dumps(payload, ensure_ascii=False)
        clean_json, redacted_count = self.redactor.redact(raw_json)
        now = time.time()

        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO blackboard_events
                (ts, agent_id, provider, model, event_type, contract_key, payload_json, redacted_count)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (now, agent_id, provider, model, event_type, contract_key, clean_json, redacted_count),
            )
            event_id = int(cur.lastrowid)

        event_dict = {
            "id": event_id,
            "ts": now,
            "agent_id": agent_id,
            "provider": provider,
            "model": model,
            "event_type": event_type,
            "contract_key": contract_key,
            "payload": json.loads(clean_json),
            "redacted_count": redacted_count,
        }
        self._notify(event_dict)
        return event_id

    def get_delta_events(self, last_seen_id: int, exclude_agent: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if exclude_agent:
                rows = conn.execute(
                    "SELECT * FROM blackboard_events WHERE id > ? AND agent_id != ? ORDER BY id ASC",
                    (last_seen_id, exclude_agent),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM blackboard_events WHERE id > ? ORDER BY id ASC",
                    (last_seen_id,),
                ).fetchall()

        return [
            {
                "id": r["id"],
                "ts": r["ts"],
                "agent_id": r["agent_id"],
                "provider": r["provider"],
                "model": r["model"],
                "event_type": r["event_type"],
                "contract_key": r["contract_key"],
                "payload": json.loads(r["payload_json"]),
            }
            for r in rows
        ]

    def acquire_lock(self, file_path: str, agent_id: str, intent: str, ttl_seconds: int = 120) -> tuple[bool, str]:
        now = time.time()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            row = conn.execute(
                "SELECT agent_id, intent, lease_expires_at FROM file_locks WHERE file_path = ?",
                (file_path,),
            ).fetchone()

            if row and row["lease_expires_at"] > now and row["agent_id"] != agent_id:
                conn.execute("COMMIT;")
                return False, f"Locked by {row['agent_id']} ({row['intent']})"

            conn.execute(
                """
                INSERT INTO file_locks (file_path, agent_id, intent, lease_expires_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(file_path) DO UPDATE SET
                    agent_id = excluded.agent_id,
                    intent = excluded.intent,
                    lease_expires_at = excluded.lease_expires_at
                """,
                (file_path, agent_id, intent, now + ttl_seconds),
            )
            conn.execute("COMMIT;")

        self._notify({"event_type": "lock_acquired", "agent_id": agent_id, "file_path": file_path, "intent": intent})
        return True, "Lock acquired"

    def release_lock(self, file_path: str, agent_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM file_locks WHERE file_path = ? AND agent_id = ?", (file_path, agent_id))
        self._notify({"event_type": "lock_released", "agent_id": agent_id, "file_path": file_path})

    def renew_lock(self, file_path: str, agent_id: str, ttl_seconds: int = 120) -> bool:
        """Extend an unexpired lease only when it is still owned by this process."""
        now = time.time()
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE file_locks SET lease_expires_at = ? "
                "WHERE file_path = ? AND agent_id = ? AND lease_expires_at > ?",
                (now + ttl_seconds, file_path, agent_id, now),
            )
        return cur.rowcount == 1

    def list_active_locks(self) -> list[dict[str, Any]]:
        now = time.time()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT file_path, agent_id, intent, lease_expires_at FROM file_locks WHERE lease_expires_at > ?",
                (now,),
            ).fetchall()
        return [dict(r) for r in rows]

    def record_history(self, rec: HistoryRecord) -> int:
        clean_summary, _ = self.redactor.redact(rec.summary)
        now = time.time()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO model_history (
                    ts, session_id, task_id, parent_event_id, agent_id, role,
                    provider, auth_mode, requested_model, routed_model, action_type,
                    summary, files_touched_json, diff_stat, prompt_tokens,
                    cached_tokens, completion_tokens, cost_usd, latency_ms, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    rec.session_id,
                    rec.task_id,
                    rec.parent_event_id,
                    rec.agent_id,
                    rec.role,
                    rec.provider,
                    rec.auth_mode,
                    rec.requested_model,
                    rec.routed_model,
                    rec.action_type,
                    clean_summary,
                    json.dumps(rec.files_touched),
                    rec.diff_stat,
                    rec.prompt_tokens,
                    rec.cached_tokens,
                    rec.completion_tokens,
                    rec.cost_usd,
                    rec.latency_ms,
                    rec.status,
                ),
            )
            hist_id = int(cur.lastrowid)

        self._notify(
            {
                "event_type": "history_recorded",
                "event_id": hist_id,
                "agent_id": rec.agent_id,
                "provider": rec.provider,
                "routed_model": rec.routed_model,
                "action_type": rec.action_type,
                "summary": clean_summary,
                "cost_usd": rec.cost_usd,
            }
        )
        return hist_id

    def prune_history(self, retention_days: int) -> int:
        cutoff = time.time() - retention_days * 86400
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM model_history WHERE ts < ?", (cutoff,))
            return cur.rowcount

    def get_shared_workspace_state(self, namespace: str, run_id: str) -> tuple[int, dict[str, Any]] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT revision, state_json FROM shared_workspace_state WHERE namespace=? AND run_id=?",
                (namespace, run_id),
            ).fetchone()
        if row is None:
            return None
        return int(row["revision"]), json.loads(row["state_json"])

    def put_shared_workspace_state(
        self, namespace: str, run_id: str, state: dict[str, Any], expected_revision: int | None
    ) -> int:
        encoded = json.dumps(state, ensure_ascii=False)
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT revision FROM shared_workspace_state WHERE namespace=? AND run_id=?",
                (namespace, run_id),
            ).fetchone()
            actual_revision = int(row["revision"]) if row else None
            if actual_revision != expected_revision:
                conn.execute("ROLLBACK")
                raise SharedStateConflict(f"workspace state changed (expected revision {expected_revision}, found {actual_revision})")
            revision = (actual_revision or 0) + 1
            conn.execute(
                """INSERT INTO shared_workspace_state(namespace,run_id,revision,state_json,updated_at)
                   VALUES(?,?,?,?,?) ON CONFLICT(namespace,run_id) DO UPDATE SET
                   revision=excluded.revision,state_json=excluded.state_json,updated_at=excluded.updated_at""",
                (namespace, run_id, revision, encoded, time.time()),
            )
            conn.execute("COMMIT")
        return revision

    def put_shared_workspace_artifact(
        self, namespace: str, run_id: str, task_id: str, artifact_path: str, content: bytes
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO shared_workspace_artifacts(namespace,run_id,task_id,artifact_path,content,updated_at)
                   VALUES(?,?,?,?,?,?) ON CONFLICT(namespace,run_id,task_id,artifact_path) DO UPDATE SET
                   content=excluded.content,updated_at=excluded.updated_at""",
                (namespace, run_id, task_id, artifact_path, content, time.time()),
            )

    def get_shared_workspace_artifact(
        self, namespace: str, run_id: str, task_id: str, artifact_path: str
    ) -> bytes | None:
        with self._connect() as conn:
            row = conn.execute(
                """SELECT content FROM shared_workspace_artifacts
                   WHERE namespace=? AND run_id=? AND task_id=? AND artifact_path=?""",
                (namespace, run_id, task_id, artifact_path),
            ).fetchone()
        return bytes(row["content"]) if row else None

    def query_history(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM model_history ORDER BY event_id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        results = []
        for r in rows:
            item = dict(r)
            item["files_touched"] = json.loads(item.pop("files_touched_json"))
            results.append(item)
        return results
