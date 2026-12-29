from __future__ import annotations

import asyncio
from contextlib import contextmanager
import json
import os
import queue
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from orch.security import SecretRedactor


def is_production_mode(deployment_mode: str | None = None) -> bool:
    """True when running in production (deployment.mode server/cloud or ORCH_ENV=production)."""
    env = os.getenv("ORCH_ENV", "").strip().lower()
    if env in {"prod", "production"}:
        return True
    return deployment_mode in {"server", "cloud"}


def resolve_postgres_url(*env_vars: str) -> str | None:
    """Resolve a PostgreSQL connection URL from the first configured env var or *_FILE secret."""
    for env_var in env_vars:
        if not env_var:
            continue
        direct = os.getenv(env_var, "").strip()
        file_var = f"{env_var}_FILE"
        file_path = os.getenv(file_var, "").strip()
        if direct and file_path:
            raise ValueError(f"Set only one of {env_var} or {file_var}")
        url = ""
        if file_path:
            try:
                url = Path(file_path).expanduser().read_text(encoding="utf-8").strip()
            except OSError as exc:
                raise ValueError(f"cannot read database URL file '{file_path}': {exc}") from exc
        elif direct:
            url = direct
        if url:
            if not url.startswith(("postgres://", "postgresql://")):
                raise ValueError(f"{env_var} must use postgres:// or postgresql://")
            return url
    return None


def create_store(
    repo_root: Path,
    *,
    db_path: str = ".orch/state.db",
    deployment_mode: str = "local",
    database_url_env: str = "ORCH_DATABASE_URL",
    redactor: SecretRedactor | None = None,
) -> BlackboardStore:
    """Build the appropriate state store: PostgreSQL when configured or required in production, SQLite locally."""
    url = resolve_postgres_url(database_url_env)
    if url:
        return PostgresBlackboardStore(url, redactor=redactor)
    if is_production_mode(deployment_mode):
        raise RuntimeError(
            f"SQLite is disabled in production mode (deployment.mode={deployment_mode!r}, "
            f"ORCH_ENV={os.getenv('ORCH_ENV', '')!r}). Configure PostgreSQL via {database_url_env} "
            f"(or {database_url_env}_FILE) and install the postgres extra: pip install 'orch-ai[postgres]'."
        )
    return BlackboardStore(repo_root / db_path, redactor=redactor)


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
    namespace: str | None = None


class SharedStateConflict(RuntimeError):
    """Raised when a compare-and-swap update used a stale workspace revision."""


class CoordinationQuotaExceeded(RuntimeError):
    """Raised when a namespace or workspace reaches a configured storage quota."""

    def __init__(self, message: str, status_code: int = 413) -> None:
        super().__init__(message)
        self.status_code = status_code


class BlackboardStore:
    """SQLite WAL state store for shared Blackboard events, file locks, and per-model history."""

    def __init__(
        self,
        db_path: Path,
        redactor: SecretRedactor | None = None,
        *,
        max_database_bytes: int | None = None,
    ) -> None:
        self.db_path = db_path
        self.max_database_bytes = max_database_bytes
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.redactor = redactor or SecretRedactor()
        self._subscribers: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]] = []
        self._pool: queue.LifoQueue[sqlite3.Connection] = queue.LifoQueue(maxsize=32)
        self._closed = False
        self._max_pages: int | None = None
        self._init_schema()

    def _new_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0, isolation_level=None, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        if self.max_database_bytes is not None:
            if self._max_pages is None:
                page_size = int(conn.execute("PRAGMA page_size").fetchone()[0])
                self._max_pages = max(1, self.max_database_bytes // page_size)
            conn.execute(f"PRAGMA max_page_count={self._max_pages}")
        return conn

    @contextmanager
    def _connect(self):
        # Bounded LIFO connection pool: avoids per-call open/PRAGMA overhead without leaking
        # thread-local connections when short-lived worker threads exit.
        try:
            conn = self._pool.get_nowait()
        except queue.Empty:
            conn = self._new_connection()
        try:
            yield conn
        except BaseException:
            if conn.in_transaction:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
            raise
        finally:
            if self._closed:
                conn.close()
            else:
                if conn.in_transaction:
                    try:
                        conn.execute("ROLLBACK")
                    except sqlite3.Error:
                        pass
                try:
                    self._pool.put_nowait(conn)
                except queue.Full:
                    conn.close()

    def close(self) -> None:
        """Close all pooled SQLite connections."""
        self._closed = True
        while True:
            try:
                conn = self._pool.get_nowait()
            except queue.Empty:
                break
            try:
                conn.close()
            except sqlite3.Error:
                pass

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")  # persistent per database file
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS blackboard_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    coordination_namespace TEXT,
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
                    coordination_namespace TEXT,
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

                CREATE TABLE IF NOT EXISTS coordination_rate_limits (
                    principal TEXT PRIMARY KEY,
                    window_start INTEGER NOT NULL,
                    request_count INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS blackboard_namespace_counts (
                    namespace TEXT PRIMARY KEY,
                    event_count INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    applied_at REAL NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_bb_agent ON blackboard_events(agent_id);
                CREATE INDEX IF NOT EXISTS idx_bb_ts ON blackboard_events(ts);
                CREATE INDEX IF NOT EXISTS idx_hist_model ON model_history(provider, routed_model);
                CREATE INDEX IF NOT EXISTS idx_hist_session ON model_history(session_id);
                CREATE INDEX IF NOT EXISTS idx_workspace_state_updated ON shared_workspace_state(updated_at);
                """
            )
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(blackboard_events)")}
            if "coordination_namespace" not in columns:
                conn.execute("ALTER TABLE blackboard_events ADD COLUMN coordination_namespace TEXT")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_bb_namespace_id ON blackboard_events(coordination_namespace, id)"
            )
            hist_columns = {row["name"] for row in conn.execute("PRAGMA table_info(model_history)")}
            if "coordination_namespace" not in hist_columns:
                conn.execute("ALTER TABLE model_history ADD COLUMN coordination_namespace TEXT")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_hist_namespace_id ON model_history(coordination_namespace, event_id)"
            )
            legacy_rows = conn.execute(
                "SELECT id, agent_id FROM blackboard_events WHERE coordination_namespace IS NULL AND instr(agent_id, '|') > 0"
            ).fetchall()
            migrated = []
            for row in legacy_rows:
                namespace = row["agent_id"].split("|", 1)[0]
                if namespace.startswith(("repo:", "workspace:")):
                    migrated.append((namespace, row["id"]))
            if migrated:
                conn.executemany(
                    "UPDATE blackboard_events SET coordination_namespace=? WHERE id=?", migrated
                )
            now = time.time()
            for version, name in ((1, "initial_schema"), (2, "coordination_namespace_columns")):
                conn.execute(
                    "INSERT INTO schema_migrations(version, name, applied_at) VALUES (?, ?, ?) "
                    "ON CONFLICT(version) DO NOTHING",
                    (version, name, now),
                )

    def schema_version(self) -> int:
        """Return the highest applied schema migration version."""
        with self._connect() as conn:
            row = conn.execute("SELECT COALESCE(MAX(version), 0) AS version FROM schema_migrations").fetchone()
        return int(row["version"]) if row else 0

    def _serialize_key(self, conn: Any, key: str) -> None:
        """Serialize multi-statement quota and lease checks where the backend needs it."""
        return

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

    def _emit_distributed_notification(self, conn: Any, kind: str, metadata: dict[str, Any]) -> None:
        """Hook overridden by PostgresBlackboardStore to publish lightweight LISTEN/NOTIFY signals."""
        return

    def publish_event(
        self,
        agent_id: str,
        provider: str,
        model: str,
        event_type: str,
        payload: dict[str, Any],
        contract_key: str | None = None,
        coordination_namespace: str | None = None,
        max_namespace_events: int | None = None,
    ) -> int:
        raw_json = json.dumps(payload, ensure_ascii=False)
        clean_json, redacted_count = self.redactor.redact(raw_json)
        now = time.time()

        with self._connect() as conn:
            if coordination_namespace is not None and max_namespace_events is not None:
                conn.execute("BEGIN IMMEDIATE")
                self._serialize_key(conn, f"blackboard:{coordination_namespace}")
                # Running counter instead of COUNT(*) per publish (O(events) under the write lock).
                # A missing row is backfilled once; pruning clears the rows so they are recounted.
                row = conn.execute(
                    "SELECT event_count FROM blackboard_namespace_counts WHERE namespace=?",
                    (coordination_namespace,),
                ).fetchone()
                if row is None:
                    count = conn.execute(
                        "SELECT COUNT(*) FROM blackboard_events WHERE coordination_namespace=?",
                        (coordination_namespace,),
                    ).fetchone()[0]
                    conn.execute(
                        "INSERT INTO blackboard_namespace_counts(namespace, event_count) VALUES (?, ?)",
                        (coordination_namespace, int(count)),
                    )
                else:
                    count = row[0]
                if count >= max_namespace_events:
                    conn.execute("ROLLBACK")
                    raise CoordinationQuotaExceeded(
                        f"namespace reached its limit of {max_namespace_events} retained Blackboard events",
                        status_code=429,
                    )
            cur = conn.execute(
                """
                INSERT INTO blackboard_events
                (ts, coordination_namespace, agent_id, provider, model, event_type, contract_key, payload_json, redacted_count)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (now, coordination_namespace, agent_id, provider, model, event_type, contract_key, clean_json, redacted_count),
            )
            event_id = int(cur.lastrowid)
            if coordination_namespace is not None and max_namespace_events is not None:
                conn.execute(
                    "UPDATE blackboard_namespace_counts SET event_count = event_count + 1 WHERE namespace=?",
                    (coordination_namespace,),
                )
                conn.execute("COMMIT")
            self._emit_distributed_notification(
                conn,
                "blackboard_event",
                {
                    "id": event_id,
                    "namespace": coordination_namespace,
                    "event_type": event_type,
                    "agent_id": agent_id,
                },
            )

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

    def get_delta_events(
        self,
        last_seen_id: int,
        exclude_agent: str | None = None,
        *,
        coordination_namespace: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        clauses = ["id > ?"]
        parameters: list[Any] = [last_seen_id]
        if coordination_namespace:
            clauses.append("coordination_namespace=?")
            parameters.append(coordination_namespace)
        if exclude_agent:
            clauses.append("agent_id != ?")
            parameters.append(
                f"{coordination_namespace}|{exclude_agent}" if coordination_namespace else exclude_agent
            )
        limit_clause = " LIMIT ?" if limit is not None else ""
        if limit is not None:
            parameters.append(limit)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM blackboard_events WHERE {' AND '.join(clauses)} ORDER BY id ASC{limit_clause}",
                tuple(parameters),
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
            self._serialize_key(conn, f"lease:{file_path}")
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
            deleted = conn.execute(
                "DELETE FROM file_locks WHERE file_path = ? AND agent_id = ?", (file_path, agent_id)
            ).rowcount
        if deleted:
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
                    ts, coordination_namespace, session_id, task_id, parent_event_id, agent_id, role,
                    provider, auth_mode, requested_model, routed_model, action_type,
                    summary, files_touched_json, diff_stat, prompt_tokens,
                    cached_tokens, completion_tokens, cost_usd, latency_ms, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    rec.namespace,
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

    def prune_history(self, retention_days: int, *, namespace: str | None = None) -> int:
        cutoff = time.time() - retention_days * 86400
        with self._connect() as conn:
            if namespace:
                cur = conn.execute(
                    "DELETE FROM model_history WHERE ts < ? AND coordination_namespace = ?",
                    (cutoff, namespace),
                )
            else:
                cur = conn.execute("DELETE FROM model_history WHERE ts < ?", (cutoff,))
            return cur.rowcount

    def prune_coordination_data(self, retention_days: int) -> dict[str, int]:
        cutoff = time.time() - retention_days * 86400
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            old_states = conn.execute(
                "SELECT namespace, run_id, state_json FROM shared_workspace_state WHERE updated_at < ?",
                (cutoff,),
            ).fetchall()
            expired_runs: list[tuple[str, str]] = []
            for row in old_states:
                try:
                    state = json.loads(row["state_json"])
                except json.JSONDecodeError:
                    state = {}
                tasks = state.get("tasks", {}) if isinstance(state, dict) else {}
                active = isinstance(tasks, dict) and any(
                    isinstance(task, dict) and task.get("status") == "running" for task in tasks.values()
                )
                if not active:
                    expired_runs.append((row["namespace"], row["run_id"]))
            artifact_delete = conn.executemany(
                "DELETE FROM shared_workspace_artifacts WHERE namespace=? AND run_id=?", expired_runs
            )
            artifacts = artifact_delete.rowcount
            state_delete = conn.executemany(
                "DELETE FROM shared_workspace_state WHERE namespace=? AND run_id=?", expired_runs
            )
            states = state_delete.rowcount
            events = conn.execute("DELETE FROM blackboard_events WHERE ts < ?", (cutoff,)).rowcount
            conn.execute("DELETE FROM blackboard_namespace_counts")
            locks = conn.execute("DELETE FROM file_locks WHERE lease_expires_at <= ?", (time.time(),)).rowcount
            conn.execute("DELETE FROM coordination_rate_limits WHERE window_start < ?", (int(time.time() // 60) * 60 - 3600,))
            conn.execute("COMMIT")
            return {"artifacts": artifacts, "states": states, "events": events, "locks": locks}

    def allow_rate_limited_request(self, principal: str, requests_per_minute: int) -> tuple[bool, int]:
        now = time.time()
        window_start = int(now // 60) * 60
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            self._serialize_key(conn, f"rate-limit:{principal}")
            row = conn.execute(
                "SELECT window_start, request_count FROM coordination_rate_limits WHERE principal=?", (principal,)
            ).fetchone()
            count = int(row["request_count"]) if row and int(row["window_start"]) == window_start else 0
            if count >= requests_per_minute:
                conn.execute("COMMIT")
                return False, max(1, window_start + 60 - int(now))
            conn.execute(
                "INSERT INTO coordination_rate_limits(principal,window_start,request_count) VALUES(?,?,?) "
                "ON CONFLICT(principal) DO UPDATE SET window_start=excluded.window_start, "
                "request_count=excluded.request_count",
                (principal, window_start, count + 1),
            )
            conn.execute("COMMIT")
            return True, 0

    def storage_size_bytes(self) -> int:
        candidates = (self.db_path, Path(f"{self.db_path}-wal"), Path(f"{self.db_path}-shm"))
        return sum(path.stat().st_size for path in candidates if path.exists())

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
        self,
        namespace: str,
        run_id: str,
        state: dict[str, Any],
        expected_revision: int | None,
        *,
        max_runs_per_namespace: int | None = None,
        max_state_bytes: int | None = None,
    ) -> int:
        encoded = json.dumps(state, ensure_ascii=False)
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            self._serialize_key(conn, f"workspace:{namespace}")
            row = conn.execute(
                "SELECT revision FROM shared_workspace_state WHERE namespace=? AND run_id=?",
                (namespace, run_id),
            ).fetchone()
            actual_revision = int(row["revision"]) if row else None
            if actual_revision != expected_revision:
                conn.execute("ROLLBACK")
                raise SharedStateConflict(f"workspace state changed (expected revision {expected_revision}, found {actual_revision})")
            if max_state_bytes is not None and len(encoded.encode("utf-8")) > max_state_bytes:
                conn.execute("ROLLBACK")
                raise CoordinationQuotaExceeded(f"workspace state exceeds its {max_state_bytes}-byte limit")
            if row is None and max_runs_per_namespace is not None:
                count = conn.execute(
                    "SELECT COUNT(*) FROM shared_workspace_state WHERE namespace=?", (namespace,)
                ).fetchone()[0]
                if count >= max_runs_per_namespace:
                    conn.execute("ROLLBACK")
                    raise CoordinationQuotaExceeded(
                        f"namespace reached its limit of {max_runs_per_namespace} retained workspace runs",
                        status_code=429,
                    )
            revision = (actual_revision or 0) + 1
            conn.execute(
                """INSERT INTO shared_workspace_state(namespace,run_id,revision,state_json,updated_at)
                   VALUES(?,?,?,?,?) ON CONFLICT(namespace,run_id) DO UPDATE SET
                   revision=excluded.revision,state_json=excluded.state_json,updated_at=excluded.updated_at""",
                (namespace, run_id, revision, encoded, time.time()),
            )
            conn.execute("COMMIT")
            self._emit_distributed_notification(
                conn,
                "workspace_state",
                {"namespace": namespace, "run_id": run_id, "revision": revision},
            )
        return revision

    def put_shared_workspace_artifact(
        self,
        namespace: str,
        run_id: str,
        task_id: str,
        artifact_path: str,
        content: bytes,
        *,
        max_artifacts: int,
        max_total_bytes: int,
    ) -> None:
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            self._serialize_key(conn, f"artifacts:{namespace}:{run_id}")
            existing = conn.execute(
                """SELECT length(content) FROM shared_workspace_artifacts
                   WHERE namespace=? AND run_id=? AND task_id=? AND artifact_path=?""",
                (namespace, run_id, task_id, artifact_path),
            ).fetchone()
            totals = conn.execute(
                """SELECT COUNT(*), COALESCE(SUM(length(content)), 0) FROM shared_workspace_artifacts
                   WHERE namespace=? AND run_id=?""",
                (namespace, run_id),
            ).fetchone()
            item_count = int(totals[0]) + (0 if existing else 1)
            total_bytes = int(totals[1]) - (int(existing[0]) if existing else 0) + len(content)
            if item_count > max_artifacts or total_bytes > max_total_bytes:
                conn.execute("ROLLBACK")
                raise CoordinationQuotaExceeded(
                    f"workspace artifact quota exceeded ({max_artifacts} files, {max_total_bytes} bytes)"
                )
            conn.execute(
                """INSERT INTO shared_workspace_artifacts(namespace,run_id,task_id,artifact_path,content,updated_at)
                   VALUES(?,?,?,?,?,?) ON CONFLICT(namespace,run_id,task_id,artifact_path) DO UPDATE SET
                   content=excluded.content,updated_at=excluded.updated_at""",
                (namespace, run_id, task_id, artifact_path, content, time.time()),
            )
            conn.execute("COMMIT")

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

    def query_history(
        self,
        limit: int = 100,
        *,
        namespace: str | None = None,
        agent_id: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        session_id: str | None = None,
        status: str | None = None,
        file_path: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if namespace:
            clauses.append("coordination_namespace = ?")
            params.append(namespace)
        if agent_id:
            clauses.append("agent_id = ?")
            params.append(agent_id)
        if provider:
            clauses.append("provider = ?")
            params.append(provider)
        if model:
            clauses.append("(routed_model = ? OR requested_model = ?)")
            params.extend([model, model])
        if session_id:
            clauses.append("session_id = ?")
            params.append(session_id)
        if status:
            clauses.append("status = ?")
            params.append(status)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        sql_limit = max(limit * 20, 5000) if file_path else limit
        params.append(sql_limit)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM model_history{where} ORDER BY event_id DESC LIMIT ?",
                tuple(params),
            ).fetchall()
        results = []
        needle = file_path.strip() if file_path else ""
        for r in rows:
            item = dict(r)
            files_touched = json.loads(item.pop("files_touched_json"))
            if needle and not any(needle == touched or needle in touched for touched in files_touched):
                continue
            item["files_touched"] = files_touched
            results.append(item)
            if len(results) >= limit:
                break
        return results


class _HybridRow(dict[str, Any]):
    """Mapping row compatible with the integer indexing used by SQLite callers."""

    def __getitem__(self, key: str | int) -> Any:
        if isinstance(key, int):
            return tuple(self.values())[key]
        return super().__getitem__(key)


def _hybrid_row_factory(cursor: Any):
    columns = tuple(column.name for column in cursor.description) if cursor.description else ()
    return lambda values: _HybridRow(zip(columns, values, strict=True))


class _PostgresCursor:
    def __init__(self, cursor: Any, lastrowid: int | None = None) -> None:
        self._cursor = cursor
        self.lastrowid = lastrowid

    @property
    def rowcount(self) -> int:
        return self._cursor.rowcount

    def fetchone(self) -> _HybridRow | None:
        return self._cursor.fetchone()

    def fetchall(self) -> list[_HybridRow]:
        return self._cursor.fetchall()


class _PostgresConnection:
    def __init__(self, connection: Any) -> None:
        self._connection = connection

    @staticmethod
    def _translate_error(exc: Exception) -> Exception:
        code = getattr(exc, "sqlstate", None)
        if code == "53100":
            return sqlite3.OperationalError("database or disk is full")
        if code in {"55P03", "57014", "53300", "57P03", "40001", "40P01"} or exc.__class__.__name__ in {
            "OperationalError", "InterfaceError", "PoolTimeout"
        }:
            return sqlite3.OperationalError("database is temporarily busy")
        return exc

    def execute(self, statement: str, parameters: tuple[Any, ...] = ()) -> _PostgresCursor:
        query = statement.replace("?", "%s")
        if query.strip().upper().rstrip(";") == "BEGIN IMMEDIATE":
            query = "BEGIN"
        returning = None
        lowered = query.lstrip().lower()
        if lowered.startswith("insert into blackboard_events") and " returning " not in lowered:
            query += " RETURNING id"
            returning = "id"
        elif lowered.startswith("insert into model_history") and " returning " not in lowered:
            query += " RETURNING event_id"
            returning = "event_id"
        try:
            cursor = self._connection.execute(query, parameters)
        except Exception as exc:
            translated = self._translate_error(exc)
            if translated is exc:
                raise
            raise translated from exc
        lastrowid = None
        if returning:
            row = cursor.fetchone()
            lastrowid = int(row[returning]) if row else None
        return _PostgresCursor(cursor, lastrowid)

    def executemany(self, statement: str, parameters: list[tuple[Any, ...]]) -> _PostgresCursor:
        try:
            cursor = self._connection.cursor()
            cursor.executemany(statement.replace("?", "%s"), parameters)
            return _PostgresCursor(cursor)
        except Exception as exc:
            translated = self._translate_error(exc)
            if translated is exc:
                raise
            raise translated from exc


class PostgresBlackboardStore(BlackboardStore):
    """PostgreSQL backend for remote coordination; local project history remains SQLite."""

    def __init__(self, database_url: str, redactor: SecretRedactor | None = None) -> None:
        try:
            from psycopg_pool import ConnectionPool, PoolTimeout
        except ImportError as exc:
            raise RuntimeError("PostgreSQL coordination requires the 'postgres' extra: pip install orch-ai[postgres]") from exc
        self.database_url = database_url
        self._pool_timeout_error = PoolTimeout
        self.db_path = Path(".")
        self.max_database_bytes = None
        self.redactor = redactor or SecretRedactor()
        self._subscribers = []
        self._pool = ConnectionPool(
            conninfo=database_url,
            min_size=1,
            max_size=_postgres_pool_size(),
            timeout=10,
            kwargs={"autocommit": True, "connect_timeout": 10, "row_factory": _hybrid_row_factory},
            configure=_configure_postgres_connection,
            open=True,
        )
        try:
            self._init_schema()
        except Exception:
            self._pool.close()
            raise

    @contextmanager
    def _connect(self):
        try:
            with self._pool.connection() as connection:
                yield _PostgresConnection(connection)
        except self._pool_timeout_error as exc:
            raise sqlite3.OperationalError("database connection pool is temporarily busy") from exc

    def _init_schema(self) -> None:
        schema = """
            CREATE TABLE IF NOT EXISTS blackboard_events (
                id BIGSERIAL PRIMARY KEY, ts DOUBLE PRECISION NOT NULL,
                coordination_namespace TEXT, agent_id TEXT NOT NULL, provider TEXT NOT NULL,
                model TEXT NOT NULL, event_type TEXT NOT NULL, contract_key TEXT,
                payload_json TEXT NOT NULL, redacted_count INTEGER DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS file_locks (
                file_path TEXT PRIMARY KEY, agent_id TEXT NOT NULL, intent TEXT NOT NULL,
                lease_expires_at DOUBLE PRECISION NOT NULL
            );
            CREATE TABLE IF NOT EXISTS model_history (
                event_id BIGSERIAL PRIMARY KEY, ts DOUBLE PRECISION NOT NULL,
                coordination_namespace TEXT, session_id TEXT NOT NULL,
                task_id TEXT NOT NULL, parent_event_id BIGINT, agent_id TEXT NOT NULL, role TEXT NOT NULL,
                provider TEXT NOT NULL, auth_mode TEXT NOT NULL, requested_model TEXT NOT NULL,
                routed_model TEXT NOT NULL, action_type TEXT NOT NULL, summary TEXT NOT NULL,
                files_touched_json TEXT NOT NULL, diff_stat TEXT NOT NULL, prompt_tokens INTEGER DEFAULT 0,
                cached_tokens INTEGER DEFAULT 0, completion_tokens INTEGER DEFAULT 0,
                cost_usd DOUBLE PRECISION DEFAULT 0.0, latency_ms INTEGER DEFAULT 0, status TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS shared_workspace_state (
                namespace TEXT NOT NULL, run_id TEXT NOT NULL, revision INTEGER NOT NULL,
                state_json TEXT NOT NULL, updated_at DOUBLE PRECISION NOT NULL,
                PRIMARY KEY(namespace, run_id)
            );
            CREATE TABLE IF NOT EXISTS shared_workspace_artifacts (
                namespace TEXT NOT NULL, run_id TEXT NOT NULL, task_id TEXT NOT NULL,
                artifact_path TEXT NOT NULL, content BYTEA NOT NULL, updated_at DOUBLE PRECISION NOT NULL,
                PRIMARY KEY(namespace, run_id, task_id, artifact_path)
            );
            CREATE INDEX IF NOT EXISTS idx_bb_agent ON blackboard_events(agent_id);
            CREATE INDEX IF NOT EXISTS idx_bb_ts ON blackboard_events(ts);
            CREATE INDEX IF NOT EXISTS idx_hist_model ON model_history(provider, routed_model);
            CREATE INDEX IF NOT EXISTS idx_hist_session ON model_history(session_id);
            CREATE INDEX IF NOT EXISTS idx_workspace_state_updated ON shared_workspace_state(updated_at);
            CREATE TABLE IF NOT EXISTS coordination_rate_limits (
                principal TEXT PRIMARY KEY, window_start BIGINT NOT NULL, request_count INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS blackboard_namespace_counts (
                namespace TEXT PRIMARY KEY, event_count BIGINT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version INTEGER PRIMARY KEY, name TEXT NOT NULL, applied_at DOUBLE PRECISION NOT NULL
            );
        """
        with self._connect() as conn:
            conn.execute("SELECT pg_advisory_lock(hashtextextended('orch-framework-schema', 0))")
            try:
                for statement in schema.split(";"):
                    if statement.strip():
                        conn.execute(statement)
                columns = conn.execute(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_schema=current_schema() AND table_name='blackboard_events'"
                ).fetchall()
                if "coordination_namespace" not in {row["column_name"] for row in columns}:
                    conn.execute("ALTER TABLE blackboard_events ADD COLUMN coordination_namespace TEXT")
                hist_columns = conn.execute(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_schema=current_schema() AND table_name='model_history'"
                ).fetchall()
                if "coordination_namespace" not in {row["column_name"] for row in hist_columns}:
                    conn.execute("ALTER TABLE model_history ADD COLUMN coordination_namespace TEXT")
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_hist_namespace_id ON model_history(coordination_namespace, event_id)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_bb_namespace_id ON blackboard_events(coordination_namespace, id)"
                )
                conn.execute(
                    "UPDATE blackboard_events SET coordination_namespace=split_part(agent_id, '|', 1) "
                    "WHERE coordination_namespace IS NULL AND position('|' in agent_id)>0 "
                    "AND split_part(agent_id, '|', 1) ~ '^(repo|workspace):'"
                )
                now = time.time()
                for version, name in ((1, "initial_schema"), (2, "coordination_namespace_columns")):
                    conn.execute(
                        "INSERT INTO schema_migrations(version, name, applied_at) VALUES (?, ?, ?) "
                        "ON CONFLICT(version) DO NOTHING",
                        (version, name, now),
                    )
            finally:
                conn.execute("SELECT pg_advisory_unlock(hashtextextended('orch-framework-schema', 0))")

    def _serialize_key(self, conn: Any, key: str) -> None:
        conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(?, 0))", (key,))

    def _emit_distributed_notification(self, conn: Any, kind: str, metadata: dict[str, Any]) -> None:
        payload = json.dumps({"kind": kind, **metadata}, ensure_ascii=False, separators=(",", ":"))
        if len(payload.encode("utf-8")) > 7500:
            payload = json.dumps({"kind": kind}, separators=(",", ":"))
        try:
            conn.execute("SELECT pg_notify(?, ?)", ("orch_events", payload))
        except Exception:
            pass

    def listen_notifications(
        self,
        *,
        channel: str = "orch_events",
        timeout: float = 1.0,
        max_events: int | None = None,
        stop_event: Any | None = None,
    ):
        """Yield parsed JSON payloads from PostgreSQL LISTEN/NOTIFY on ``channel``."""
        import re

        import psycopg

        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,62}", channel):
            raise ValueError(f"Invalid PostgreSQL NOTIFY channel name: {channel!r}")
        emitted = 0
        with psycopg.connect(self.database_url, autocommit=True) as conn:
            conn.execute(f"LISTEN {channel}")
            while True:
                if stop_event is not None and stop_event.is_set():
                    return
                for notify in conn.notifies(timeout=timeout):
                    try:
                        parsed = json.loads(notify.payload)
                    except json.JSONDecodeError:
                        parsed = {"raw": notify.payload}
                    yield parsed
                    emitted += 1
                    if max_events is not None and emitted >= max_events:
                        return
                    if stop_event is not None and stop_event.is_set():
                        return

    def storage_size_bytes(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT pg_database_size(current_database()) AS size").fetchone()
        return int(row["size"])

    def close(self) -> None:
        self._pool.close()


def _postgres_pool_size() -> int:
    import os

    value = os.getenv("ORCH_COORDINATION_DATABASE_POOL_SIZE", "16")
    try:
        size = int(value)
    except ValueError as exc:
        raise ValueError("ORCH_COORDINATION_DATABASE_POOL_SIZE must be an integer") from exc
    if not 1 <= size <= 128:
        raise ValueError("ORCH_COORDINATION_DATABASE_POOL_SIZE must be between 1 and 128")
    return size


def _configure_postgres_connection(connection: Any) -> None:
    connection.execute("SET statement_timeout = 15000")
    connection.execute("SET lock_timeout = 5000")
    connection.execute("SET idle_in_transaction_session_timeout = 15000")
