from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import pytest

from orch.storage import BlackboardStore, CoordinationQuotaExceeded


def test_blackboard_reads_are_namespace_scoped_and_use_index(tmp_path: Path) -> None:
    store = BlackboardStore(tmp_path / "coordination.db")
    namespace_a = "repo:" + "a" * 24
    namespace_b = "repo:" + "b" * 24
    store.publish_event(
        f"{namespace_a}|agent-a", "provider", "model", "event", {"value": "a"},
        coordination_namespace=namespace_a,
    )
    store.publish_event(
        f"{namespace_b}|agent-b", "provider", "model", "event", {"value": "b"},
        coordination_namespace=namespace_b,
    )

    events = store.get_delta_events(0, coordination_namespace=namespace_a, limit=500)

    assert [item["payload"] for item in events] == [{"value": "a"}]
    with store._connect() as conn:
        plan = conn.execute(
            "EXPLAIN QUERY PLAN SELECT id FROM blackboard_events "
            "WHERE coordination_namespace=? AND id>? ORDER BY id ASC LIMIT ?",
            (namespace_a, 0, 500),
        ).fetchall()
    assert any("idx_bb_namespace_id" in row["detail"] for row in plan)


def test_legacy_blackboard_rows_are_migrated_to_namespace_column(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    namespace = "repo:" + "c" * 24
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """CREATE TABLE blackboard_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, agent_id TEXT NOT NULL,
                provider TEXT NOT NULL, model TEXT NOT NULL, event_type TEXT NOT NULL,
                contract_key TEXT, payload_json TEXT NOT NULL, redacted_count INTEGER DEFAULT 0
            )"""
        )
        conn.execute(
            """INSERT INTO blackboard_events
               (ts,agent_id,provider,model,event_type,payload_json) VALUES(?,?,?,?,?,?)""",
            (time.time(), f"{namespace}|legacy-agent", "p", "m", "event", "{}"),
        )

    store = BlackboardStore(db_path)

    assert store.get_delta_events(0, coordination_namespace=namespace)[0]["agent_id"] == f"{namespace}|legacy-agent"


def test_remote_quotas_and_retention(tmp_path: Path) -> None:
    store = BlackboardStore(tmp_path / "coordination.db")
    namespace = "workspace:" + "d" * 24
    run_id = "123456abcdef"
    store.put_shared_workspace_state(namespace, run_id, {"run_id": run_id}, None)
    store.put_shared_workspace_artifact(
        namespace, run_id, "api", "contract.yaml", b"1234", max_artifacts=1, max_total_bytes=4
    )
    with pytest.raises(CoordinationQuotaExceeded):
        store.put_shared_workspace_artifact(
            namespace, run_id, "web", "contract.yaml", b"x", max_artifacts=1, max_total_bytes=4
        )
    with pytest.raises(CoordinationQuotaExceeded):
        store.put_shared_workspace_artifact(
            namespace, run_id, "api", "contract.yaml", b"12345", max_artifacts=1, max_total_bytes=4
        )

    event_namespace = "repo:" + "e" * 24
    store.publish_event(
        f"{event_namespace}|agent", "p", "m", "event", {},
        coordination_namespace=event_namespace, max_namespace_events=1,
    )
    with pytest.raises(CoordinationQuotaExceeded):
        store.publish_event(
            f"{event_namespace}|agent", "p", "m", "event", {},
            coordination_namespace=event_namespace, max_namespace_events=1,
        )

    old_run = "abcdef123456"
    new_run = "abcdef123457"
    active_run = "abcdef123458"
    store.put_shared_workspace_state(namespace, old_run, {"run_id": old_run}, None)
    store.put_shared_workspace_artifact(
        namespace, old_run, "api", "old.yaml", b"old", max_artifacts=1, max_total_bytes=10
    )
    store.put_shared_workspace_state(namespace, new_run, {"run_id": new_run}, None)
    store.put_shared_workspace_state(
        namespace, active_run, {"run_id": active_run, "tasks": {"long_task": {"status": "running"}}}, None
    )
    store.put_shared_workspace_artifact(
        namespace, active_run, "api", "active.yaml", b"active", max_artifacts=1, max_total_bytes=10
    )
    store.publish_event(
        f"{event_namespace}|old", "p", "m", "old", {}, coordination_namespace=event_namespace
    )
    store.acquire_lock("expired", "worker", "test", 30)
    cutoff = time.time() - 2 * 86400
    with store._connect() as conn:
        conn.execute("UPDATE shared_workspace_state SET updated_at=? WHERE namespace=? AND run_id=?", (cutoff, namespace, old_run))
        conn.execute("UPDATE shared_workspace_state SET updated_at=? WHERE namespace=? AND run_id=?", (cutoff, namespace, active_run))
        conn.execute("UPDATE blackboard_events SET ts=? WHERE event_type='old'", (cutoff,))
        conn.execute("UPDATE file_locks SET lease_expires_at=? WHERE file_path='expired'", (cutoff,))

    removed = store.prune_coordination_data(retention_days=1)

    assert removed == {"artifacts": 1, "states": 1, "events": 1, "locks": 1}
    assert store.get_shared_workspace_state(namespace, old_run) is None
    assert store.get_shared_workspace_state(namespace, new_run) is not None
    assert store.get_shared_workspace_state(namespace, active_run) is not None
    assert store.get_shared_workspace_artifact(namespace, old_run, "api", "old.yaml") is None
    assert store.get_shared_workspace_artifact(namespace, active_run, "api", "active.yaml") == b"active"


def test_coordination_store_applies_database_page_limit(tmp_path: Path) -> None:
    max_bytes = 10 * 1024 * 1024
    store = BlackboardStore(tmp_path / "limited.db", max_database_bytes=max_bytes)

    with store._connect() as conn:
        page_size = conn.execute("PRAGMA page_size").fetchone()[0]
        max_pages = conn.execute("PRAGMA max_page_count").fetchone()[0]

    assert max_pages == max_bytes // page_size


def test_persisted_rate_limit_is_shared_between_store_instances(tmp_path: Path) -> None:
    db_path = tmp_path / "shared-rate.db"
    first = BlackboardStore(db_path)
    second = BlackboardStore(db_path)

    assert first.allow_rate_limited_request("client-a", 1) == (True, 0)
    allowed, retry_after = second.allow_rate_limited_request("client-a", 1)

    assert not allowed
    assert retry_after > 0


def test_namespace_event_quota_uses_counter_and_recounts_after_prune(tmp_path) -> None:
    import time as _time

    import pytest as _pytest

    from orch.storage import BlackboardStore, CoordinationQuotaExceeded

    store = BlackboardStore(tmp_path / "q.db")
    ns = "repo:" + "a" * 24

    def publish():
        return store.publish_event("a", "p", "m", "e", {}, coordination_namespace=ns, max_namespace_events=2)

    publish()
    publish()
    with _pytest.raises(CoordinationQuotaExceeded):
        publish()
    with store._connect() as conn:
        assert conn.execute("SELECT event_count FROM blackboard_namespace_counts").fetchone()[0] == 2
        conn.execute("UPDATE blackboard_events SET ts=?", (_time.time() - 10 * 86400,))
    store.prune_coordination_data(1)
    publish()  # counter is rebuilt from the remaining (zero) events
