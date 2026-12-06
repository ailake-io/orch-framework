from __future__ import annotations

import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from orch.coordination_migration import migrate_sqlite_coordination_to_postgres
from orch.storage import BlackboardStore, CoordinationQuotaExceeded, PostgresBlackboardStore, SharedStateConflict


@pytest.fixture
def postgres_store():
    psycopg = pytest.importorskip("psycopg")
    from psycopg.conninfo import make_conninfo

    database_url = os.getenv("ORCH_TEST_POSTGRES_URL")
    if not database_url:
        pytest.skip("set ORCH_TEST_POSTGRES_URL to run PostgreSQL integration tests")
    schema = f"orch_test_{uuid.uuid4().hex}"
    with psycopg.connect(database_url, autocommit=True) as connection:
        connection.execute(f'CREATE SCHEMA "{schema}"')
    isolated_url = make_conninfo(database_url, options=f"-c search_path={schema}")
    store = PostgresBlackboardStore(isolated_url, redactor=None)
    try:
        yield store
    finally:
        store.close()
        with psycopg.connect(database_url, autocommit=True) as connection:
            connection.execute(f'DROP SCHEMA "{schema}" CASCADE')


def test_postgres_coordination_storage_and_shared_rate_limits(postgres_store) -> None:
    store = postgres_store
    namespace = "repo:" + "a" * 24
    event_id = store.publish_event(
        f"{namespace}|agent", "provider", "model", "test", {"ok": True},
        coordination_namespace=namespace, max_namespace_events=1,
    )
    assert store.get_delta_events(0, coordination_namespace=namespace, limit=10)[0]["id"] == event_id
    with pytest.raises(CoordinationQuotaExceeded):
        store.publish_event(
            f"{namespace}|agent", "provider", "model", "test", {},
            coordination_namespace=namespace, max_namespace_events=1,
        )

    key = f"{namespace}:workspace:run"
    barrier = Barrier(12)

    def acquire(index: int) -> bool:
        barrier.wait(timeout=5)
        return store.acquire_lock(key, f"owner-{index}", "test", 30)[0]

    with ThreadPoolExecutor(max_workers=12) as executor:
        assert sum(executor.map(acquire, range(12))) == 1

    state = {"run_id": "run-123456", "tasks": {}}
    assert store.put_shared_workspace_state("workspace:" + "b" * 24, "run-123456", state, None) == 1
    with pytest.raises(SharedStateConflict):
        store.put_shared_workspace_state("workspace:" + "b" * 24, "run-123456", state, None)
    store.put_shared_workspace_artifact(
        "workspace:" + "b" * 24, "run-123456", "api", "schema.json", b"{}",
        max_artifacts=1, max_total_bytes=10,
    )
    with pytest.raises(CoordinationQuotaExceeded):
        store.put_shared_workspace_artifact(
            "workspace:" + "b" * 24, "run-123456", "web", "schema.json", b"{}",
            max_artifacts=1, max_total_bytes=10,
        )

    second_instance = PostgresBlackboardStore(store.database_url)
    try:
        assert store.allow_rate_limited_request("worker-1", 1) == (True, 0)
        allowed, retry_after = second_instance.allow_rate_limited_request("worker-1", 1)
        assert not allowed and retry_after > 0
        assert store.storage_size_bytes() > 0
    finally:
        second_instance.close()


def test_migrate_sqlite_coordination_data_to_postgres(postgres_store, tmp_path) -> None:
    source = BlackboardStore(tmp_path / "source.db")
    namespace = "repo:" + "c" * 24
    workspace_namespace = "workspace:" + "d" * 24
    source.publish_event(
        f"{namespace}|agent", "provider", "model", "migrated", {"ok": True},
        coordination_namespace=namespace,
    )
    source.acquire_lock(f"{namespace}:workspace:run", "owner", "turn", 60)
    state = {"run_id": "migrated-123456", "tasks": {}}
    source.put_shared_workspace_state(workspace_namespace, "migrated-123456", state, None)
    source.put_shared_workspace_artifact(
        workspace_namespace, "migrated-123456", "api", "schema.json", b"{}",
        max_artifacts=1, max_total_bytes=10,
    )
    source.allow_rate_limited_request("worker", 10)

    counts = migrate_sqlite_coordination_to_postgres(source.db_path, postgres_store)

    assert counts == {
        "blackboard_events": 1,
        "file_locks": 1,
        "shared_workspace_state": 1,
        "shared_workspace_artifacts": 1,
        "coordination_rate_limits": 1,
    }
    assert postgres_store.get_delta_events(0, coordination_namespace=namespace)[0]["payload"] == {"ok": True}
    assert postgres_store.get_shared_workspace_state(workspace_namespace, "migrated-123456")[1] == state
    assert postgres_store.get_shared_workspace_artifact(
        workspace_namespace, "migrated-123456", "api", "schema.json"
    ) == b"{}"
