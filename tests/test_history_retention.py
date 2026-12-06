from __future__ import annotations

import sqlite3
import time
from pathlib import Path

from orch.config import DeploymentConfig, HistoryConfig, OrchConfig, ProviderConfig, RoleTarget, RoutingPolicy
from orch.router import OrchestratorEngine
from orch.storage import BlackboardStore, HistoryRecord


def _engine(root: Path, history: HistoryConfig) -> OrchestratorEngine:
    config = OrchConfig(
        deployment=DeploymentConfig(db_path=".orch/history.db"),
        providers={"openrouter": ProviderConfig(auth="api_key")},
        routing_policy=RoutingPolicy(roles={"worker": RoleTarget(provider="openrouter")}),
        history=history,
    )
    return OrchestratorEngine(root, config)


def _record() -> HistoryRecord:
    return HistoryRecord(
        session_id="session", task_id="task", agent_id="agent", role="worker",
        provider="openrouter", auth_mode="api_key", requested_model="model",
        routed_model="model", action_type="code_execution", summary="done",
        files_touched=["src/app.py"], diff_stat="1 file changed",
    )


def test_disabled_history_does_not_record_turns(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("ORCH_COORDINATION_DB", str(tmp_path / "coordination.db"))
    engine = _engine(tmp_path, HistoryConfig(enabled=False))

    engine._record_history(_record())

    assert engine.store.query_history() == []


def test_track_diffs_false_keeps_usage_without_file_diffs(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("ORCH_COORDINATION_DB", str(tmp_path / "coordination.db"))
    engine = _engine(tmp_path, HistoryConfig(track_diffs=False))
    record = _record()

    engine._record_history(record)

    stored = engine.store.query_history()[0]
    assert stored["files_touched"] == []
    assert stored["diff_stat"] == ""


def test_retention_prunes_expired_model_history(tmp_path: Path) -> None:
    store = BlackboardStore(tmp_path / "history.db")
    record_id = store.record_history(_record())
    with sqlite3.connect(store.db_path) as conn:
        conn.execute("UPDATE model_history SET ts=? WHERE event_id=?", (time.time() - 2 * 86400, record_id))

    assert store.prune_history(1) == 1
    assert store.query_history() == []
