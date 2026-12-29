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


def test_query_history_and_reporter_filters(tmp_path: Path) -> None:
    from orch.history import HistoryReporter

    store = BlackboardStore(tmp_path / "history.db")
    e1 = store.record_history(
        HistoryRecord(
            session_id="sess-1", task_id="T-1", agent_id="planner", role="triage_router",
            provider="gemini", auth_mode="api_key", requested_model="gemini-3.5-flash-lite",
            routed_model="gemini-3.5-flash-lite", action_type="planning", summary="planned work",
            files_touched=[], cost_usd=0.001, status="completed",
        )
    )
    e2 = store.record_history(
        HistoryRecord(
            session_id="sess-1", task_id="T-2", parent_event_id=e1, agent_id="backend",
            role="architect_and_backend", provider="claude", auth_mode="api_key",
            requested_model="claude-sonnet-4-6", routed_model="claude-sonnet-4-6",
            action_type="code_execution", summary="implemented auth",
            files_touched=["orch/router.py", "orch/security.py"], cost_usd=0.05, status="completed",
        )
    )
    store.record_history(
        HistoryRecord(
            session_id="sess-2", task_id="T-3", parent_event_id=e2, agent_id="qa",
            role="qa_and_tests", provider="codex", auth_mode="api_key",
            requested_model="gpt-5-mini", routed_model="gpt-5.2-codex",
            action_type="code_execution", summary="test failed",
            files_touched=["tests/test_auth.py"], cost_usd=0.02, status="failed",
        )
    )

    assert [r["agent_id"] for r in store.query_history(agent_id="backend")] == ["backend"]
    assert [r["agent_id"] for r in store.query_history(provider="codex")] == ["qa"]
    assert [r["agent_id"] for r in store.query_history(model="gpt-5-mini")] == ["qa"]
    assert [r["agent_id"] for r in store.query_history(session_id="sess-1")] == ["backend", "planner"]
    assert [r["agent_id"] for r in store.query_history(status="failed")] == ["qa"]
    assert [r["agent_id"] for r in store.query_history(file_path="orch/security.py")] == ["backend"]
    assert [r["agent_id"] for r in store.query_history(file_path="security")] == ["backend"]

    reporter = HistoryReporter(store)
    by_model = reporter.summarize_by_model(provider="claude")
    assert len(by_model) == 1 and by_model[0]["model"] == "claude-sonnet-4-6"
    md = reporter.export_changelog("md", session_id="sess-1")
    assert f"parent: #{e1}" in md
    assert "test failed" not in md
