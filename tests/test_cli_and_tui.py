from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from orch import cli
from orch.config import DeploymentConfig, OrchConfig, ProviderConfig, RoleTarget, RoutingPolicy
from orch.drivers import DriverResult
from orch.mcp_server import SharedMCPServer
from orch.router import OrchestratorEngine
from orch.storage import BlackboardStore, HistoryRecord


def _init_git_repo(repo: Path) -> None:
    subprocess.run(["git", "init", "-q", "-b", "main", str(repo)], check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    (repo / "README.md").write_text("hello\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial"], cwd=repo, check=True)


def test_cli_init_trust_doctor_clean_and_history_filters(tmp_path: Path, monkeypatch, capsys) -> None:
    _init_git_repo(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("ORCH_COORDINATION_DB", str(tmp_path / "coordination.db"))

    def run_cli(*argv: str) -> str:
        monkeypatch.setattr(sys, "argv", ["orch", *argv])
        cli.main()
        return capsys.readouterr().out

    init_out = run_cli("init")
    assert "Created" in init_out
    assert (tmp_path / "agents.yaml").is_file()
    assert ".orch/" in (tmp_path / ".gitignore").read_text(encoding="utf-8")

    trust_out = run_cli("trust")
    assert "Trusting" in trust_out and "Recorded." in trust_out

    doctor_out = run_cli("doctor")
    doctor_data = json.loads(doctor_out)
    assert "storage" in doctor_data
    assert doctor_data["storage"]["backend"] == "sqlite"

    clean_out = run_cli("clean")
    assert "No managed worktrees found." in clean_out

    store = BlackboardStore(tmp_path / ".orch" / "state.db")
    p_id = store.record_history(
        HistoryRecord(
            session_id="s-cli", task_id="T-1", agent_id="backend", role="architect_and_backend",
            provider="claude", auth_mode="api_key", requested_model="claude-sonnet-4-6",
            routed_model="claude-sonnet-4-6", action_type="code_execution", summary="built api",
            files_touched=["api/routes.py"], cost_usd=0.04, status="completed",
        )
    )
    store.record_history(
        HistoryRecord(
            session_id="s-cli", task_id="T-2", parent_event_id=p_id, agent_id="qa", role="qa_and_tests",
            provider="codex", auth_mode="api_key", requested_model="gpt-5.2-codex",
            routed_model="gpt-5.2-codex", action_type="code_execution", summary="verified api",
            files_touched=["tests/test_api.py"], cost_usd=0.01, status="completed",
        )
    )
    store.close()

    hist_out = run_cli("history", "--agent", "qa", "--file", "test_api.py")
    assert "verified api" in hist_out
    assert f"parent=#{p_id}" in hist_out
    assert "built api" not in hist_out

    by_model_out = run_cli("history", "--by-model", "--provider", "claude")
    summary = json.loads(by_model_out)
    assert len(summary) == 1 and summary[0]["provider"] == "claude"

    export_out = run_cli("history", "--export", "json", "--limit", "1")
    exported = json.loads(export_out)
    assert len(exported) == 1 and exported[0]["agent_id"] == "qa"


def test_mcp_read_peer_artifact_redacts_secrets_and_blocks_escapes(tmp_path: Path) -> None:
    store = BlackboardStore(tmp_path / "state.db")
    peer_wt = tmp_path / ".orch" / "worktrees" / "backend"
    peer_wt.mkdir(parents=True)
    (peer_wt / "openapi.yaml").write_text(
        "token: sk-ant-abcdefghijklmnopqrstuvwxyz123456\nopenapi: 3.1.0\n",
        encoding="utf-8",
    )
    (peer_wt / ".env").write_text("SECRET=123\n", encoding="utf-8")

    server = SharedMCPServer(store, tmp_path, port=0)
    tool_names = {tool["name"] for tool in server.tool_definitions()}
    assert "read_peer_artifact" in tool_names

    ok_res = server.dispatch_tool("frontend", "read_peer_artifact", {
        "peer_agent_id": "backend",
        "file_path": "openapi.yaml",
    })
    assert ok_res["ok"] is True
    assert "openapi: 3.1.0" in ok_res["content"]
    assert "[REDACTED:ANTHROPIC_KEY]" in ok_res["content"]
    assert "sk-ant-" not in ok_res["content"]

    env_res = server.dispatch_tool("frontend", "read_peer_artifact", {
        "peer_agent_id": "backend",
        "file_path": ".env",
    })
    assert env_res["ok"] is False

    escape_res = server.dispatch_tool("frontend", "read_peer_artifact", {
        "peer_agent_id": "backend",
        "file_path": "../../../etc/passwd",
    })
    assert escape_res["ok"] is False

    bad_peer = server.dispatch_tool("frontend", "read_peer_artifact", {
        "peer_agent_id": "../outside",
        "file_path": "openapi.yaml",
    })
    assert bad_peer["ok"] is False
    store.close()


def test_router_causal_parent_event_id_cancel_and_sync_required_merge(tmp_path: Path, monkeypatch) -> None:
    _init_git_repo(tmp_path)
    monkeypatch.setenv("ORCH_COORDINATION_DB", str(tmp_path / "coordination.db"))
    config = OrchConfig(
        deployment=DeploymentConfig(db_path=".orch/state.db", mcp_port=0),
        providers={"openrouter": ProviderConfig(auth="api_key", models={"fast": "fast-m", "balanced": "bal-m"})},
        routing_policy=RoutingPolicy(
            triage_router=RoleTarget(provider="openrouter", tier="fast"),
            roles={
                "architect_and_backend": RoleTarget(provider="openrouter", tier="balanced"),
                "qa_and_tests": RoleTarget(provider="openrouter", tier="fast"),
            },
        ),
    )
    engine = OrchestratorEngine(tmp_path, config)

    class Driver:
        async def execute(self, *, agent_id, provider, model, **_):
            if agent_id == "planner":
                payload = json.dumps({
                    "agents": ["backend", "qa"],
                    "tasks": {"backend": "add endpoint", "qa": "add tests"},
                    "acceptance": ["endpoint returns 200"],
                })
                return DriverResult(agent_id, provider, "api_key", model, model, payload, cost_usd=0.002)
            out = "APPROVED" if agent_id == "qa" else "implemented"
            return DriverResult(agent_id, provider, "api_key", model, model, out, cost_usd=0.01)

    class Manager:
        integration_branch = "main"

        async def provision_slot(self, *, agent_id, **_):
            return SimpleNamespace(branch=f"ai/{agent_id}", path=tmp_path)

        async def commit_agent_changes(self, **_):
            return "1 file changed"

        async def run_quality_checks(self, _branch):
            return True, "ok"

        async def get_branch_diff(self, _branch):
            return "+ok"

        async def merge_branch(self, branch):
            return True, f"Merged {branch} into main"

    engine.driver = Driver()
    engine.wt_manager = Manager()

    try:
        failures = asyncio.run(engine.dispatch_prompt("build endpoint"))
        assert failures == []
        history = list(reversed(engine.store.query_history(limit=10)))
        assert [r["agent_id"] for r in history] == ["planner", "backend", "qa"]
        assert history[0]["parent_event_id"] is None
        assert history[1]["parent_event_id"] == history[0]["event_id"]
        assert history[2]["parent_event_id"] == history[1]["event_id"]

        ok, msg = asyncio.run(engine.merge_agent_branch("backend"))
        assert ok is True and "Merged ai/backend" in msg
        assert engine.agents["backend"].status == "MERGED"
        events = engine.store.get_delta_events(0)
        sync_events = [e for e in events if e["event_type"] == "sync_required"]
        assert len(sync_events) == 1
        assert sync_events[0]["payload"]["merged_branch"] == "ai/backend"
        assert "qa" in sync_events[0]["payload"]["affected_agents"]

        # Test cancelling an in-flight turn releases the lease and marks CANCELLED
        started = asyncio.Event()

        class SlowDriver:
            async def execute(self, **_):
                started.set()
                await asyncio.sleep(30)
                return DriverResult("qa", "openrouter", "api_key", "fast-m", "fast-m", "done")

        engine.driver = SlowDriver()

        async def run_and_cancel():
            task = asyncio.create_task(engine.run_agent_turn(engine.agents["qa"], repo_map="", objective="slow"))
            await started.wait()
            assert engine.cancel_agent("qa") is True
            return await task

        cancel_result = asyncio.run(run_and_cancel())
        assert cancel_result and "cancelled" in cancel_result.lower()
        assert engine.agents["qa"].status == "CANCELLED"
        assert "qa" not in engine._active_agents
    finally:
        engine.stop_services()


def test_orch_tui_status_bar_history_filter_and_cancel(tmp_path: Path, monkeypatch) -> None:
    textual = pytest.importorskip("textual")
    assert textual is not None
    from textual.widgets import Input, RichLog, Static

    from orch.tui import OrchTUI

    _init_git_repo(tmp_path)
    monkeypatch.setenv("ORCH_COORDINATION_DB", str(tmp_path / "coordination.db"))
    config = OrchConfig(
        deployment=DeploymentConfig(db_path=".orch/state.db", mcp_port=0),
        providers={"openrouter": ProviderConfig(auth="api_key", models={"balanced": "bal-m"})},
        routing_policy=RoutingPolicy(
            max_cost_usd=1.25,
            roles={"architect_and_backend": RoleTarget(provider="openrouter", tier="balanced")},
        ),
    )
    engine = OrchestratorEngine(tmp_path, config)
    engine.planner_cost_usd = 0.005
    engine.agents["backend"].cost_usd = 0.12
    engine.store.record_history(
        HistoryRecord(
            session_id=engine.session_id, task_id="T-1", agent_id="backend", role="architect_and_backend",
            provider="openrouter", auth_mode="api_key", requested_model="bal-m", routed_model="bal-m",
            action_type="code_execution", summary="tui history entry", files_touched=["app.py"],
            cost_usd=0.12, status="completed",
        )
    )

    async def exercise_tui() -> tuple[str, str]:
        app = OrchTUI(engine=engine)
        async with app.run_test() as pilot:
            await pilot.pause()
            status_text = str(app.query_one("#session-status", Static).render())

            cmd_input = app.query_one("#command-input", Input)
            cmd_input.value = "/history agent=backend file=app.py"
            await cmd_input.action_submit()
            await pilot.pause()

            hist_log = app.query_one("#history-log", RichLog)
            hist_text = "\n".join(line.text for line in hist_log.lines)

            cmd_input.value = "/cancel backend"
            await cmd_input.action_submit()
            await pilot.pause()
            return status_text, hist_text

    status_text, hist_text = asyncio.run(exercise_tui())
    assert "$0.1250" in status_text
    assert "$1.2500 cap" in status_text
    assert "tui history entry" in hist_text
