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
    (repo / ".gitignore").write_text(".orch/\n", encoding="utf-8")
    (repo / "README.md").write_text("hello\n", encoding="utf-8")
    subprocess.run(["git", "add", ".gitignore", "README.md"], cwd=repo, check=True)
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


def test_mcp_stdio_transport_and_worktree_lifecycle(tmp_path: Path) -> None:
    import io

    from orch.worktree_manager import WorktreeManager

    _init_git_repo(tmp_path)
    store = BlackboardStore(tmp_path / ".orch" / "state.db")
    server = SharedMCPServer(store, tmp_path, transport="stdio")
    assert server.url == "stdio://orch-mcp"
    # start_background() must be a no-op in stdio mode
    server.start_background()
    assert server._server is None

    requests = "\n".join([
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}),
        json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}),
        json.dumps({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "publish_contract", "arguments": {"summary": "stdio ok"}},
        }),
        "{bad json",
    ]) + "\n"
    out_buf = io.StringIO()
    server.serve_stdio("backend", input_stream=io.StringIO(requests), output_stream=out_buf)
    lines = [json.loads(line) for line in out_buf.getvalue().splitlines() if line.strip()]
    assert len(lines) == 5  # notification emits no response
    assert lines[0]["result"]["serverInfo"]["name"] == "orch-mcp"
    assert lines[1]["result"] == {}
    assert len(lines[2]["result"]["tools"]) == 7
    assert lines[3]["result"]["ok"] is True
    assert lines[4]["error"]["code"] == -32700
    store.close()

    # WorktreeManager injects stdio MCP configs and cleans them safely after merge
    mgr = WorktreeManager(tmp_path, require_merge_gate=False)
    slot = asyncio.run(
        mgr.provision_slot(
            agent_id="backend",
            provider="claude",
            requested_model="claude-sonnet-4-6",
            routed_model="claude-sonnet-4-6",
            task_id="T-stdio",
            mcp_url="stdio://orch-mcp",
            mcp_transport="stdio",
        )
    )
    claude_cfg = json.loads((slot.path / ".mcp.json").read_text(encoding="utf-8"))
    assert claude_cfg["mcpServers"]["blackboard"]["type"] == "stdio"
    assert "stdio" in claude_cfg["mcpServers"]["blackboard"]["args"]
    codex_cfg = (slot.path / ".codex" / "config.toml").read_text(encoding="utf-8")
    assert "command = " in codex_cfg and '"stdio"' in codex_cfg

    cleaned = asyncio.run(mgr.cleanup_worktrees(apply=True))
    assert any("REMOVED backend" in line for line in cleaned)
    assert not (tmp_path / ".orch" / "worktree-hooks" / "backend").exists()


def test_worktree_trailer_hook_and_selective_sync(tmp_path: Path) -> None:
    from orch.worktree_manager import WorktreeManager

    _init_git_repo(tmp_path)
    mgr = WorktreeManager(tmp_path, require_merge_gate=False)
    backend = asyncio.run(
        mgr.provision_slot(
            agent_id="backend",
            provider="claude",
            requested_model="claude-sonnet-4-6",
            routed_model="claude-sonnet-4-6",
            task_id="T-hook",
            mcp_url="http://127.0.0.1:8765/mcp",
        )
    )
    frontend = asyncio.run(
        mgr.provision_slot(
            agent_id="frontend",
            provider="gemini",
            requested_model="gemini-3.5-flash",
            routed_model="gemini-3.5-flash",
            task_id="T-fe",
            mcp_url="http://127.0.0.1:8765/mcp",
        )
    )
    qa = asyncio.run(
        mgr.provision_slot(
            agent_id="qa",
            provider="codex",
            requested_model="gpt-5.2-codex",
            routed_model="gpt-5.2-codex",
            task_id="T-qa",
            mcp_url="http://127.0.0.1:8765/mcp",
        )
    )

    # Manual commit inside worktree automatically gets trailers via per-worktree prepare-commit-msg hook
    (backend.path / "api.py").write_text("API = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "api.py"], cwd=backend.path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "manual agent commit"], cwd=backend.path, check=True)
    commit_msg = subprocess.run(
        ["git", "log", "-1", "--format=%B"], cwd=backend.path, capture_output=True, text=True, check=True
    ).stdout
    assert "Agent-ID: backend" in commit_msg
    assert "Task-ID: T-hook" in commit_msg
    assert commit_msg.count("Agent-ID:") == 1
    assert not (tmp_path / ".git" / "hooks" / "prepare-commit-msg").exists()

    # Merge backend into main; frontend has a non-conflicting change, qa has a conflicting change
    merged, _ = asyncio.run(mgr.merge_branch(backend.branch))
    assert merged is True

    (frontend.path / "ui.ts").write_text("export const UI = 1;\n", encoding="utf-8")
    asyncio.run(mgr.commit_agent_changes(frontend, "feat(frontend): ui", "gemini", "g", "g", "T-fe"))
    fe_msg = subprocess.run(
        ["git", "log", "-1", "--format=%B"], cwd=frontend.path, capture_output=True, text=True, check=True
    ).stdout
    assert fe_msg.count("Agent-ID:") == 1  # idempotent hook: no duplicated trailers

    (qa.path / "api.py").write_text("API = 999\n", encoding="utf-8")
    asyncio.run(mgr.commit_agent_changes(qa, "feat(qa): conflicting api", "codex", "c", "c", "T-qa"))

    ok_fe, msg_fe = asyncio.run(mgr.sync_branch_with_base(frontend.branch))
    assert ok_fe is True and "Rebased ai/frontend" in msg_fe
    assert (frontend.path / "api.py").is_file()

    ok_qa, msg_qa = asyncio.run(mgr.sync_branch_with_base(qa.branch))
    assert ok_qa is False and "conflict" in msg_qa.lower()
    # Rebase must have been cleanly aborted leaving no merge/rebase debris
    qa_status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=qa.path, capture_output=True, text=True, check=True
    ).stdout
    assert "UU" not in qa_status


def test_api_driver_continue_session_carries_redacted_turn_context(tmp_path: Path) -> None:
    from orch.drivers import HybridAgentDriver

    config = OrchConfig(
        providers={"openrouter": ProviderConfig(auth="api_key", models={"balanced": "bal-m"})},
    )
    driver = HybridAgentDriver(config=config, mcp_server=None)  # type: ignore[arg-type]
    seen_prompts: list[str] = []

    async def fake_run_api(*, dynamic_prompt: str, **_):
        seen_prompts.append(dynamic_prompt)
        return DriverResult(
            agent_id="backend",
            provider="openrouter",
            auth_mode="api_key",
            requested_model="bal-m",
            routed_model="bal-m",
            output_text="Edited auth.py with key sk-ant-abcdefghijklmnopqrstuvwxyz123456",
            files_modified=["auth.py"],
            success=True,
        )

    driver._run_api = fake_run_api  # type: ignore[method-assign]

    asyncio.run(
        driver.execute(
            agent_id="backend",
            provider="openrouter",
            model="bal-m",
            system_prefix="sys",
            dynamic_prompt="first turn",
            worktree_path=tmp_path,
            continue_session=False,
        )
    )
    asyncio.run(
        driver.execute(
            agent_id="backend",
            provider="openrouter",
            model="bal-m",
            system_prefix="sys",
            dynamic_prompt="second turn",
            worktree_path=tmp_path,
            continue_session=True,
        )
    )

    assert "PREVIOUS SESSION TURNS" not in seen_prompts[0]
    assert "PREVIOUS SESSION TURNS" in seen_prompts[1]
    assert "auth.py" in seen_prompts[1]
    assert "[REDACTED:ANTHROPIC_KEY]" in seen_prompts[1]
    assert "sk-ant-" not in seen_prompts[1]

