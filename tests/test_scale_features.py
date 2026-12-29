from __future__ import annotations

import asyncio
import json
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from orch.ast_compressor import RepoMapExtractor
from orch.config import DeploymentConfig, OrchConfig, ProviderConfig, RoleTarget, RoutingPolicy
from orch.drivers import DriverResult
from orch.router import OrchestratorEngine, _sanitize_dag_dependencies
from orch.storage import HistoryRecord
from orch.web_api import ControlPlaneWebServer, build_webhook_signature, dispatch_webhook_event


def _init_git_repo(repo: Path) -> None:
    subprocess.run(["git", "init", "-q", "-b", "main", str(repo)], check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    (repo / ".gitignore").write_text(".orch/\n", encoding="utf-8")
    (repo / "README.md").write_text("hello\n", encoding="utf-8")
    subprocess.run(["git", "add", ".gitignore", "README.md"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial"], cwd=repo, check=True)


@dataclass
class _FakeNode:
    type: str
    start_byte: int
    end_byte: int
    children: tuple[_FakeNode, ...] = ()


def test_tree_sitter_ast_extractor_and_regex_fallback(tmp_path: Path) -> None:
    ts_source = (
        "export class OrderService {\n"
        "  async createOrder(id: string): Promise<void> {\n"
        "    return;\n"
        "  }\n"
        "}\n"
        "export function formatTotal(v: number): string { return String(v); }\n"
    )
    raw = ts_source.encode("utf-8")

    class FakeParser:
        def parse(self, data: bytes):
            assert data == raw
            method_body_start = data.index(b"{\n    return")
            method_node = _FakeNode(
                type="method_definition",
                start_byte=data.index(b"async createOrder"),
                end_byte=data.index(b"  }\n") + 3,
                children=(_FakeNode("statement_block", method_body_start, data.index(b"  }\n") + 3),),
            )
            class_body_start = data.index(b"{\n  async")
            class_end = data.index(b"}\nexport function") + 1
            class_node = _FakeNode(
                type="class_declaration",
                start_byte=data.index(b"class OrderService"),
                end_byte=class_end,
                children=(_FakeNode("class_body", class_body_start, class_end, (method_node,)),),
            )
            fn_start = data.index(b"function formatTotal")
            fn_body_start = data.index(b"{ return")
            fn_node = _FakeNode(
                type="function_declaration",
                start_byte=fn_start,
                end_byte=len(data),
                children=(_FakeNode("statement_block", fn_body_start, len(data)),),
            )
            root = _FakeNode(
                type="program",
                start_byte=0,
                end_byte=len(data),
                children=(
                    _FakeNode("export_statement", 0, class_end, (class_node,)),
                    _FakeNode("export_statement", data.index(b"export function"), len(data), (fn_node,)),
                ),
            )
            return SimpleNamespace(root_node=root)

    seen_langs: list[str] = []

    def factory(lang: str):
        seen_langs.append(lang)
        return FakeParser() if lang == "typescript" else None

    (tmp_path / "orders.ts").write_text(ts_source, encoding="utf-8")
    (tmp_path / "utils.go").write_text("func Sum(a int, b int) int { return a + b }\n", encoding="utf-8")

    extractor = RepoMapExtractor(parser_factory=factory)
    repo_map = extractor.build_repo_map(tmp_path)
    assert "typescript" in seen_langs and "go" in seen_langs
    assert "class OrderService:" in repo_map
    assert "    async createOrder(id: string): Promise<void>" in repo_map
    assert "function formatTotal(v: number): string" in repo_map
    # Go had no tree-sitter parser in factory -> fell back to generic regex cleanly
    assert "func Sum(a int, b int) int" in repo_map


def test_sanitize_dag_dependencies_drops_unknown_self_and_cycles() -> None:
    cleaned = _sanitize_dag_dependencies(
        ["backend", "frontend", "qa"],
        {
            "backend": ["backend", "ghost", "frontend"],
            "frontend": ["backend"],
            "qa": ["backend", "frontend"],
        },
    )
    assert "backend" not in cleaned["backend"]
    assert "ghost" not in cleaned["backend"]
    # Cycle backend <-> frontend must be broken
    assert not ("frontend" in cleaned["backend"] and "backend" in cleaned["frontend"])
    assert cleaned["qa"] == ["backend", "frontend"]


def test_parallel_dispatch_runs_developers_concurrently_and_fans_in_to_qa(tmp_path: Path, monkeypatch) -> None:
    _init_git_repo(tmp_path)
    monkeypatch.setenv("ORCH_COORDINATION_DB", str(tmp_path / "coordination.db"))
    config = OrchConfig(
        deployment=DeploymentConfig(db_path=".orch/state.db", mcp_port=0, worktree_pool_size=4),
        providers={"openrouter": ProviderConfig(auth="api_key", models={"fast": "fast-m", "balanced": "bal-m"})},
        routing_policy=RoutingPolicy(
            parallel=True,
            triage_router=RoleTarget(provider="openrouter", tier="fast"),
            roles={
                "architect_and_backend": RoleTarget(provider="openrouter", tier="balanced"),
                "frontend_and_codebase_scan": RoleTarget(provider="openrouter", tier="balanced"),
                "qa_and_tests": RoleTarget(provider="openrouter", tier="fast"),
            },
        ),
    )
    engine = OrchestratorEngine(tmp_path, config)
    both_running = asyncio.Event()
    started_devs: set[str] = set()
    qa_slot_args: dict[str, object] = {}

    class ParallelDriver:
        async def execute(self, *, agent_id, provider, model, **_):
            if agent_id == "planner":
                plan = {
                    "agents": ["backend", "frontend", "qa"],
                    "tasks": {
                        "backend": "add backend api",
                        "frontend": "add frontend page",
                        "qa": "test integration",
                    },
                    "acceptance": ["api and page work"],
                    "depends_on": {"backend": [], "frontend": [], "qa": ["backend", "frontend"]},
                }
                return DriverResult(agent_id, provider, "api_key", model, model, json.dumps(plan))
            if agent_id in {"backend", "frontend"}:
                started_devs.add(agent_id)
                if len(started_devs) == 2:
                    both_running.set()
                await asyncio.wait_for(both_running.wait(), timeout=3.0)
                return DriverResult(agent_id, provider, "api_key", model, model, f"{agent_id} ok")
            return DriverResult(agent_id, provider, "api_key", model, model, "APPROVED")

    class FakeManager:
        async def provision_slot(self, *, agent_id, base_branch=None, merge_branches=None, **_):
            if agent_id == "qa":
                qa_slot_args["base_branch"] = base_branch
                qa_slot_args["merge_branches"] = list(merge_branches or [])
            return SimpleNamespace(branch=f"ai/{agent_id}", path=tmp_path)

        async def commit_agent_changes(self, **_):
            return "1 file changed"

        async def run_quality_checks(self, _branch):
            return True, "ok"

        async def get_branch_diff(self, branch):
            return f"+change from {branch}"

    engine.driver = ParallelDriver()
    engine.wt_manager = FakeManager()

    try:
        failures = asyncio.run(engine.dispatch_prompt("build full feature", parallel=True))
        assert failures == []
        assert started_devs == {"backend", "frontend"}
        assert qa_slot_args["base_branch"] == "ai/backend"
        assert qa_slot_args["merge_branches"] == ["ai/frontend"]
        assert engine.final_branch == "ai/qa"
    finally:
        engine.stop_services()


def test_web_control_plane_api_security_actions_and_signed_webhook(tmp_path: Path, monkeypatch) -> None:
    _init_git_repo(tmp_path)
    monkeypatch.setenv("ORCH_COORDINATION_DB", str(tmp_path / "coordination.db"))
    config = OrchConfig(
        deployment=DeploymentConfig(db_path=".orch/state.db", mcp_port=0),
        providers={"openrouter": ProviderConfig(auth="api_key", models={"balanced": "bal-m"})},
        routing_policy=RoutingPolicy(
            planner=False,
            max_cost_usd=2.5,
            roles={"architect_and_backend": RoleTarget(provider="openrouter", tier="balanced")},
        ),
    )
    engine = OrchestratorEngine(tmp_path, config)
    engine.store.record_history(
        HistoryRecord(
            session_id=engine.session_id, task_id="T-1", agent_id="backend", role="architect_and_backend",
            provider="openrouter", auth_mode="api_key", requested_model="bal-m", routed_model="bal-m",
            action_type="code_execution", summary="web api history item", files_touched=["app.py"],
            cost_usd=0.05, status="completed",
        )
    )

    with pytest.raises(ValueError, match="32 characters"):
        ControlPlaneWebServer(engine, host="0.0.0.0", port=0, token="short")

    class QuickDriver:
        async def execute(self, *, agent_id, provider, model, **_):
            return DriverResult(agent_id, provider, "api_key", model, model, "web task done", cost_usd=0.02)

    class QuickManager:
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
            return True, f"Merged {branch}"

        async def sync_branch_with_base(self, branch):
            return True, f"Rebased {branch}"

    engine.driver = QuickDriver()
    engine.wt_manager = QuickManager()

    server = ControlPlaneWebServer(engine, host="127.0.0.1", port=0)
    server.start_background()
    try:
        def request(path: str, *, method: str = "GET", body: dict | None = None, auth: bool = True, origin: str | None = None):
            headers: dict[str, str] = {}
            if auth:
                headers["Authorization"] = f"Bearer {server.token}"
            if origin:
                headers["Origin"] = origin
            data = None
            if body is not None:
                headers["Content-Type"] = "application/json"
                data = json.dumps(body).encode("utf-8")
            req = urllib.request.Request(f"{server.url}{path}", data=data, method=method, headers=headers)
            try:
                with urllib.request.urlopen(req) as resp:
                    return resp.status, resp.read().decode("utf-8")
            except urllib.error.HTTPError as err:
                return err.code, err.read().decode("utf-8")

        status, html = request("/", auth=False)
        assert status == 200 and "orch Control Plane" in html

        status, health_raw = request("/api/health", auth=False)
        assert status == 200 and json.loads(health_raw)["status"] == "ok"

        # Unauthorized & cross-origin must be blocked
        assert request("/api/status", auth=False)[0] == 401
        assert request("/api/status", origin="https://evil.example")[0] == 403

        # Filtered history + by_model endpoint
        status, hist_raw = request("/api/history?agent=backend&file=app.py")
        assert status == 200 and len(json.loads(hist_raw)["records"]) == 1
        status, agg_raw = request("/api/history?by_model=1")
        assert status == 200 and len(json.loads(agg_raw)["by_model"]) == 1

        # Dispatch task via REST API and wait for completion
        status, task_raw = request("/api/tasks", method="POST", body={"prompt": "do work", "parallel": False})
        assert status == 202 and json.loads(task_raw)["ok"] is True

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            st = json.loads(request("/api/status")[1])
            if not st["dispatch_running"] and st["agents"][0]["status"] == "MERGE_READY":
                break
            time.sleep(0.05)
        st = json.loads(request("/api/status")[1])
        assert st["agents"][0]["status"] == "MERGE_READY"

        # Merge via REST API
        status, merge_raw = request("/api/agents/backend/merge", method="POST", body={})
        assert status == 200 and json.loads(merge_raw)["ok"] is True

        # Events endpoint shows sync_required
        events = json.loads(request("/api/events?after_id=0")[1])["events"]
        assert any(e["event_type"] == "sync_required" for e in events)
    finally:
        server.stop()

    # Webhook signature, secret redaction, and insecure non-loopback refusal
    monkeypatch.setenv("ORCH_WEBHOOK_SECRET", "top-secret-hmac-key")
    assert asyncio.run(
        dispatch_webhook_event(webhook_url="http://example.com/hook", event={"event_type": "x"})
    ) is False

    received: dict[str, object] = {}
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class HookHandler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            return

        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            received["body"] = raw
            received["sig"] = self.headers.get("X-Orch-Signature")
            received["event"] = self.headers.get("X-Orch-Event")
            self.send_response(200)
            self.end_headers()

    hook_srv = HTTPServer(("127.0.0.1", 0), HookHandler)
    hook_port = hook_srv.server_address[1]
    import threading

    t = threading.Thread(target=hook_srv.handle_request, daemon=True)
    t.start()
    ok = asyncio.run(
        dispatch_webhook_event(
            webhook_url=f"http://127.0.0.1:{hook_port}/webhook",
            event={"event_type": "turn_completed", "secret": "sk-ant-abcdefghijklmnopqrstuvwxyz123456"},
        )
    )
    t.join(timeout=3)
    hook_srv.server_close()

    assert ok is True
    assert received["event"] == "turn_completed"
    body_bytes = received["body"]
    assert isinstance(body_bytes, bytes)
    assert received["sig"] == build_webhook_signature("top-secret-hmac-key", body_bytes)
    assert b"sk-ant-" not in body_bytes and b"[REDACTED:ANTHROPIC_KEY]" in body_bytes


def test_telemetry_tracer_records_jsonl_spans_and_errors(tmp_path: Path) -> None:
    from orch.telemetry import TelemetryTracer

    trace_file = tmp_path / "spans.jsonl"
    tracer = TelemetryTracer("orch-test", jsonl_path=trace_file)

    with tracer.span("orch.agent_turn", {"agent_id": "backend", "tokens": 42}) as sp:
        sp.set_attribute("cost_usd", 0.015)

    with pytest.raises(RuntimeError, match="boom"):
        with tracer.span("orch.merge_gate", {"branch": "ai/backend"}):
            raise RuntimeError("boom")

    records = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(records) == 2
    assert records[0]["name"] == "orch.agent_turn"
    assert records[0]["status"] == "ok"
    assert records[0]["attributes"]["cost_usd"] == 0.015
    assert records[0]["duration_ms"] >= 0
    assert records[1]["name"] == "orch.merge_gate"
    assert records[1]["status"] == "error"
    assert records[1]["error_type"] == "RuntimeError"


def test_web_sse_stream_and_postgres_notify_hook(tmp_path: Path, monkeypatch) -> None:
    from orch.storage import PostgresBlackboardStore

    _init_git_repo(tmp_path)
    monkeypatch.setenv("ORCH_COORDINATION_DB", str(tmp_path / "coordination.db"))
    config = OrchConfig(
        deployment=DeploymentConfig(db_path=".orch/state.db", mcp_port=0),
        providers={"openrouter": ProviderConfig(auth="api_key", models={"balanced": "bal-m"})},
        routing_policy=RoutingPolicy(roles={"architect_and_backend": RoleTarget(provider="openrouter")}),
    )
    engine = OrchestratorEngine(tmp_path, config)
    engine.blackboard.publish_event(
        agent_id="backend",
        provider="openrouter",
        model="bal-m",
        event_type="contract_published",
        payload={"summary": "sse test event"},
    )
    server = ControlPlaneWebServer(engine, host="127.0.0.1", port=0)
    server.start_background()
    try:
        req = urllib.request.Request(
            f"{server.url}/api/events/stream?after_id=0&max_events=1",
            headers={"Authorization": f"Bearer {server.token}"},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.status == 200
            assert "text/event-stream" in resp.headers.get("Content-Type", "")
            stream_body = resp.read().decode("utf-8")
        assert "event: contract_published" in stream_body
        assert "sse test event" in stream_body
    finally:
        server.stop()

    # Verify Postgres LISTEN/NOTIFY emitter sends compact metadata via pg_notify
    calls: list[tuple[str, tuple[object, ...]]] = []

    class FakeConn:
        def execute(self, sql: str, params: tuple[object, ...] = ()):
            calls.append((sql, params))

    pg_store = object.__new__(PostgresBlackboardStore)
    pg_store._emit_distributed_notification(FakeConn(), "blackboard_event", {"id": 7, "event_type": "turn_completed"})
    assert len(calls) == 1
    assert "pg_notify" in calls[0][0]
    assert calls[0][1][0] == "orch_events"
    payload = json.loads(str(calls[0][1][1]))
    assert payload["kind"] == "blackboard_event" and payload["id"] == 7


def test_worktree_prewarm_pool_shared_caches_and_safe_cleanup(tmp_path: Path) -> None:
    from orch.worktree_manager import WorktreeManager

    _init_git_repo(tmp_path)
    (tmp_path / ".gitignore").write_text(".orch/\n.venv/\n", encoding="utf-8")
    subprocess.run(["git", "add", ".gitignore"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "ignore venv"], cwd=tmp_path, check=True)
    cache_dir = tmp_path / ".venv"
    cache_dir.mkdir()
    (cache_dir / "marker.txt").write_text("cached\n", encoding="utf-8")

    for bad in ("../outside", ".git", ".env", ".ssh/keys"):
        with pytest.raises(ValueError, match="Unsafe shared_cache_paths"):
            WorktreeManager(tmp_path, shared_cache_paths=[bad])

    mgr = WorktreeManager(tmp_path, require_merge_gate=False, shared_cache_paths=[".venv"])
    prewarmed = asyncio.run(mgr.prewarm_pool(["backend", "frontend"]))
    assert len(prewarmed) == 2
    assert all(item["status"] == "ready" and item["latency_ms"] >= 0 for item in prewarmed)

    wt_backend = tmp_path / ".orch" / "worktrees" / "backend"
    linked_venv = wt_backend / ".venv"
    assert linked_venv.is_symlink() and linked_venv.resolve() == cache_dir.resolve()

    # Shared cache symlink must NOT make worktree dirty or get committed
    dirty, _ = asyncio.run(mgr._worktree_has_user_changes(wt_backend))
    assert dirty is False
    (wt_backend / "work.py").write_text("X = 1\n", encoding="utf-8")
    slot = SimpleNamespace(slot_id="backend", path=wt_backend, branch="ai/backend", assigned_agent="backend")
    asyncio.run(mgr.commit_agent_changes(slot, "feat: work", "openrouter", "m", "m", "T-1"))
    committed_files = subprocess.run(
        ["git", "show", "--name-only", "--format=", "HEAD"], cwd=wt_backend, capture_output=True, text=True, check=True
    ).stdout
    assert "work.py" in committed_files and ".venv" not in committed_files

    merged, _ = asyncio.run(mgr.merge_branch("ai/backend"))
    assert merged is True
    cleaned = asyncio.run(mgr.cleanup_worktrees(apply=True))
    assert any("REMOVED backend" in line for line in cleaned)
    assert any("REMOVED frontend" in line for line in cleaned)
    # Original shared cache directory in repo root must remain untouched!
    assert (cache_dir / "marker.txt").read_text(encoding="utf-8") == "cached\n"

