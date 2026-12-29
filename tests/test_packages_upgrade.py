from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from orch import __version__, cli
from orch.api_workspace import AgentWorkspace
from orch.config import DeploymentConfig, OrchConfig, ProviderConfig, RoleTarget, RoutingPolicy
from orch.drivers import DriverResult, HybridAgentDriver
from orch.jwt_auth import resolve_jwks_url, verify_jwks_jwt
from orch.planner import parse_plan_response
from orch.pricing import ProviderCircuitBreaker, estimate_cost_usd
from orch.router import OrchestratorEngine, _extract_first_json_object, _sanitize_dag_dependencies
from orch.storage import BlackboardStore
from orch.web_api import ControlPlaneWebServer


def _init_git_repo(repo: Path) -> None:
    subprocess.run(["git", "init", "-q", "-b", "main", str(repo)], check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    (repo / ".gitignore").write_text(".orch/\n", encoding="utf-8")
    (repo / "README.md").write_text("hello\n", encoding="utf-8")
    subprocess.run(["git", "add", ".gitignore", "README.md"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial"], cwd=repo, check=True)


def test_anthropic_cache_creation_tokens_cost_accounting() -> None:
    base = estimate_cost_usd("claude-sonnet-4-6", 1_000_000, 0, 0)
    with_cache_write = estimate_cost_usd(
        "claude-sonnet-4-6", 0, 0, 0, cache_creation_tokens=1_000_000
    )
    assert base == pytest.approx(3.0)
    assert with_cache_write == pytest.approx(3.75)


def test_api_workspace_exposes_blackboard_and_peer_artifact_tools(tmp_path: Path) -> None:
    store = BlackboardStore(tmp_path / ".orch" / "state.db")
    wt_be = tmp_path / ".orch" / "worktrees" / "backend"
    wt_fe = tmp_path / ".orch" / "worktrees" / "frontend"
    wt_be.mkdir(parents=True)
    wt_fe.mkdir(parents=True)
    (wt_be / "schema.json").write_text('{"key": "sk-ant-abcdefghijklmnopqrstuvwxyz123456"}\n', encoding="utf-8")
    (wt_be / ".env").write_text("SECRET=1\n", encoding="utf-8")

    be_ws = AgentWorkspace(wt_be, "backend", store)
    fe_ws = AgentWorkspace(wt_fe, "frontend", store)

    pub = be_ws.invoke("publish_contract", {"contract_key": "orders.v1", "summary": "POST /orders", "schema": "{}"})
    assert pub["ok"] is True

    deltas = fe_ws.invoke("get_delta_events", {"last_seen_id": 0})
    assert deltas["ok"] is True
    assert any(ev["contract_key"] == "orders.v1" for ev in deltas["events"])

    peer = fe_ws.invoke("read_peer_artifact", {"peer_agent_id": "backend", "file_path": "schema.json"})
    assert peer["ok"] is True
    assert "[REDACTED:ANTHROPIC_KEY]" in peer["content"]
    assert "sk-ant-" not in peer["content"]

    blocked = fe_ws.invoke("read_peer_artifact", {"peer_agent_id": "backend", "file_path": ".env"})
    assert blocked["ok"] is False

    spec_names = {spec["name"] for spec in HybridAgentDriver._workspace_tool_specs()}
    assert {"publish_contract", "get_delta_events", "read_peer_artifact"} <= spec_names
    store.close()


def test_cli_version_flag(monkeypatch, capsys) -> None:
    monkeypatch.setattr(sys, "argv", ["orch", "--version"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_router_auto_prewarm_and_streaming_callback(tmp_path: Path, monkeypatch) -> None:
    _init_git_repo(tmp_path)
    monkeypatch.setenv("ORCH_COORDINATION_DB", str(tmp_path / "coordination.db"))
    streamed: list[tuple[str, str]] = []
    config = OrchConfig(
        deployment=DeploymentConfig(db_path=".orch/state.db", mcp_port=0, prewarm_worktrees=True),
        providers={"openrouter": ProviderConfig(auth="api_key", models={"balanced": "bal-m"})},
        routing_policy=RoutingPolicy(
            planner=False,
            roles={"architect_and_backend": RoleTarget(provider="openrouter", tier="balanced")},
        ),
    )
    engine = OrchestratorEngine(tmp_path, config, on_stream=lambda aid, line: streamed.append((aid, line)))
    prewarm_called: list[list[str]] = []

    class StreamDriver:
        async def execute(self, *, agent_id, provider, model, on_stream=None, **_):
            if on_stream is not None:
                on_stream("working with key sk-ant-abcdefghijklmnopqrstuvwxyz123456")
            return DriverResult(agent_id, provider, "api_key", model, model, "done")

    class PrewarmManager:
        async def prewarm_pool(self, agent_ids, **_):
            prewarm_called.append(list(agent_ids))
            return []

        async def provision_slot(self, *, agent_id, **_):
            return SimpleNamespace(branch=f"ai/{agent_id}", path=tmp_path)

        async def commit_agent_changes(self, **_):
            return "1 file changed"

        async def run_quality_checks(self, _branch):
            return True, "ok"

        async def get_branch_diff(self, _branch):
            return "+ok"

    engine.driver = StreamDriver()
    engine.wt_manager = PrewarmManager()
    try:
        assert asyncio.run(engine.dispatch_prompt("stream task")) == []
        assert prewarm_called == [["backend"]]
        assert len(streamed) == 1
        assert streamed[0][0] == "backend"
        assert "[REDACTED:ANTHROPIC_KEY]" in streamed[0][1]
        assert "sk-ant-" not in streamed[0][1]
    finally:
        engine.stop_services()


def test_web_api_diff_gate_directive_and_live_sse_push(tmp_path: Path, monkeypatch) -> None:
    _init_git_repo(tmp_path)
    monkeypatch.setenv("ORCH_COORDINATION_DB", str(tmp_path / "coordination.db"))
    config = OrchConfig(
        deployment=DeploymentConfig(db_path=".orch/state.db", mcp_port=0),
        providers={"openrouter": ProviderConfig(auth="api_key", models={"balanced": "bal-m"})},
        routing_policy=RoutingPolicy(
            planner=False,
            roles={"architect_and_backend": RoleTarget(provider="openrouter", tier="balanced")},
        ),
    )
    engine = OrchestratorEngine(tmp_path, config)

    class WebDriver:
        async def execute(self, *, agent_id, provider, model, **_):
            return DriverResult(agent_id, provider, "api_key", model, model, "directive ok")

    class WebManager:
        async def provision_slot(self, *, agent_id, **_):
            return SimpleNamespace(branch=f"ai/{agent_id}", path=tmp_path)

        async def commit_agent_changes(self, **_):
            return "1 file changed"

        async def run_quality_checks(self, _branch):
            return True, "all checks green"

        async def get_branch_diff(self, branch):
            return f"diff --git {branch}\n+token=sk-ant-abcdefghijklmnopqrstuvwxyz123456\n"

    engine.driver = WebDriver()
    engine.wt_manager = WebManager()

    server = ControlPlaneWebServer(engine, host="127.0.0.1", port=0)
    server.start_background()
    try:
        def call(path: str, method: str = "GET", body: dict | None = None):
            headers = {"Authorization": f"Bearer {server.token}"}
            data = None
            if body is not None:
                headers["Content-Type"] = "application/json"
                data = json.dumps(body).encode("utf-8")
            req = urllib.request.Request(f"{server.url}{path}", data=data, method=method, headers=headers)
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))

        status, diff_res = call("/api/agents/backend/diff")
        assert status == 200 and "[REDACTED:ANTHROPIC_KEY]" in diff_res["diff"]
        assert "sk-ant-" not in diff_res["diff"]

        status, gate_res = call("/api/agents/backend/gate", method="POST", body={})
        assert status == 200 and gate_res["ok"] is True

        status, dir_res = call("/api/agents/backend/directive", method="POST", body={"instruction": "polish docs"})
        assert status == 202 and dir_res["ok"] is True

        # Event-driven SSE push wakes immediately when a new event is published
        stream_out: list[str] = []

        def read_one_live():
            req = urllib.request.Request(
                f"{server.url}/api/events/stream?after_id=9999&max_events=1",
                headers={"Authorization": f"Bearer {server.token}"},
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                stream_out.append(resp.read().decode("utf-8"))

        t = threading.Thread(target=read_one_live, daemon=True)
        t.start()
        time.sleep(0.15)
        engine.store._notify({"event_type": "agent_stream", "agent_id": "backend", "payload": {"summary": "live!"}})
        t.join(timeout=4)
        assert stream_out and "event: agent_stream" in stream_out[0] and "live!" in stream_out[0]
    finally:
        server.stop()


def test_schema_migrations_circuit_breaker_jwks_and_workflows(tmp_path: Path, monkeypatch) -> None:
    store = BlackboardStore(tmp_path / "state.db")
    assert store.schema_version() >= 2
    store.close()

    # Circuit breaker opens after threshold transient failures and resets on success
    cb = ProviderCircuitBreaker(threshold=2, cooldown_seconds=30.0)
    assert cb.is_open("openai", now=100.0) == (False, 0.0)
    assert cb.record_failure("openai", now=100.0) is False
    assert cb.record_failure("openai", now=101.0) is True
    assert cb.is_open("openai", now=105.0)[0] is True
    assert cb.is_open("openai", now=140.0)[0] is False
    cb.record_success("openai")
    assert cb.is_open("openai", now=105.0) == (False, 0.0)

    # Driver fast-fails when provider circuit is open
    cfg = OrchConfig(providers={"openrouter": ProviderConfig(auth="api_key", models={"balanced": "m"})})
    driver = HybridAgentDriver(cfg, mcp_server=None)  # type: ignore[arg-type]
    for _ in range(3):
        driver.circuit_breaker.record_failure("openrouter")
    res = asyncio.run(
        driver.execute("backend", "openrouter", "m", "sys", "prompt", tmp_path)
    )
    assert res.success is False and res.rate_limited is True and "circuit breaker" in res.output_text

    # JWKS verification rejects alg=HS256 confusion & insecure non-HTTPS URLs, accepts RS256
    monkeypatch.setenv("ORCH_COORDINATION_JWKS_URL", "http://evil.example/jwks.json")
    with pytest.raises(ValueError, match="https://"):
        resolve_jwks_url()
    monkeypatch.setenv("ORCH_COORDINATION_JWKS_URL", "https://idp.example/.well-known/jwks.json")
    assert resolve_jwks_url() == "https://idp.example/.well-known/jwks.json"

    class FakeJWTModule:
        @staticmethod
        def get_unverified_header(token: str):
            return {"alg": "HS256"} if token.startswith("hs.") else {"alg": "RS256"}

        @staticmethod
        def decode(token: str, key: str, **kwargs):
            assert kwargs["algorithms"] == ["RS256", "ES256", "EdDSA"]
            return {"sub": "oidc-bot", "exp": time.time() + 300}

    fake_client = SimpleNamespace(get_signing_key_from_jwt=lambda _tok: SimpleNamespace(key="pub-key"))
    assert verify_jwks_jwt("hs.a.b", "https://idp.example/jwks.json", jwks_client=fake_client, jwt_module=FakeJWTModule) is None
    ok_claims = verify_jwks_jwt("rs.a.b", "https://idp.example/jwks.json", jwks_client=fake_client, jwt_module=FakeJWTModule)
    assert ok_claims is not None and ok_claims["sub"] == "oidc-bot"

    # Extracted planner module + backward-compatible re-exports in orch.router
    assert _extract_first_json_object('{"a": 1}') == {"a": 1}
    assert _sanitize_dag_dependencies(["a", "b"], {"a": ["b"], "b": ["a"]})["b"] == []
    agents, tasks, criteria, deps, contracts = parse_plan_response(
        json.dumps({
            "agents": ["backend"],
            "tasks": {"backend": "do x"},
            "acceptance": ["passes"],
            "depends_on": {},
            "contracts": [{"key": "k", "summary": "s", "schema": "{}"}],
        }),
        ["backend", "qa"],
        may_select=True,
    )
    assert agents == ["backend"] and tasks == {"backend": "do x"} and len(contracts) == 1

    # Validate CI and Release GitHub workflows parse cleanly
    repo_root = Path(__file__).resolve().parent.parent
    ci_yaml = yaml.safe_load((repo_root / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    rel_yaml = yaml.safe_load((repo_root / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8"))
    assert "concurrency" in ci_yaml
    assert "docker-publish" in rel_yaml["jobs"]
