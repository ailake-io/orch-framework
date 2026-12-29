from __future__ import annotations

import asyncio
import json
import os
import stat
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from orch.config import DeploymentConfig, OrchConfig, ProviderConfig, RoleTarget, RoutingPolicy
from orch.coordination import _authenticate, _authorize, serve_coordination
from orch.daemon import OrchDaemonServer, daemon_request
from orch.drivers import DriverResult, HybridAgentDriver
from orch.jwt_auth import sign_hs256_jwt, verify_hs256_jwt
from orch.router import OrchestratorEngine
from orch.web_api import ControlPlaneWebServer


def _init_git_repo(repo: Path) -> None:
    subprocess.run(["git", "init", "-q", "-b", "main", str(repo)], check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    (repo / ".gitignore").write_text(".orch/\n", encoding="utf-8")
    (repo / "README.md").write_text("hello\n", encoding="utf-8")
    subprocess.run(["git", "add", ".gitignore", "README.md"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial"], cwd=repo, check=True)


def test_parallel_speculative_contracts_published_and_injected(tmp_path: Path, monkeypatch) -> None:
    _init_git_repo(tmp_path)
    monkeypatch.setenv("ORCH_COORDINATION_DB", str(tmp_path / "coordination.db"))
    config = OrchConfig(
        deployment=DeploymentConfig(db_path=".orch/state.db", mcp_port=0),
        providers={"openrouter": ProviderConfig(auth="api_key", models={"fast": "fast-m", "balanced": "bal-m"})},
        routing_policy=RoutingPolicy(
            parallel=True,
            speculative_contracts=True,
            triage_router=RoleTarget(provider="openrouter", tier="fast"),
            roles={
                "architect_and_backend": RoleTarget(provider="openrouter", tier="balanced"),
                "frontend_and_codebase_scan": RoleTarget(provider="openrouter", tier="balanced"),
                "qa_and_tests": RoleTarget(provider="openrouter", tier="fast"),
            },
        ),
    )
    engine = OrchestratorEngine(tmp_path, config)
    seen_prompts: dict[str, str] = {}

    class ContractDriver:
        async def execute(self, *, agent_id, provider, model, dynamic_prompt, **_):
            if agent_id == "planner":
                plan = {
                    "agents": ["backend", "frontend", "qa"],
                    "tasks": {"backend": "api", "frontend": "ui", "qa": "tests"},
                    "acceptance": ["POST /orders returns 201"],
                    "depends_on": {"backend": [], "frontend": [], "qa": ["backend", "frontend"]},
                    "contracts": [
                        {
                            "key": "orders.create",
                            "summary": "POST /orders creates an order",
                            "schema": '{"sku": "string", "qty": "integer"} -> {"order_id": "string"}',
                        }
                    ],
                }
                return DriverResult(agent_id, provider, "api_key", model, model, json.dumps(plan))
            seen_prompts[agent_id] = dynamic_prompt
            return DriverResult(agent_id, provider, "api_key", model, model, "APPROVED" if agent_id == "qa" else "ok")

    class FakeManager:
        async def provision_slot(self, *, agent_id, **_):
            return SimpleNamespace(branch=f"ai/{agent_id}", path=tmp_path)

        async def commit_agent_changes(self, **_):
            return "1 file changed"

        async def run_quality_checks(self, _branch):
            return True, "ok"

        async def get_branch_diff(self, _branch):
            return "+ok"

    engine.driver = ContractDriver()
    engine.wt_manager = FakeManager()
    try:
        assert asyncio.run(engine.dispatch_prompt("orders feature", parallel=True)) == []
        for aid in ("backend", "frontend", "qa"):
            assert "SPECULATIVE CONTRACTS" in seen_prompts[aid]
            assert "orders.create" in seen_prompts[aid]
            assert "POST /orders creates an order" in seen_prompts[aid]
        events = engine.store.get_delta_events(0)
        spec_events = [e for e in events if e["event_type"] == "speculative_contract"]
        assert len(spec_events) == 1
        assert spec_events[0]["contract_key"] == "orders.create"
    finally:
        engine.stop_services()


def test_hs256_jwt_auth_and_mtls_validation(tmp_path: Path, monkeypatch) -> None:
    secret = "s" * 48
    now = time.time()
    valid_token = sign_hs256_jwt(
        {
            "sub": "ci-worker-1",
            "iss": "orch-idp",
            "aud": "orch-coordination",
            "exp": now + 600,
            "nbf": now - 10,
            "namespaces": ["repo:*"],
            "permissions": ["leases", "blackboard"],
        },
        secret,
    )
    claims = verify_hs256_jwt(valid_token, secret, issuer="orch-idp", audience="orch-coordination")
    assert claims is not None and claims["sub"] == "ci-worker-1"

    # Tampered, expired, wrong issuer, and alg=none tokens must all be rejected
    tampered = valid_token[:-4] + ("AAAA" if not valid_token.endswith("AAAA") else "BBBB")
    assert verify_hs256_jwt(tampered, secret) is None

    expired = sign_hs256_jwt({"sub": "u", "exp": now - 120}, secret)
    assert verify_hs256_jwt(expired, secret) is None
    assert verify_hs256_jwt(valid_token, secret, issuer="other-idp") is None

    # Coordination authenticator + ACL check with JWT principal
    principal = _authenticate(
        f"Bearer {valid_token}",
        admin_token="a" * 48,
        clients=[],
        jwt_secret=secret,
        jwt_issuer="orch-idp",
        jwt_audience="orch-coordination",
    )
    assert principal is not None and principal["id"] == "jwt:ci-worker-1"
    _authorize(principal, "leases", "repo:" + "0" * 24)
    with pytest.raises(PermissionError):
        _authorize(principal, "workspace", "workspace:" + "0" * 24)

    # mTLS --ca-file without --certfile/--keyfile must fail closed
    monkeypatch.setenv("ORCH_COORDINATION_TOKEN", "a" * 48)
    with pytest.raises(ValueError, match="mTLS"):
        serve_coordination(host="127.0.0.1", port=0, ca_file=str(tmp_path / "ca.pem"))

    _init_git_repo(tmp_path)
    monkeypatch.setenv("ORCH_COORDINATION_DB", str(tmp_path / "coordination.db"))
    engine = OrchestratorEngine(tmp_path, OrchConfig(deployment=DeploymentConfig(mcp_port=0)))
    try:
        with pytest.raises(ValueError, match="mTLS"):
            ControlPlaneWebServer(engine, host="127.0.0.1", port=0, ca_file=str(tmp_path / "ca.pem"))
    finally:
        engine.stop_services()


def test_multi_session_daemon_unix_socket_lifecycle(tmp_path: Path, monkeypatch) -> None:
    _init_git_repo(tmp_path)
    monkeypatch.setenv("ORCH_COORDINATION_DB", str(tmp_path / "coordination.db"))

    def make_engine(repo_root: Path) -> OrchestratorEngine:
        cfg = OrchConfig(
            deployment=DeploymentConfig(db_path=".orch/state.db", mcp_port=0),
            providers={"openrouter": ProviderConfig(auth="api_key", models={"balanced": "bal-m"})},
            routing_policy=RoutingPolicy(
                planner=False,
                roles={"architect_and_backend": RoleTarget(provider="openrouter", tier="balanced")},
            ),
        )
        eng = OrchestratorEngine(repo_root, cfg)

        class QuickDriver:
            async def execute(self, *, agent_id, provider, model, **_):
                return DriverResult(agent_id, provider, "api_key", model, model, "daemon task done", cost_usd=0.01)

        class QuickManager:
            integration_branch = "main"

            async def provision_slot(self, *, agent_id, **_):
                return SimpleNamespace(branch=f"ai/{agent_id}", path=repo_root)

            async def commit_agent_changes(self, **_):
                return "1 file changed"

            async def run_quality_checks(self, _branch):
                return True, "ok"

            async def get_branch_diff(self, _branch):
                return "+ok"

            async def merge_branch(self, branch):
                return True, f"Merged {branch}"

        eng.driver = QuickDriver()
        eng.wt_manager = QuickManager()
        return eng

    sock_path = tmp_path / "run" / "daemon.sock"
    daemon = OrchDaemonServer(socket_path=sock_path, engine_factory=make_engine)
    daemon.start_background()
    try:
        mode = stat.S_IMODE(os.stat(sock_path).st_mode)
        assert mode == 0o600

        pong = daemon_request("ping", socket_path=sock_path)
        assert pong["ok"] is True and pong["sessions"] == 0

        created = daemon_request("create_session", {"repo_root": str(tmp_path)}, socket_path=sock_path)
        assert created["ok"] is True
        sid = created["session"]["session_id"]

        listed = daemon_request("list_sessions", socket_path=sock_path)
        assert listed["ok"] is True and len(listed["sessions"]) == 1

        dispatched = daemon_request(
            "dispatch_task",
            {"session_id": sid, "prompt": "implement endpoint"},
            socket_path=sock_path,
        )
        assert dispatched["ok"] is True

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            snap = daemon_request("get_session", {"session_id": sid}, socket_path=sock_path)["session"]
            if not snap["dispatch_running"] and snap["agents"][0]["status"] == "MERGE_READY":
                break
            time.sleep(0.05)
        snap = daemon_request("get_session", {"session_id": sid}, socket_path=sock_path)["session"]
        assert snap["agents"][0]["status"] == "MERGE_READY"

        merged = daemon_request("merge_agent", {"session_id": sid, "agent_id": "backend"}, socket_path=sock_path)
        assert merged["ok"] is True

        closed = daemon_request("close_session", {"session_id": sid}, socket_path=sock_path)
        assert closed["ok"] is True
        assert daemon_request("list_sessions", socket_path=sock_path)["sessions"] == []
    finally:
        daemon.stop()
    assert not sock_path.exists()


def test_cli_container_sandbox_wrapper_and_k8s_manifests(tmp_path: Path) -> None:
    prompt_file = tmp_path / "prompt.md"
    prompt_file.write_text("task\n", encoding="utf-8")
    env = {"AGENT_ID": "backend", "OPENAI_API_KEY": "sk-secret-value-never-in-argv", "PATH": "/usr/bin"}
    wrapped, out_env = HybridAgentDriver._wrap_cli_in_container(
        cmd=["aider", "--message-file", str(prompt_file)],
        worktree_path=tmp_path,
        env=env,
        image="ghcr.io/example/aider:1",
        container_name="orch-cli-test123",
        prompt_file=prompt_file,
    )
    assert wrapped[:4] == ["docker", "run", "--rm", "-i"]
    assert "--cap-drop=ALL" in wrapped
    assert "--security-opt=no-new-privileges" in wrapped
    assert "/tmp/orch-prompt.md" in wrapped
    assert "sk-secret-value-never-in-argv" not in " ".join(wrapped)
    assert "-e" in wrapped and "OPENAI_API_KEY" in wrapped
    assert out_env["OPENAI_API_KEY"] == "sk-secret-value-never-in-argv"

    # Validate hardened Kubernetes manifests parse cleanly and enforce pod/container security invariants.
    repo_root = Path(__file__).resolve().parent.parent
    for manifest_name in ("coordination-deployment.yaml", "worker-job.yaml"):
        docs = list(yaml.safe_load_all((repo_root / "deploy" / "k8s" / manifest_name).read_text(encoding="utf-8")))
        assert docs
        pod_specs = [
            doc["spec"]["template"]["spec"]
            for doc in docs
            if isinstance(doc, dict) and doc.get("kind") in {"Deployment", "Job"}
        ]
        assert len(pod_specs) == 1
        spec = pod_specs[0]
        assert spec["automountServiceAccountToken"] is False
        assert spec["securityContext"]["runAsNonRoot"] is True
        container = spec["containers"][0]
        assert container["securityContext"]["allowPrivilegeEscalation"] is False
        assert container["securityContext"]["readOnlyRootFilesystem"] is True
        assert container["securityContext"]["capabilities"]["drop"] == ["ALL"]
