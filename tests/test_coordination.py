from __future__ import annotations

import asyncio
import hashlib
import json
import os
import socket
import sys
from pathlib import Path

import httpx
import pytest

from orch.coordination import CoordinatedBlackboard, RemoteLeaseCoordinator, serve_coordination
from orch.storage import BlackboardStore, SharedStateConflict


def test_coordination_service_refuses_public_plain_http(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ORCH_COORDINATION_TOKEN", "test-coordination-secret-token-123456")
    monkeypatch.setenv("ORCH_COORDINATION_DB", str(tmp_path / "server.db"))

    with pytest.raises(ValueError, match="requires TLS certificates or the explicit --trusted-proxy option"):
        serve_coordination(host="0.0.0.0", port=8766)


def test_coordination_service_allows_explicit_trusted_proxy_and_token_file(
    monkeypatch, tmp_path: Path
) -> None:
    token_file = tmp_path / "admin-token.txt"
    token_file.write_text("trusted-proxy-token-secret-1234567890\n", encoding="utf-8")
    monkeypatch.delenv("ORCH_COORDINATION_TOKEN", raising=False)
    monkeypatch.setenv("ORCH_COORDINATION_TOKEN_FILE", str(token_file))
    monkeypatch.delenv("ORCH_COORDINATION_CLIENTS_FILE", raising=False)
    monkeypatch.setenv("ORCH_COORDINATION_DB", str(tmp_path / "server.db"))
    bound_addresses: list[tuple[str, int]] = []

    class FakeServer:
        server_port = 8766

        def __init__(self, address, _handler) -> None:
            bound_addresses.append(address)

        def serve_forever(self) -> None:
            return

        def server_close(self) -> None:
            return

    monkeypatch.setattr("orch.coordination.ThreadingHTTPServer", FakeServer)

    serve_coordination(host="0.0.0.0", port=8766, trusted_proxy=True)

    assert bound_addresses == [("0.0.0.0", 8766)]


def test_remote_coordination_service_authenticates_and_serializes_leases(tmp_path: Path) -> None:
    async def scenario() -> None:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        token = "test-coordination-secret-token-123456"
        scoped_token = "scoped-client-token-for-tests-1234567890"
        allowed_namespace = "repo:" + "a" * 24
        acl_file = tmp_path / "coordination-clients.json"
        acl_file.write_text(
            json.dumps({"clients": [{
                "id": "build-agent",
                "token_sha256": hashlib.sha256(scoped_token.encode()).hexdigest(),
                "namespaces": [allowed_namespace],
                "permissions": ["leases"],
            }]}),
            encoding="utf-8",
        )
        service_env = os.environ.copy()
        service_env["ORCH_COORDINATION_DB"] = str(tmp_path / "server.db")
        service_env["ORCH_COORDINATION_TOKEN"] = token
        service_env["ORCH_COORDINATION_CLIENTS_FILE"] = str(acl_file)
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "orch.cli",
            "coordination",
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            env=service_env,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
        service = RemoteLeaseCoordinator(f"http://127.0.0.1:{port}", token)
        key = "repo:test-namespace:worktree:backend"
        try:
            for attempt in range(40):
                try:
                    acquired, _ = await service.acquire(key, "worker-a", "turn", 120)
                    break
                except httpx.ConnectError:
                    if attempt == 39:
                        pytest.fail("coordination service did not start")
                    await asyncio.sleep(0.05)
            assert acquired
            other_acquired, message = await service.acquire(key, "worker-b", "turn", 120)
            assert not other_acquired
            assert "worker-a" in message
            assert await service.renew(key, "worker-a", 120)

            local_store = BlackboardStore(tmp_path / "client.db")
            shared = CoordinatedBlackboard(local_store, service, "repo:" + "a" * 24)
            shared.publish_event("agent-a", "provider", "model", "contract_published", {"schema": "ok"})
            events = shared.get_delta_events(0)
            assert len(events) == 1
            assert events[0]["agent_id"] == "agent-a"
            assert events[0]["payload"] == {"schema": "ok"}
            isolated = CoordinatedBlackboard(local_store, service, "repo:" + "b" * 24)
            assert isolated.get_delta_events(0) == []
            lock_owner_a = CoordinatedBlackboard(local_store, service, allowed_namespace)
            lock_owner_b = CoordinatedBlackboard(BlackboardStore(tmp_path / "client-two.db"), service, allowed_namespace)
            assert lock_owner_a.acquire_lock("src/shared.py", "agent", "write")[0]
            assert not lock_owner_b.acquire_lock("src/shared.py", "agent", "write")[0]
            lock_owner_a.release_lock("src/shared.py", "agent")
            assert lock_owner_b.acquire_lock("src/shared.py", "agent", "write")[0]
            lock_owner_b.release_lock("src/shared.py", "agent")

            allowed_client = RemoteLeaseCoordinator(f"http://127.0.0.1:{port}", scoped_token)
            allowed, _ = await allowed_client.acquire(f"{allowed_namespace}:file:test", "client-owner", "file_lock", 120)
            assert allowed
            with pytest.raises(httpx.HTTPStatusError) as scope_error:
                await allowed_client.acquire("repo:" + "b" * 24 + ":file:test", "client-owner", "file_lock", 120)
            assert scope_error.value.response.status_code == 403
            with pytest.raises(httpx.HTTPStatusError) as permission_error:
                allowed_client.blackboard_publish(allowed_namespace, "agent", "p", "m", "event", {})
            assert permission_error.value.response.status_code == 403

            remote_namespace = "workspace:" + "c" * 24
            revision = await service.put_workspace_state(
                remote_namespace, "123456abcdef", {"run_id": "123456abcdef", "tasks": {}}, None
            )
            assert revision == 1
            with pytest.raises(SharedStateConflict):
                await service.put_workspace_state(
                    remote_namespace, "123456abcdef", {"run_id": "123456abcdef", "tasks": {"bad": 1}}, None
                )
            assert (await service.get_workspace_state(remote_namespace, "123456abcdef"))[0] == 1
            await service.put_workspace_artifact(remote_namespace, "123456abcdef", "api", "artifacts/api/schema.yaml", b"openapi: 3.1.0\n")
            assert await service.get_workspace_artifact(remote_namespace, "123456abcdef", "api", "artifacts/api/schema.yaml") == b"openapi: 3.1.0\n"

            unauthorized = RemoteLeaseCoordinator(f"http://127.0.0.1:{port}", "x" * 40)
            with pytest.raises(httpx.HTTPStatusError) as exc_info:
                await unauthorized.acquire("repo:test:worktree:qa", "worker-c", "turn", 120)
            assert exc_info.value.response.status_code == 401

            await service.release(key, "worker-a")
            assert (await service.acquire(key, "worker-b", "turn", 120))[0]
        finally:
            process.terminate()
            await process.wait()

    asyncio.run(scenario())
