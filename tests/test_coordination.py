from __future__ import annotations

import asyncio
import hashlib
import json
import os
import socket
import sys
import threading
from pathlib import Path
from http.server import BaseHTTPRequestHandler

import httpx
import pytest

from orch.coordination import (
    CoordinatedBlackboard,
    RemoteLeaseCoordinator,
    _BoundedThreadingHTTPServer,
    serve_coordination,
)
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

        def __init__(self, address, _handler, _max_workers, *, request_timeout) -> None:
            bound_addresses.append(address)

        def serve_forever(self) -> None:
            return

        def server_close(self) -> None:
            return

    monkeypatch.setattr("orch.coordination._BoundedThreadingHTTPServer", FakeServer)

    serve_coordination(host="0.0.0.0", port=8766, trusted_proxy=True)

    assert bound_addresses == [("0.0.0.0", 8766)]


def test_bounded_coordination_server_rejects_over_capacity() -> None:
    started = threading.Event()
    release_handler = threading.Event()

    class SlowHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            started.set()
            release_handler.wait(timeout=2)
            body = b"ok"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except OSError:
                pass

    server = _BoundedThreadingHTTPServer(("127.0.0.1", 0), SlowHandler, 1, request_timeout=2)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    first = socket.create_connection(server.server_address, timeout=2)
    second = None
    try:
        first.sendall(b"GET /slow HTTP/1.1\r\nHost: localhost\r\n\r\n")
        assert started.wait(timeout=1)
        second = socket.create_connection(server.server_address, timeout=2)
        second.sendall(b"GET /slow HTTP/1.1\r\nHost: localhost\r\n\r\n")
        assert second.recv(128).startswith(b"HTTP/1.1 503 Service Unavailable")
    finally:
        release_handler.set()
        first.close()
        if second is not None:
            second.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_coordination_service_rate_limits_authenticated_clients(tmp_path: Path) -> None:
    async def scenario() -> None:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        token = "rate-limit-test-secret-token-123456789"
        service_env = os.environ.copy()
        service_env["ORCH_COORDINATION_DB"] = str(tmp_path / "rate-limit.db")
        service_env["ORCH_COORDINATION_TOKEN"] = token
        service_env["ORCH_COORDINATION_RATE_LIMIT_PER_MINUTE"] = "1"
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "orch.cli", "coordination", "serve",
            "--host", "127.0.0.1", "--port", str(port), env=service_env,
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
        )
        url = f"http://127.0.0.1:{port}"
        try:
            async with httpx.AsyncClient(timeout=2) as client:
                for attempt in range(40):
                    try:
                        response = await client.get(url + "/healthz")
                        if response.status_code == 200:
                            break
                    except httpx.ConnectError:
                        if attempt == 39:
                            pytest.fail("coordination service did not start")
                        await asyncio.sleep(0.05)
                payload = {"namespace": "workspace:" + "f" * 24, "run_id": "123456abcdef"}
                headers = {"Authorization": f"Bearer {token}"}
                first = await client.post(url + "/v1/workspaces/get", json=payload, headers=headers)
                second = await client.post(url + "/v1/workspaces/get", json=payload, headers=headers)
                assert first.status_code == 200
                assert second.status_code == 429
                assert second.headers["Retry-After"]
        finally:
            process.terminate()
            await process.wait()

    asyncio.run(scenario())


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
        service_env["ORCH_COORDINATION_MAX_ARTIFACTS_PER_RUN"] = "1"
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
            async with httpx.AsyncClient(timeout=2) as client:
                assert (await client.get(f"http://127.0.0.1:{port}/readyz")).status_code == 200
                assert (await client.get(f"http://127.0.0.1:{port}/metrics")).status_code == 401
                metrics = await client.get(
                    f"http://127.0.0.1:{port}/metrics",
                    headers={"Authorization": f"Bearer {token}"},
                )
                assert metrics.status_code == 200
                assert "orch_coordination_database_bytes" in metrics.text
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
            for index in range(501):
                shared.publish_event("agent-a", "provider", "model", "paged_event", {"index": index})
            paged_events = shared.get_delta_events(0)
            assert len(paged_events) == 502
            assert paged_events[-1]["payload"] == {"index": 500}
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
            assert await service.get_workspace_state(remote_namespace, "123456abcdef", known_revision=1) == (1, None)
            unchanged_hit = await service.get_workspace_state(remote_namespace, "123456abcdef", known_revision=0)
            assert unchanged_hit is not None and unchanged_hit[0] == 1 and unchanged_hit[1] is not None
            await service.put_workspace_artifact(remote_namespace, "123456abcdef", "api", "artifacts/api/schema.yaml", b"openapi: 3.1.0\n")
            assert await service.get_workspace_artifact(remote_namespace, "123456abcdef", "api", "artifacts/api/schema.yaml") == b"openapi: 3.1.0\n"
            with pytest.raises(httpx.HTTPStatusError) as artifact_quota_error:
                await service.put_workspace_artifact(remote_namespace, "123456abcdef", "web", "artifacts/web/contract.yaml", b"openapi: 3.1.0\n")
            assert artifact_quota_error.value.response.status_code == 413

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


def test_silent_tls_client_does_not_block_other_clients(tmp_path, monkeypatch) -> None:
    import shutil
    import socket
    import ssl as _ssl
    import subprocess as _subprocess
    import threading as _threading
    import time as _time

    import httpx as _httpx

    if shutil.which("openssl") is None:
        pytest.skip("openssl CLI is required to create a test certificate")
    cert, key = tmp_path / "cert.pem", tmp_path / "key.pem"
    _subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1", "-subj", "/CN=localhost",
         "-keyout", str(key), "-out", str(cert)],
        check=True, capture_output=True,
    )
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    monkeypatch.setenv("ORCH_COORDINATION_TOKEN", "t" * 40)
    monkeypatch.setenv("ORCH_COORDINATION_DB", str(tmp_path / "c.db"))
    _threading.Thread(
        target=serve_coordination,
        kwargs={"host": "127.0.0.1", "port": port, "certfile": str(cert), "keyfile": str(key)},
        daemon=True,
    ).start()
    deadline = _time.monotonic() + 10
    while True:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
            break
        except OSError:
            if _time.monotonic() > deadline:
                raise
            _time.sleep(0.05)

    silent = socket.create_connection(("127.0.0.1", port))  # never starts the TLS handshake
    try:
        context = _ssl.create_default_context(cafile=str(cert))
        response = _httpx.get(f"https://localhost:{port}/healthz", verify=context, timeout=3.0)
        assert response.status_code == 200
    finally:
        silent.close()


def test_memory_rate_limiter_matches_window_semantics() -> None:
    from orch.coordination import _MemoryRateLimiter

    limiter = _MemoryRateLimiter()
    assert limiter.allow("a", 2) == (True, 0)
    assert limiter.allow("a", 2) == (True, 0)
    allowed, retry_after = limiter.allow("a", 2)
    assert not allowed and 1 <= retry_after <= 60
    assert limiter.allow("b", 2) == (True, 0)


def test_extract_client_ip_honors_forwarded_for_only_with_trusted_proxy() -> None:
    from orch.coordination import _extract_client_ip

    # Direct connections must ignore client-supplied X-Forwarded-For to prevent rate-limit spoofing.
    assert _extract_client_ip("198.51.100.7", "203.0.113.1", trusted_proxy=False) == "198.51.100.7"
    # Behind a trusted proxy, pick the rightmost valid IP appended by the proxy (not spoofed left hops).
    assert _extract_client_ip("172.18.0.2", "1.1.1.1, 203.0.113.9", trusted_proxy=True) == "203.0.113.9"
    assert _extract_client_ip("172.18.0.2", "not-an-ip, 2001:db8::42", trusted_proxy=True) == "2001:db8::42"
    assert _extract_client_ip("172.18.0.2", "garbage", trusted_proxy=True) == "172.18.0.2"
