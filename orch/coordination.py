from __future__ import annotations

import asyncio
import hashlib
import hmac
import ipaddress
import json
import os
import re
import subprocess
import ssl
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from orch.security import sanitized_process_environment
from orch.storage import BlackboardStore


def repository_namespace(repo_root: Path) -> str:
    """Stable namespace for local clones of the same origin repository."""
    configured = os.getenv("ORCH_COORDINATION_NAMESPACE")
    identity = configured.strip() if configured and configured.strip() else ""
    if not identity:
        remote = subprocess.run(
            ["git", "remote", "get-url", "origin"],
            cwd=repo_root,
            env=sanitized_process_environment(),
            capture_output=True,
            text=True,
            check=False,
        )
        if remote.returncode == 0 and remote.stdout.strip():
            identity = _normalize_remote(remote.stdout.strip())
    if not identity:
        common_dir = subprocess.run(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=repo_root,
            env=sanitized_process_environment(),
            capture_output=True,
            text=True,
            check=False,
        )
        identity = str((repo_root / common_dir.stdout.strip()).resolve()) if common_dir.returncode == 0 else str(repo_root.resolve())
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    return f"repo:{digest[:24]}"


def coordination_store() -> BlackboardStore:
    configured = os.getenv("ORCH_COORDINATION_DB")
    if configured:
        path = Path(configured).expanduser()
    else:
        state_home = Path(os.getenv("XDG_STATE_HOME", Path.home() / ".local" / "state")).expanduser()
        path = state_home / "orch-framework" / "coordination.db"
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    return BlackboardStore(path)


class LocalLeaseCoordinator:
    def __init__(self, store: BlackboardStore) -> None:
        self.store = store

    async def acquire(self, key: str, owner: str, intent: str, ttl_seconds: int) -> tuple[bool, str]:
        return self.store.acquire_lock(key, owner, intent, ttl_seconds)

    async def renew(self, key: str, owner: str, ttl_seconds: int) -> bool:
        return self.store.renew_lock(key, owner, ttl_seconds)

    async def release(self, key: str, owner: str) -> None:
        self.store.release_lock(key, owner)


class RemoteLeaseCoordinator:
    def __init__(self, base_url: str, token: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token

    async def _request(self, action: str, **payload: Any) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.post(
                f"{self.base_url}/v1/leases/{action}",
                json=payload,
                headers={"Authorization": f"Bearer {self.token}"},
            )
            response.raise_for_status()
            return response.json()

    async def acquire(self, key: str, owner: str, intent: str, ttl_seconds: int) -> tuple[bool, str]:
        result = await self._request("acquire", key=key, owner=owner, intent=intent, ttl_seconds=ttl_seconds)
        return bool(result["acquired"]), str(result["message"])

    async def renew(self, key: str, owner: str, ttl_seconds: int) -> bool:
        result = await self._request("renew", key=key, owner=owner, ttl_seconds=ttl_seconds)
        return bool(result["renewed"])

    async def release(self, key: str, owner: str) -> None:
        await self._request("release", key=key, owner=owner)

    def blackboard_publish(self, namespace: str, agent_id: str, provider: str, model: str,
                           event_type: str, payload: dict[str, Any], contract_key: str | None = None) -> int:
        result = self._request_sync(
            "/v1/blackboard/publish", namespace=namespace, agent_id=agent_id, provider=provider,
            model=model, event_type=event_type, payload=payload, contract_key=contract_key,
        )
        return int(result["event_id"])

    def blackboard_events(self, namespace: str, last_seen_id: int, exclude_agent: str | None = None) -> list[dict[str, Any]]:
        result = self._request_sync(
            "/v1/blackboard/read", namespace=namespace, last_seen_id=last_seen_id,
            exclude_agent=exclude_agent,
        )
        return result["events"]

    def _request_sync(self, path: str, **payload: Any) -> dict[str, Any]:
        with httpx.Client(timeout=10.0) as client:
            response = client.post(
                f"{self.base_url}{path}", json=payload,
                headers={"Authorization": f"Bearer {self.token}"},
            )
            response.raise_for_status()
            return response.json()


class CoordinatedBlackboard:
    """Use remote shared events while keeping file locks local to the checkout."""

    def __init__(self, local_store: BlackboardStore, coordinator: RemoteLeaseCoordinator, namespace: str) -> None:
        self.local_store = local_store
        self.coordinator = coordinator
        self.namespace = namespace
        self.redactor = local_store.redactor

    def acquire_lock(self, file_path: str, agent_id: str, intent: str, ttl_seconds: int = 120) -> tuple[bool, str]:
        return self.local_store.acquire_lock(file_path, agent_id, intent, ttl_seconds)

    def release_lock(self, file_path: str, agent_id: str) -> None:
        self.local_store.release_lock(file_path, agent_id)

    def publish_event(self, agent_id: str, provider: str, model: str, event_type: str,
                      payload: dict[str, Any], contract_key: str | None = None) -> int:
        clean_json, _count = self.redactor.redact(json.dumps(payload, ensure_ascii=False))
        clean_payload = json.loads(clean_json)
        return self.coordinator.blackboard_publish(
            self.namespace, agent_id, provider, model, event_type, clean_payload, contract_key
        )

    def get_delta_events(self, last_seen_id: int, exclude_agent: str | None = None) -> list[dict[str, Any]]:
        return self.coordinator.blackboard_events(self.namespace, last_seen_id, exclude_agent)


async def acquire_capacity_slot(
    coordinator: LocalLeaseCoordinator | RemoteLeaseCoordinator,
    namespace: str,
    owner: str,
    capacity: int,
    *,
    ttl_seconds: int = 120,
    retry_seconds: float = 0.5,
) -> str:
    """Wait for a process-shared execution slot scoped to a repository."""
    keys = [f"{namespace}:capacity-slot:{index}" for index in range(max(1, capacity))]
    while True:
        for key in keys:
            acquired, _message = await coordinator.acquire(key, owner, "execution_capacity", ttl_seconds)
            if acquired:
                return key
        await asyncio.sleep(retry_seconds)


def lease_coordinator(repo_root: Path) -> LocalLeaseCoordinator | RemoteLeaseCoordinator:
    remote_url = os.getenv("ORCH_COORDINATION_URL", "").strip()
    if not remote_url:
        return LocalLeaseCoordinator(coordination_store())
    token = os.getenv("ORCH_COORDINATION_TOKEN", "")
    if len(token) < 32:
        raise ValueError("ORCH_COORDINATION_TOKEN must contain at least 32 characters when using remote coordination")
    parsed = urlsplit(remote_url)
    if parsed.scheme not in {"https", "http"} or not parsed.netloc:
        raise ValueError("ORCH_COORDINATION_URL must be an absolute http(s) URL")
    if parsed.scheme != "https" and parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("Remote coordination requires HTTPS; plain HTTP is allowed only on localhost")
    return RemoteLeaseCoordinator(remote_url, token)


def serve_coordination(
    host: str = "127.0.0.1", port: int = 8766, certfile: str | None = None, keyfile: str | None = None
) -> None:
    token = os.getenv("ORCH_COORDINATION_TOKEN", "")
    if len(token) < 32:
        raise ValueError("Set ORCH_COORDINATION_TOKEN to a secret of at least 32 characters before starting the service")
    if bool(certfile) != bool(keyfile):
        raise ValueError("Provide both --certfile and --keyfile to enable TLS")
    try:
        loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = host.lower() == "localhost"
    if not loopback and not certfile:
        raise ValueError("The coordination service only binds to loopback without TLS certificates")
    store = coordination_store()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            actual_auth = self.headers.get("Authorization", "").encode("utf-8")
            expected_auth = f"Bearer {token}".encode("utf-8")
            if not hmac.compare_digest(actual_auth, expected_auth):
                self._respond(401, {"error": "unauthorized"})
                return
            if self.path not in {
                "/v1/leases/acquire", "/v1/leases/renew", "/v1/leases/release",
                "/v1/blackboard/publish", "/v1/blackboard/read",
            }:
                self._respond(404, {"error": "not found"})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if size < 1 or size > 1_048_576:
                    raise ValueError("invalid request size")
                payload = json.loads(self.rfile.read(size))
                if self.path == "/v1/blackboard/publish":
                    namespace = _valid_namespace(payload.get("namespace"))
                    agent_id = _valid_text(payload.get("agent_id"), "agent_id", 128)
                    provider = _valid_text(payload.get("provider", "unknown"), "provider", 80)
                    model = _valid_text(payload.get("model", "unknown"), "model", 160)
                    event_type = _valid_text(payload.get("event_type"), "event_type", 80)
                    event_payload = payload.get("payload")
                    if not isinstance(event_payload, dict):
                        raise ValueError("payload must be a JSON object")
                    raw_payload = json.dumps(event_payload, ensure_ascii=False)
                    if len(raw_payload.encode("utf-8")) > 512 * 1024:
                        raise ValueError("Blackboard payload exceeds the 512 KiB limit")
                    contract_key = payload.get("contract_key")
                    if contract_key is not None and not isinstance(contract_key, str):
                        raise ValueError("contract_key must be text or null")
                    event_id = store.publish_event(
                        f"{namespace}|{agent_id}", provider, model, event_type, event_payload,
                        contract_key[:256] if contract_key else None,
                    )
                    self._respond(200, {"event_id": event_id})
                    return
                if self.path == "/v1/blackboard/read":
                    namespace = _valid_namespace(payload.get("namespace"))
                    last_seen_id = payload.get("last_seen_id", 0)
                    if not isinstance(last_seen_id, int) or last_seen_id < 0:
                        raise ValueError("last_seen_id must be a non-negative integer")
                    exclude_agent = payload.get("exclude_agent")
                    prefix = f"{namespace}|"
                    events = store.get_delta_events(last_seen_id)
                    scoped = []
                    for event in events:
                        stored_agent = event["agent_id"]
                        if not stored_agent.startswith(prefix):
                            continue
                        agent_id = stored_agent[len(prefix):]
                        if exclude_agent and agent_id == exclude_agent:
                            continue
                        event["agent_id"] = agent_id
                        scoped.append(event)
                    self._respond(200, {"events": scoped})
                    return
                key, owner = payload["key"], payload["owner"]
                if not isinstance(key, str) or not key.startswith("repo:") or len(key) > 512:
                    raise ValueError("invalid lease key")
                if not isinstance(owner, str) or not owner or len(owner) > 256:
                    raise ValueError("invalid lease owner")
                action = self.path.rsplit("/", 1)[-1]
                if action == "acquire":
                    intent = payload.get("intent", "worktree")
                    ttl = _valid_ttl(payload.get("ttl_seconds", 120))
                    acquired, message = store.acquire_lock(key, owner, str(intent)[:80], ttl)
                    self._respond(200, {"acquired": acquired, "message": message})
                elif action == "renew":
                    ttl = _valid_ttl(payload.get("ttl_seconds", 120))
                    self._respond(200, {"renewed": store.renew_lock(key, owner, ttl)})
                else:
                    store.release_lock(key, owner)
                    self._respond(200, {"released": True})
            except (KeyError, TypeError, ValueError, UnicodeError, json.JSONDecodeError) as exc:
                self._respond(400, {"error": str(exc)})

        def _respond(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer((host, port), Handler)
    if certfile and keyfile:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(certfile, keyfile)
        server.socket = context.wrap_socket(server.socket, server_side=True)
    print(f"Orch coordination service listening on {host}:{server.server_port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def worktree_lease_key(namespace: str, agent_id: str) -> str:
    return f"{namespace}:worktree:{agent_id}"


def _valid_ttl(value: Any) -> int:
    try:
        ttl = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("ttl_seconds must be an integer between 30 and 3600") from exc
    if not 30 <= ttl <= 3600:
        raise ValueError("ttl_seconds must be an integer between 30 and 3600")
    return ttl


def _valid_namespace(value: Any) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"repo:[a-f0-9]{24}", value):
        raise ValueError("invalid coordination namespace")
    return value


def _valid_text(value: Any, field: str, limit: int) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f"{field} must be non-empty text of at most {limit} characters")
    return value.strip()


def _normalize_remote(remote: str) -> str:
    if "://" in remote:
        parsed = urlsplit(remote)
        host = parsed.hostname or parsed.netloc.split("@")[-1]
        path = parsed.path
    else:
        ssh_match = re.match(r"(?:[^@]+@)?([^:]+):(.+)$", remote)
        if ssh_match:
            host, path = ssh_match.groups()
        else:
            return remote.rstrip("/").removesuffix(".git")
    return f"{host.lower()}/{path.strip('/').removesuffix('.git')}"
