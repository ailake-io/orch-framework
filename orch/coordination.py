from __future__ import annotations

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
            if self.path not in {"/v1/leases/acquire", "/v1/leases/renew", "/v1/leases/release"}:
                self._respond(404, {"error": "not found"})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if size < 1 or size > 16384:
                    raise ValueError("invalid request size")
                payload = json.loads(self.rfile.read(size))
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
