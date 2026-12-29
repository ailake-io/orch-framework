from __future__ import annotations

import asyncio
import base64
from collections import Counter
import hashlib
import hmac
import ipaddress
import json
import logging
import os
import random
import re
import sqlite3
import subprocess
import ssl
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from orch.jwt_auth import resolve_jwks_url, resolve_jwt_secret, verify_hs256_jwt, verify_jwks_jwt
from orch.security import sanitized_process_environment
from orch.storage import (
    BlackboardStore,
    CoordinationQuotaExceeded,
    PostgresBlackboardStore,
    SharedStateConflict,
    is_production_mode,
    resolve_postgres_url,
)

MAX_BLACKBOARD_PAGE_SIZE = 500
MAX_BLACKBOARD_READ_EVENTS = 10000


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


def coordination_store() -> BlackboardStore | PostgresBlackboardStore:
    database_url = resolve_postgres_url("ORCH_COORDINATION_DATABASE_URL", "ORCH_DATABASE_URL")
    if database_url:
        return PostgresBlackboardStore(database_url)
    if is_production_mode():
        raise RuntimeError(
            "SQLite is disabled in production mode (ORCH_ENV=production). "
            "Set ORCH_COORDINATION_DATABASE_URL (or ORCH_COORDINATION_DATABASE_URL_FILE / ORCH_DATABASE_URL) "
            "to a PostgreSQL connection string and install 'orch-ai[postgres]'."
        )
    configured = os.getenv("ORCH_COORDINATION_DB")
    if configured:
        path = Path(configured).expanduser()
    else:
        state_home = Path(os.getenv("XDG_STATE_HOME", Path.home() / ".local" / "state")).expanduser()
        path = state_home / "orch-framework" / "coordination.db"
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    max_database_bytes = _positive_env_int("ORCH_COORDINATION_MAX_DB_BYTES", 5 * 1024**3, 10 * 1024**2, 1024**4)
    return BlackboardStore(path, max_database_bytes=max_database_bytes)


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
    def __init__(
        self,
        base_url: str,
        token: str,
        *,
        cert: str | tuple[str, str] | None = None,
        verify: str | bool = True,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        client_kwargs: dict[str, Any] = {
            "timeout": httpx.Timeout(10.0, connect=5.0),
            "limits": httpx.Limits(
                max_connections=32, max_keepalive_connections=16, keepalive_expiry=30.0
            ),
            "verify": verify,
        }
        if cert is not None:
            client_kwargs["cert"] = cert
        self._client = httpx.Client(**client_kwargs)

    def acquire_sync(self, key: str, owner: str, intent: str, ttl_seconds: int) -> tuple[bool, str]:
        result = self._request_sync("/v1/leases/acquire", key=key, owner=owner, intent=intent, ttl_seconds=ttl_seconds)
        return bool(result["acquired"]), str(result["message"])

    def renew_sync(self, key: str, owner: str, ttl_seconds: int) -> bool:
        return bool(self._request_sync("/v1/leases/renew", key=key, owner=owner, ttl_seconds=ttl_seconds)["renewed"])

    def release_sync(self, key: str, owner: str) -> None:
        self._request_sync("/v1/leases/release", key=key, owner=owner)

    async def acquire(self, key: str, owner: str, intent: str, ttl_seconds: int) -> tuple[bool, str]:
        return await asyncio.to_thread(self.acquire_sync, key, owner, intent, ttl_seconds)

    async def renew(self, key: str, owner: str, ttl_seconds: int) -> bool:
        return await asyncio.to_thread(self.renew_sync, key, owner, ttl_seconds)

    async def release(self, key: str, owner: str) -> None:
        await asyncio.to_thread(self.release_sync, key, owner)

    @staticmethod
    def file_lock_key(namespace: str, path: str) -> str:
        return f"{namespace}:file:{hashlib.sha256(path.encode()).hexdigest()}"

    def blackboard_publish(self, namespace: str, agent_id: str, provider: str, model: str,
                           event_type: str, payload: dict[str, Any], contract_key: str | None = None) -> int:
        result = self._request_sync(
            "/v1/blackboard/publish", namespace=namespace, agent_id=agent_id, provider=provider,
            model=model, event_type=event_type, payload=payload, contract_key=contract_key,
        )
        return int(result["event_id"])

    def blackboard_events(self, namespace: str, last_seen_id: int, exclude_agent: str | None = None) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        cursor = last_seen_id
        while True:
            result = self._request_sync(
                "/v1/blackboard/read", namespace=namespace, last_seen_id=cursor,
                exclude_agent=exclude_agent, limit=MAX_BLACKBOARD_PAGE_SIZE,
            )
            page = result["events"]
            events.extend(page)
            if len(page) < MAX_BLACKBOARD_PAGE_SIZE or len(events) >= MAX_BLACKBOARD_READ_EVENTS:
                return events
            cursor = int(page[-1]["id"])

    def _request_sync(self, path: str, **payload: Any) -> dict[str, Any]:
        response = self._client.post(
            f"{self.base_url}{path}", json=payload,
            headers={"Authorization": f"Bearer {self.token}"},
        )
        response.raise_for_status()
        return response.json()

    def close(self) -> None:
        self._client.close()

    async def get_workspace_state(
        self, namespace: str, run_id: str, *, known_revision: int | None = None
    ) -> tuple[int, dict[str, Any] | None] | None:
        return await asyncio.to_thread(
            self.get_workspace_state_sync, namespace, run_id, known_revision=known_revision
        )

    def get_workspace_state_sync(
        self, namespace: str, run_id: str, *, known_revision: int | None = None
    ) -> tuple[int, dict[str, Any] | None] | None:
        request: dict[str, Any] = {"namespace": namespace, "run_id": run_id}
        if known_revision is not None:
            request["known_revision"] = known_revision
        result = self._request_sync("/v1/workspaces/get", **request)
        if result.get("unchanged"):
            return (int(result["revision"]), None)
        return (int(result["revision"]), result["state"]) if result.get("state") is not None else None

    async def put_workspace_state(
        self, namespace: str, run_id: str, state: dict[str, Any], expected_revision: int | None
    ) -> int:
        return await asyncio.to_thread(
            self.put_workspace_state_sync, namespace, run_id, state, expected_revision
        )

    def put_workspace_state_sync(
        self, namespace: str, run_id: str, state: dict[str, Any], expected_revision: int | None
    ) -> int:
        try:
            result = self._request_sync(
                "/v1/workspaces/put", namespace=namespace, run_id=run_id,
                state=state, expected_revision=expected_revision,
            )
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 409:
                raise SharedStateConflict("remote workspace state revision changed") from exc
            raise
        return int(result["revision"])

    async def put_workspace_artifact(
        self, namespace: str, run_id: str, task_id: str, artifact_path: str, content: bytes
    ) -> None:
        encoded = base64.b64encode(content).decode("ascii")
        await asyncio.to_thread(
            self._request_sync, "/v1/workspaces/artifact/put", namespace=namespace,
            run_id=run_id, task_id=task_id, artifact_path=artifact_path, content=encoded,
        )

    async def get_workspace_artifact(
        self, namespace: str, run_id: str, task_id: str, artifact_path: str
    ) -> bytes | None:
        result = await asyncio.to_thread(
            self._request_sync, "/v1/workspaces/artifact/get", namespace=namespace,
            run_id=run_id, task_id=task_id, artifact_path=artifact_path,
        )
        value = result.get("content")
        return base64.b64decode(value, validate=True) if value is not None else None


class CoordinatedBlackboard:
    """Route repo-scoped file leases and Blackboard events through local or remote coordination."""

    def __init__(
        self,
        local_store: BlackboardStore,
        coordinator: LocalLeaseCoordinator | RemoteLeaseCoordinator,
        namespace: str,
    ) -> None:
        self.local_store = local_store
        self.coordinator = coordinator
        self.namespace = namespace
        self.redactor = local_store.redactor
        self._lock_owners: dict[tuple[str, str], str] = {}

    def acquire_lock(self, file_path: str, agent_id: str, intent: str, ttl_seconds: int = 120) -> tuple[bool, str]:
        owner = f"{agent_id}:{uuid.uuid4().hex}"
        if isinstance(self.coordinator, RemoteLeaseCoordinator):
            acquired, message = self.coordinator.acquire_sync(
                self.coordinator.file_lock_key(self.namespace, file_path), owner, intent, ttl_seconds
            )
        else:
            acquired, message = self.local_store.acquire_lock(
                f"{self.namespace}:file:{file_path}", owner, intent, ttl_seconds
            )
        if acquired:
            self._lock_owners[(file_path, agent_id)] = owner
        return acquired, message

    def release_lock(self, file_path: str, agent_id: str) -> None:
        owner = self._lock_owners.pop((file_path, agent_id), None)
        if owner is None:
            return
        if isinstance(self.coordinator, RemoteLeaseCoordinator):
            self.coordinator.release_sync(self.coordinator.file_lock_key(self.namespace, file_path), owner)
        else:
            self.local_store.release_lock(f"{self.namespace}:file:{file_path}", owner)

    def renew_lock(self, file_path: str, agent_id: str, ttl_seconds: int = 120) -> bool:
        owner = self._lock_owners.get((file_path, agent_id))
        if owner is None:
            return False
        if isinstance(self.coordinator, RemoteLeaseCoordinator):
            return self.coordinator.renew_sync(
                self.coordinator.file_lock_key(self.namespace, file_path), owner, ttl_seconds
            )
        return self.local_store.renew_lock(f"{self.namespace}:file:{file_path}", owner, ttl_seconds)

    def publish_event(self, agent_id: str, provider: str, model: str, event_type: str,
                      payload: dict[str, Any], contract_key: str | None = None) -> int:
        if isinstance(self.coordinator, LocalLeaseCoordinator):
            return self.local_store.publish_event(agent_id, provider, model, event_type, payload, contract_key)
        clean_json, _count = self.redactor.redact(json.dumps(payload, ensure_ascii=False))
        clean_payload = json.loads(clean_json)
        return self.coordinator.blackboard_publish(self.namespace, agent_id, provider, model, event_type,
                                                   clean_payload, contract_key)

    def get_delta_events(self, last_seen_id: int, exclude_agent: str | None = None) -> list[dict[str, Any]]:
        if isinstance(self.coordinator, LocalLeaseCoordinator):
            return self.local_store.get_delta_events(last_seen_id, exclude_agent)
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
    delay = retry_seconds
    while True:
        # Start at a random slot so waiters spread across keys instead of all hammering slot 0.
        offset = random.randrange(len(keys))
        for key in keys[offset:] + keys[:offset]:
            acquired, _message = await coordinator.acquire(key, owner, "execution_capacity", ttl_seconds)
            if acquired:
                return key
        # Exponential backoff with jitter: N waiters x N slots of polling otherwise floods the service.
        await asyncio.sleep(delay * random.uniform(0.5, 1.5))
        delay = min(delay * 2, 5.0)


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
    client_cert = os.getenv("ORCH_COORDINATION_CLIENT_CERT", "").strip()
    client_key = os.getenv("ORCH_COORDINATION_CLIENT_KEY", "").strip()
    ca_file = os.getenv("ORCH_COORDINATION_CA_FILE", "").strip()
    if bool(client_cert) != bool(client_key):
        raise ValueError("Set both ORCH_COORDINATION_CLIENT_CERT and ORCH_COORDINATION_CLIENT_KEY for mTLS")
    cert_pair = (client_cert, client_key) if client_cert and client_key else None
    verify: str | bool = ca_file if ca_file else True
    return RemoteLeaseCoordinator(remote_url, token, cert=cert_pair, verify=verify)


def serve_coordination(
    host: str = "127.0.0.1",
    port: int = 8766,
    certfile: str | None = None,
    keyfile: str | None = None,
    ca_file: str | None = None,
    trusted_proxy: bool = False,
) -> None:
    token = _coordination_service_token()
    acl_path = os.getenv("ORCH_COORDINATION_CLIENTS_FILE", "").strip()
    clients = _load_clients_file(Path(acl_path).expanduser()) if acl_path else []
    jwt_secret = resolve_jwt_secret()
    jwks_url = resolve_jwks_url()
    jwt_issuer = os.getenv("ORCH_COORDINATION_JWT_ISSUER", "").strip() or None
    jwt_audience = os.getenv("ORCH_COORDINATION_JWT_AUDIENCE", "").strip() or None
    if bool(certfile) != bool(keyfile):
        raise ValueError("Provide both --certfile and --keyfile to enable TLS")
    if ca_file and not (certfile and keyfile):
        raise ValueError("--ca-file requires --certfile and --keyfile to enable mTLS")
    try:
        loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = host.lower() == "localhost"
    if not loopback and not certfile and not trusted_proxy:
        raise ValueError("A non-loopback bind requires TLS certificates or the explicit --trusted-proxy option")
    store = coordination_store()
    retention_days = _positive_env_int("ORCH_COORDINATION_RETENTION_DAYS", 90, 1, 36500)
    max_concurrent = _positive_env_int("ORCH_COORDINATION_MAX_CONCURRENT_REQUESTS", 64, 1, 1024)
    rate_per_minute = _positive_env_int("ORCH_COORDINATION_RATE_LIMIT_PER_MINUTE", 600, 1, 100000)
    max_events_per_namespace = _positive_env_int("ORCH_COORDINATION_MAX_EVENTS_PER_NAMESPACE", 250000, 1, 10000000)
    max_database_bytes = _positive_env_int("ORCH_COORDINATION_MAX_DB_BYTES", 5 * 1024**3, 10 * 1024**2, 1024**4)
    max_workspace_runs_per_namespace = _positive_env_int(
        "ORCH_COORDINATION_MAX_WORKSPACE_RUNS_PER_NAMESPACE", 256, 1, 100000
    )
    max_workspace_state_bytes = _positive_env_int(
        "ORCH_COORDINATION_MAX_WORKSPACE_STATE_BYTES", 512 * 1024, 1024, 1_048_576
    )
    max_artifacts_per_run = _positive_env_int("ORCH_COORDINATION_MAX_ARTIFACTS_PER_RUN", 512, 1, 100000)
    max_artifact_bytes_per_run = _positive_env_int(
        "ORCH_COORDINATION_MAX_ARTIFACT_BYTES_PER_RUN", 64 * 1024 * 1024, 128 * 1024, 10 * 1024**3
    )
    store.prune_coordination_data(retention_days)
    # SQLite serves one host, so an in-memory limiter avoids a BEGIN IMMEDIATE write (which
    # serializes every request) per call. PostgreSQL may back several replicas: keep it shared.
    allow_request = (
        store.allow_rate_limited_request if isinstance(store, PostgresBlackboardStore)
        else _MemoryRateLimiter().allow
    )

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _client_ip(self) -> str:
            return _extract_client_ip(
                self.client_address[0],
                self.headers.get("X-Forwarded-For", ""),
                trusted_proxy=trusted_proxy,
            )

        def do_GET(self) -> None:
            self._request_started = time.monotonic()
            if self.path == "/readyz":
                # readyz touches the database; throttle it like other unauthenticated traffic.
                allowed, retry_after = allow_request(f"probe:{self._client_ip()}", rate_per_minute)
                if not allowed:
                    self._respond(429, {"error": "request rate limit exceeded"}, {"Retry-After": str(retry_after)})
                    return
            if self.path == "/healthz":
                self._respond(200, {"status": "ok"})
            elif self.path == "/readyz":
                try:
                    with store._connect() as conn:
                        conn.execute("SELECT 1").fetchone()
                    self._respond(200, {"status": "ready"})
                except Exception:
                    self._respond(503, {"status": "not ready"})
            elif self.path == "/metrics":
                principal = _authenticate(
                    self.headers.get("Authorization", ""),
                    token,
                    clients,
                    jwt_secret=jwt_secret,
                    jwks_url=jwks_url,
                    jwt_issuer=jwt_issuer,
                    jwt_audience=jwt_audience,
                )
                if principal is None:
                    self._respond(401, {"error": "unauthorized"})
                    return
                self._respond_text(
                    200, metrics.prometheus(store.storage_size_bytes(), server.active_requests),
                    "text/plain; version=0.0.4; charset=utf-8",
                )
            else:
                self._respond(404, {"error": "not found"})

        def do_POST(self) -> None:
            self._request_started = time.monotonic()
            principal = _authenticate(
                self.headers.get("Authorization", ""),
                token,
                clients,
                jwt_secret=jwt_secret,
                jwks_url=jwks_url,
                jwt_issuer=jwt_issuer,
                jwt_audience=jwt_audience,
            )
            rate_key = principal["id"] if principal else f"unauthenticated:{self._client_ip()}"
            try:
                allowed, retry_after = allow_request(rate_key, rate_per_minute)
            except sqlite3.OperationalError as exc:
                if "full" in str(exc).lower():
                    self._respond(507, {"error": "coordination database has reached its storage limit"})
                else:
                    self._respond(503, {"error": "coordination database is temporarily busy"}, {"Retry-After": "5"})
                return
            if not allowed:
                self._respond(429, {"error": "request rate limit exceeded"}, {"Retry-After": str(retry_after)})
                return
            if principal is None:
                self._respond(401, {"error": "unauthorized"})
                return
            if self.path not in {
                "/v1/leases/acquire", "/v1/leases/renew", "/v1/leases/release",
                "/v1/blackboard/publish", "/v1/blackboard/read",
                "/v1/workspaces/get", "/v1/workspaces/put",
                "/v1/workspaces/artifact/put", "/v1/workspaces/artifact/get",
            }:
                self._respond(404, {"error": "not found"})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if size < 1 or size > 1_048_576:
                    raise ValueError("invalid request size")
                payload = json.loads(self.rfile.read(size))
                if not isinstance(payload, dict):
                    raise ValueError("request body must be a JSON object")
                if self.path.startswith("/v1/workspaces/"):
                    namespace = _valid_namespace(payload.get("namespace"))
                    _authorize(principal, "workspace", namespace)
                    run_id = _valid_run_id(payload.get("run_id"))
                    if self.path == "/v1/workspaces/get":
                        known_revision = payload.get("known_revision")
                        if known_revision is not None and (
                            isinstance(known_revision, bool) or not isinstance(known_revision, int) or known_revision < 0
                        ):
                            raise ValueError("known_revision must be null or a non-negative integer")
                        stored = store.get_shared_workspace_state(namespace, run_id)
                        if stored and known_revision is not None and stored[0] == known_revision:
                            self._respond(200, {"revision": stored[0], "unchanged": True, "state": None})
                            return
                        self._respond(200, {"revision": stored[0] if stored else None,
                                            "unchanged": False,
                                            "state": stored[1] if stored else None})
                        return
                    if self.path == "/v1/workspaces/put":
                        state = payload.get("state")
                        expected = payload.get("expected_revision")
                        if not isinstance(state, dict) or (expected is not None and (not isinstance(expected, int) or expected < 0)):
                            raise ValueError("state must be an object and expected_revision must be null or non-negative")
                        if state.get("run_id") != run_id:
                            raise ValueError("workspace state run_id does not match request")
                        try:
                            revision = store.put_shared_workspace_state(
                                namespace, run_id, state, expected,
                                max_runs_per_namespace=max_workspace_runs_per_namespace,
                                max_state_bytes=max_workspace_state_bytes,
                            )
                        except SharedStateConflict as exc:
                            self._respond(409, {"error": str(exc)})
                            return
                        except CoordinationQuotaExceeded as exc:
                            headers = {"Retry-After": "3600"} if exc.status_code == 429 else None
                            self._respond(exc.status_code, {"error": str(exc)}, headers)
                            return
                        self._respond(200, {"revision": revision})
                        return
                    task_id = _valid_task_id(payload.get("task_id"))
                    artifact_path = _valid_artifact_path(payload.get("artifact_path"))
                    if self.path.endswith("/put"):
                        encoded = payload.get("content")
                        if not isinstance(encoded, str):
                            raise ValueError("artifact content must be base64 text")
                        content = base64.b64decode(encoded, validate=True)
                        if len(content) > 128 * 1024:
                            raise ValueError("workspace artifact exceeds the 128 KiB limit")
                        try:
                            store.put_shared_workspace_artifact(
                                namespace, run_id, task_id, artifact_path, content,
                                max_artifacts=max_artifacts_per_run,
                                max_total_bytes=max_artifact_bytes_per_run,
                            )
                        except CoordinationQuotaExceeded as exc:
                            self._respond(413, {"error": str(exc)})
                            return
                        self._respond(200, {"stored": True})
                    else:
                        content = store.get_shared_workspace_artifact(namespace, run_id, task_id, artifact_path)
                        self._respond(200, {"content": base64.b64encode(content).decode("ascii") if content is not None else None})
                    return
                if self.path == "/v1/blackboard/publish":
                    namespace = _valid_namespace(payload.get("namespace"))
                    _authorize(principal, "blackboard", namespace)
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
                    try:
                        event_id = store.publish_event(
                            f"{namespace}|{agent_id}", provider, model, event_type, event_payload,
                            contract_key[:256] if contract_key else None,
                            coordination_namespace=namespace,
                            max_namespace_events=max_events_per_namespace,
                        )
                    except CoordinationQuotaExceeded as exc:
                        self._respond(exc.status_code, {"error": str(exc)}, {"Retry-After": "3600"})
                        return
                    self._respond(200, {"event_id": event_id})
                    return
                if self.path == "/v1/blackboard/read":
                    namespace = _valid_namespace(payload.get("namespace"))
                    _authorize(principal, "blackboard", namespace)
                    last_seen_id = payload.get("last_seen_id", 0)
                    if not isinstance(last_seen_id, int) or last_seen_id < 0:
                        raise ValueError("last_seen_id must be a non-negative integer")
                    exclude_agent = payload.get("exclude_agent")
                    if exclude_agent is not None and not isinstance(exclude_agent, str):
                        raise ValueError("exclude_agent must be text or null")
                    limit = _positive_env_int_value(
                        payload.get("limit", MAX_BLACKBOARD_PAGE_SIZE), "limit", 1, MAX_BLACKBOARD_PAGE_SIZE
                    )
                    events = store.get_delta_events(
                        last_seen_id, exclude_agent, coordination_namespace=namespace, limit=limit
                    )
                    for event in events:
                        event["agent_id"] = event["agent_id"].split("|", 1)[-1]
                    self._respond(200, {"events": events})
                    return
                key, owner = payload["key"], payload["owner"]
                if not isinstance(key, str) or not re.match(r"^(repo|workspace):", key) or len(key) > 512:
                    raise ValueError("invalid lease key")
                namespace = _namespace_from_key(key)
                _authorize(principal, "leases", namespace)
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
            except PermissionError as exc:
                self._respond(403, {"error": str(exc)})
            except (KeyError, TypeError, ValueError, UnicodeError, json.JSONDecodeError) as exc:
                self._respond(400, {"error": str(exc)})
            except sqlite3.OperationalError as exc:
                message = str(exc).lower()
                if "full" in message:
                    detail = (
                        f"coordination SQLite database reached its {max_database_bytes}-byte limit"
                        if store.max_database_bytes is not None else "coordination database reported insufficient storage"
                    )
                    self._respond(507, {"error": detail})
                else:
                    self._respond(503, {"error": "coordination database is temporarily busy"}, {"Retry-After": "5"})

        def _respond(self, status: int, payload: dict[str, Any], headers: dict[str, str] | None = None) -> None:
            metrics.observe(status, time.monotonic() - getattr(self, "_request_started", time.monotonic()))
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            for name, value in (headers or {}).items():
                self.send_header(name, value)
            self.end_headers()
            try:
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _respond_text(self, status: int, payload: str, content_type: str) -> None:
            metrics.observe(status, time.monotonic() - getattr(self, "_request_started", time.monotonic()))
            raw = payload.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            try:
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = _BoundedThreadingHTTPServer((host, port), Handler, max_concurrent, request_timeout=15.0)
    metrics = _RequestMetrics()
    if certfile and keyfile:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(certfile, keyfile)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        if ca_file:
            context.load_verify_locations(cafile=ca_file)
            context.verify_mode = ssl.CERT_REQUIRED
        # Handshake later in the worker thread (after the per-connection timeout is set): a
        # handshake inside accept() would let one silent client block the whole accept loop.
        server.socket = context.wrap_socket(server.socket, server_side=True, do_handshake_on_connect=False)
    print(f"Orch coordination service listening on {host}:{server.server_port}")
    stop_maintenance = threading.Event()

    def maintenance() -> None:
        while not stop_maintenance.wait(3600):
            try:
                store.prune_coordination_data(retention_days)
            except Exception:
                logging.getLogger(__name__).exception("Coordination data retention failed")

    maintenance_thread = threading.Thread(target=maintenance, name="orch-coordination-retention", daemon=True)
    maintenance_thread.start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_maintenance.set()
        maintenance_thread.join(timeout=2)
        server.server_close()
        store.close()


class _MemoryRateLimiter:
    """Fixed one-minute window per principal, same semantics as the database limiter."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._windows: dict[str, tuple[int, int]] = {}

    def allow(self, principal: str, requests_per_minute: int) -> tuple[bool, int]:
        now = time.time()
        window_start = int(now // 60) * 60
        with self._lock:
            if len(self._windows) > 100_000:  # drop stale windows so random keys cannot grow memory
                self._windows = {k: v for k, v in self._windows.items() if v[0] == window_start}
            start, count = self._windows.get(principal, (window_start, 0))
            if start != window_start:
                count = 0
            if count >= requests_per_minute:
                return False, max(1, window_start + 60 - int(now))
            self._windows[principal] = (window_start, count + 1)
            return True, 0


class _RequestMetrics:
    _duration_boundaries = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 5.0, 10.0)

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._requests: Counter[int] = Counter()
        self._duration_seconds = 0.0
        self._duration_count = 0
        self._duration_buckets: Counter[float] = Counter()

    def observe(self, status: int, duration_seconds: float) -> None:
        with self._lock:
            self._requests[status] += 1
            self._duration_seconds += duration_seconds
            self._duration_count += 1
            for boundary in self._duration_boundaries:
                if duration_seconds <= boundary:
                    self._duration_buckets[boundary] += 1

    def prometheus(self, database_bytes: int, active_requests: int) -> str:
        with self._lock:
            counts = dict(self._requests)
            duration = self._duration_seconds
            duration_count = self._duration_count
            duration_buckets = dict(self._duration_buckets)
        lines = [
            "# HELP orch_coordination_requests_total HTTP responses by status.",
            "# TYPE orch_coordination_requests_total counter",
        ]
        lines.extend(
            f'orch_coordination_requests_total{{status="{status}"}} {count}'
            for status, count in sorted(counts.items())
        )
        lines.extend([
            "# HELP orch_coordination_request_duration_seconds Request handling latency.",
            "# TYPE orch_coordination_request_duration_seconds histogram",
        ])
        lines.extend(
            f'orch_coordination_request_duration_seconds_bucket{{le="{boundary:g}"}} {duration_buckets.get(boundary, 0)}'
            for boundary in self._duration_boundaries
        )
        lines.extend([
            f'orch_coordination_request_duration_seconds_bucket{{le="+Inf"}} {duration_count}',
            f"orch_coordination_request_duration_seconds_sum {duration:.6f}",
            f"orch_coordination_request_duration_seconds_count {duration_count}",
            "# HELP orch_coordination_database_bytes Database size in bytes.",
            "# TYPE orch_coordination_database_bytes gauge",
            f"orch_coordination_database_bytes {database_bytes}",
            "# HELP orch_coordination_active_requests Active HTTP handlers.",
            "# TYPE orch_coordination_active_requests gauge",
            f"orch_coordination_active_requests {active_requests}",
            "",
        ])
        return "\n".join(lines)


class _BoundedThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128

    def __init__(self, server_address: tuple[str, int], handler: Any, max_workers: int, *, request_timeout: float) -> None:
        self._request_slots = threading.BoundedSemaphore(max_workers)
        self._request_timeout = request_timeout
        self.active_requests = 0
        self._active_lock = threading.Lock()
        super().__init__(server_address, handler)

    def get_request(self) -> tuple[Any, Any]:
        request, client_address = super().get_request()
        request.settimeout(self._request_timeout)
        return request, client_address

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self._request_slots.acquire(blocking=False):
            try:
                request.sendall(
                    b"HTTP/1.1 503 Service Unavailable\r\nConnection: close\r\nContent-Length: 0\r\n\r\n"
                )
            except OSError:
                pass
            self.shutdown_request(request)
            return
        with self._active_lock:
            self.active_requests += 1
        try:
            super().process_request(request, client_address)
        except Exception:
            with self._active_lock:
                self.active_requests -= 1
            self._request_slots.release()
            raise

    def finish_request(self, request: Any, client_address: Any) -> None:
        if isinstance(request, ssl.SSLSocket):
            try:
                request.do_handshake()
            except (ssl.SSLError, OSError):
                return
        super().finish_request(request, client_address)

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            with self._active_lock:
                self.active_requests -= 1
            self._request_slots.release()


def _extract_client_ip(peer_ip: str, x_forwarded_for: str, *, trusted_proxy: bool) -> str:
    """Resolve client IP for rate limiting; honor X-Forwarded-For only behind a trusted reverse proxy."""
    if trusted_proxy and x_forwarded_for:
        # Use the rightmost valid entry added by the trusted proxy so callers cannot spoof earlier hops.
        for candidate in reversed(x_forwarded_for.split(",")):
            cleaned = candidate.strip()
            if not cleaned:
                continue
            try:
                return str(ipaddress.ip_address(cleaned))
            except ValueError:
                continue
    return peer_ip


def _positive_env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    return _positive_env_int_value(os.getenv(name, str(default)), name, minimum, maximum)


def _positive_env_int_value(value: Any, name: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer between {minimum} and {maximum}")
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer between {minimum} and {maximum}") from exc
    if not minimum <= number <= maximum:
        raise ValueError(f"{name} must be an integer between {minimum} and {maximum}")
    return number


def _coordination_service_token() -> str:
    token = os.getenv("ORCH_COORDINATION_TOKEN", "")
    token_file = os.getenv("ORCH_COORDINATION_TOKEN_FILE", "").strip()
    if token and token_file:
        raise ValueError("Set only one of ORCH_COORDINATION_TOKEN or ORCH_COORDINATION_TOKEN_FILE")
    if token_file:
        try:
            token = Path(token_file).expanduser().read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise ValueError(f"cannot read coordination token file '{token_file}': {exc}") from exc
    if len(token) < 32:
        raise ValueError("Set ORCH_COORDINATION_TOKEN or ORCH_COORDINATION_TOKEN_FILE to a secret of at least 32 characters")
    return token


def worktree_lease_key(namespace: str, agent_id: str) -> str:
    return f"{namespace}:worktree:{agent_id}"


def _load_clients_file(path: Path) -> list[dict[str, Any]]:
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read coordination client ACL file '{path}': {exc}") from exc
    if not isinstance(content, dict) or not isinstance(content.get("clients"), list):
        raise ValueError("coordination client ACL file must contain a 'clients' array")
    clients: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()
    for item in content["clients"]:
        if not isinstance(item, dict):
            raise ValueError("each coordination client must be an object")
        client_id = _valid_text(item.get("id"), "client id", 80)
        token_hash = item.get("token_sha256")
        if not isinstance(token_hash, str) or not re.fullmatch(r"[a-f0-9]{64}", token_hash):
            raise ValueError(f"client '{client_id}' needs a lowercase SHA-256 token_sha256")
        namespaces = item.get("namespaces")
        permissions = item.get("permissions")
        if not isinstance(namespaces, list) or not namespaces or not all(
            isinstance(value, str)
            and (value in {"*", "repo:*", "workspace:*"} or _is_valid_namespace(value))
            for value in namespaces
        ):
            raise ValueError(f"client '{client_id}' needs namespaces with valid ids or '*'")
        if (
            not isinstance(permissions, list)
            or not permissions
            or not all(isinstance(permission, str) for permission in permissions)
            or not set(permissions) <= {"leases", "blackboard", "workspace"}
        ):
            raise ValueError(f"client '{client_id}' has invalid permissions")
        if client_id in seen_ids or token_hash in seen_hashes:
            raise ValueError("coordination client ids and token hashes must be unique")
        seen_ids.add(client_id)
        seen_hashes.add(token_hash)
        clients.append({"id": client_id, "token_sha256": token_hash, "namespaces": namespaces,
                        "permissions": set(permissions)})
    if not clients:
        raise ValueError("coordination client ACL file must define at least one client")
    return clients


def _authenticate(
    authorization: str,
    admin_token: str,
    clients: list[dict[str, Any]],
    *,
    jwt_secret: str | None = None,
    jwks_url: str | None = None,
    jwt_issuer: str | None = None,
    jwt_audience: str | None = None,
) -> dict[str, Any] | None:
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token:
        return None
    if hmac.compare_digest(token, admin_token):
        return {"id": "admin", "permissions": {"leases", "blackboard", "workspace"}, "namespaces": ["*"]}
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    for client in clients:
        if hmac.compare_digest(token_hash, client["token_sha256"]):
            return client
    if (jwt_secret or jwks_url) and token.count(".") == 2:
        claims = verify_hs256_jwt(token, jwt_secret, issuer=jwt_issuer, audience=jwt_audience) if jwt_secret else None
        if claims is None and jwks_url:
            claims = verify_jwks_jwt(token, jwks_url, issuer=jwt_issuer, audience=jwt_audience)
        if claims is None:
            return None
        sub = claims.get("sub")
        namespaces = claims.get("namespaces")
        permissions = claims.get("permissions")
        if (
            not isinstance(sub, str)
            or not sub.strip()
            or len(sub) > 80
            or not isinstance(namespaces, list)
            or not namespaces
            or not all(
                isinstance(v, str) and (v in {"*", "repo:*", "workspace:*"} or _is_valid_namespace(v))
                for v in namespaces
            )
            or not isinstance(permissions, list)
            or not permissions
            or not all(isinstance(p, str) for p in permissions)
            or not set(permissions) <= {"leases", "blackboard", "workspace"}
        ):
            return None
        return {
            "id": f"jwt:{sub.strip()}",
            "namespaces": namespaces,
            "permissions": set(permissions),
        }
    return None


def _authorize(principal: dict[str, Any], permission: str, namespace: str) -> None:
    if permission not in principal["permissions"]:
        raise PermissionError(f"client '{principal['id']}' lacks '{permission}' permission")
    allowed_namespaces = principal["namespaces"]
    allowed = (
        "*" in allowed_namespaces
        or namespace in allowed_namespaces
        or any(pattern.endswith(":*") and namespace.startswith(pattern[:-1]) for pattern in allowed_namespaces)
    )
    if not allowed:
        raise PermissionError(f"client '{principal['id']}' is not allowed to access namespace '{namespace}'")


def _is_valid_namespace(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"(?:repo|workspace):[a-f0-9]{24}", value) is not None


def _namespace_from_key(key: str) -> str:
    match = re.match(r"^((?:repo|workspace):[^:]+):", key)
    if not match:
        raise ValueError("lease key must begin with a coordination namespace")
    return match.group(1)


def _valid_run_id(value: Any) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{12}", value):
        raise ValueError("run_id must be the 12-character workspace run id")
    return value


def _valid_task_id(value: Any) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,31}", value):
        raise ValueError("invalid workspace task id")
    return value


def _valid_artifact_path(value: Any) -> str:
    if not isinstance(value, str) or not value or len(value) > 512 or "\\" in value:
        raise ValueError("invalid workspace artifact path")
    parts = value.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise ValueError("invalid workspace artifact path")
    return value


def _valid_ttl(value: Any) -> int:
    try:
        ttl = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("ttl_seconds must be an integer between 30 and 3600") from exc
    if not 30 <= ttl <= 3600:
        raise ValueError("ttl_seconds must be an integer between 30 and 3600")
    return ttl


def _valid_namespace(value: Any) -> str:
    if not _is_valid_namespace(value):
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
