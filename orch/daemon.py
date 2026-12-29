from __future__ import annotations

import asyncio
import json
import logging
import os
import socket
import threading
from pathlib import Path
from typing import Any

from orch import __version__
from orch.config import load_config
from orch.router import OrchestratorEngine

logger = logging.getLogger(__name__)


def default_daemon_socket() -> Path:
    runtime_dir = os.getenv("XDG_RUNTIME_DIR", "").strip()
    if runtime_dir:
        base = Path(runtime_dir).expanduser() / "orch-framework"
    else:
        state_home = Path(os.getenv("XDG_STATE_HOME", Path.home() / ".local" / "state")).expanduser()
        base = state_home / "orch-framework"
    return base / "daemon.sock"


class _ManagedSession:
    def __init__(self, engine: OrchestratorEngine) -> None:
        self.engine = engine
        self.dispatch_running = False
        self.last_failures: list[str] = []
        self.lock = threading.Lock()

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            running = self.dispatch_running
            failures = list(self.last_failures)
        return {
            "session_id": self.engine.session_id,
            "repo_root": str(self.engine.repo_root),
            "dispatch_running": running,
            "last_failures": failures,
            "final_branch": self.engine.final_branch,
            "planner_cost_usd": self.engine.planner_cost_usd,
            "total_cost_usd": self.engine.total_cost_usd(),
            "agents": [
                {
                    "agent_id": n.agent_id,
                    "role": n.role,
                    "provider": n.provider,
                    "model": n.model,
                    "branch": n.branch,
                    "status": n.status,
                    "cost_usd": n.cost_usd,
                    "last_summary": n.last_summary,
                    "last_error": n.last_error,
                }
                for n in self.engine.agents.values()
            ],
        }


class OrchDaemonServer:
    """Attachable multi-session control-plane daemon over a private Unix domain socket."""

    def __init__(self, socket_path: Path | None = None, *, engine_factory: Any | None = None) -> None:
        self.socket_path = (socket_path or default_daemon_socket()).expanduser().resolve()
        self._engine_factory = engine_factory
        self._sessions: dict[str, _ManagedSession] = {}
        self._sessions_lock = threading.Lock()
        self._loop = asyncio.new_event_loop()
        self._loop_thread: threading.Thread | None = None
        self._server_sock: socket.socket | None = None
        self._accept_thread: threading.Thread | None = None
        self._stop_event = threading.Event()

    def _create_engine(self, repo_root: Path) -> OrchestratorEngine:
        if self._engine_factory is not None:
            return self._engine_factory(repo_root)
        cfg = load_config(repo_root)
        # Use ephemeral MCP port per session when HTTP so concurrent sessions never collide.
        if cfg.deployment.mcp_transport == "http":
            cfg.deployment.mcp_port = 0
        return OrchestratorEngine(repo_root=repo_root, config=cfg)

    def _run_coro(self, coro: Any, timeout: float = 300.0) -> Any:
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout=timeout)

    def handle_command(self, request: dict[str, Any]) -> dict[str, Any]:
        action = request.get("action")
        params = request.get("params") if isinstance(request.get("params"), dict) else {}

        if action == "ping":
            with self._sessions_lock:
                count = len(self._sessions)
            return {"ok": True, "version": __version__, "sessions": count}

        if action == "create_session":
            raw_repo = params.get("repo_root")
            if not isinstance(raw_repo, str) or not raw_repo.strip():
                return {"ok": False, "error": "repo_root is required"}
            repo_root = Path(raw_repo).expanduser().resolve()
            if not repo_root.is_dir():
                return {"ok": False, "error": f"repo_root does not exist: {repo_root}"}
            try:
                engine = self._create_engine(repo_root)
                engine.start_services()
            except Exception as exc:
                return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            managed = _ManagedSession(engine)
            with self._sessions_lock:
                self._sessions[engine.session_id] = managed
            return {"ok": True, "session": managed.snapshot()}

        if action == "list_sessions":
            with self._sessions_lock:
                sessions = [m.snapshot() for m in self._sessions.values()]
            return {"ok": True, "sessions": sessions}

        session_id = params.get("session_id")
        if not isinstance(session_id, str) or not session_id:
            return {"ok": False, "error": "session_id is required"}
        with self._sessions_lock:
            managed = self._sessions.get(session_id)
        if managed is None:
            return {"ok": False, "error": f"Unknown session '{session_id}'"}

        if action == "get_session":
            return {"ok": True, "session": managed.snapshot()}

        if action == "dispatch_task":
            prompt = params.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                return {"ok": False, "error": "prompt must be a non-empty string"}
            roles = params.get("roles")
            if roles is not None and (not isinstance(roles, list) or not all(isinstance(r, str) for r in roles)):
                return {"ok": False, "error": "roles must be a list of strings"}
            parallel = bool(params.get("parallel", managed.engine.config.routing_policy.parallel))
            with managed.lock:
                if managed.dispatch_running:
                    return {"ok": False, "error": "Session already has a running task dispatch"}
                managed.dispatch_running = True
                managed.last_failures = []

            async def _run() -> None:
                try:
                    failures = await managed.engine.dispatch_prompt(prompt.strip(), roles=roles, parallel=parallel)
                    with managed.lock:
                        managed.last_failures = failures
                except Exception as exc:
                    logger.exception("Daemon task dispatch failed for session %s", session_id)
                    with managed.lock:
                        managed.last_failures = [f"dispatch: {type(exc).__name__}: {exc}"]
                finally:
                    with managed.lock:
                        managed.dispatch_running = False

            asyncio.run_coroutine_threadsafe(_run(), self._loop)
            return {"ok": True, "session_id": session_id, "parallel": parallel}

        if action in {"cancel_agent", "merge_agent", "sync_agent"}:
            agent_id = params.get("agent_id")
            if not isinstance(agent_id, str) or agent_id not in managed.engine.agents:
                return {"ok": False, "error": f"Unknown agent '{agent_id}'"}
            if action == "cancel_agent":
                cancelled = managed.engine.cancel_agent(agent_id)
                return {"ok": cancelled, "message": "Cancellation requested" if cancelled else "Agent is not active"}
            if action == "merge_agent":
                ok, msg = self._run_coro(managed.engine.merge_agent_branch(agent_id))
                return {"ok": ok, "message": msg}
            res = self._run_coro(managed.engine.sync_peer_worktrees(agent_ids=[agent_id]))
            ok, msg = res.get(agent_id, (False, "Agent not synced"))
            return {"ok": ok, "message": msg}

        if action == "close_session":
            with self._sessions_lock:
                removed = self._sessions.pop(session_id, None)
            if removed is not None:
                removed.engine.stop_services()
            return {"ok": True, "closed": session_id}

        return {"ok": False, "error": f"Unknown daemon action: {action!r}"}

    def _serve_client(self, conn: socket.socket) -> None:
        try:
            conn.settimeout(30.0)
            with conn.makefile("rwb") as stream:
                raw = stream.readline(1_048_576)
                if not raw:
                    return
                try:
                    req = json.loads(raw.decode("utf-8"))
                    if not isinstance(req, dict):
                        raise ValueError("request must be a JSON object")
                except (ValueError, UnicodeDecodeError):
                    resp = {"ok": False, "error": "Malformed JSON request"}
                else:
                    resp = self.handle_command(req)
                stream.write((json.dumps(resp, ensure_ascii=False) + "\n").encode())
                stream.flush()
        except OSError:
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def start_background(self) -> None:
        self.socket_path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        if self.socket_path.exists():
            self.socket_path.unlink()
        self._loop_thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._loop_thread.start()

        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(self.socket_path))
        os.chmod(self.socket_path, 0o600)
        srv.listen(32)
        srv.settimeout(0.25)
        self._server_sock = srv

        def _accept_loop() -> None:
            while not self._stop_event.is_set():
                try:
                    conn, _ = srv.accept()
                except TimeoutError:
                    continue
                except OSError:
                    break
                threading.Thread(target=self._serve_client, args=(conn,), daemon=True).start()

        self._accept_thread = threading.Thread(target=_accept_loop, daemon=True)
        self._accept_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._server_sock is not None:
            try:
                self._server_sock.close()
            except OSError:
                pass
            self._server_sock = None
        if self._accept_thread is not None:
            self._accept_thread.join(timeout=3)
            self._accept_thread = None
        with self._sessions_lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()
        for managed in sessions:
            managed.engine.stop_services()
        if self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._loop_thread is not None:
            self._loop_thread.join(timeout=5)
            self._loop_thread = None
        if not self._loop.is_closed():
            self._loop.close()
        if self.socket_path.exists():
            try:
                self.socket_path.unlink()
            except OSError:
                pass


def daemon_request(
    action: str,
    params: dict[str, Any] | None = None,
    *,
    socket_path: Path | None = None,
    timeout: float = 30.0,
) -> dict[str, Any]:
    path = (socket_path or default_daemon_socket()).expanduser().resolve()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(timeout)
        client.connect(str(path))
        payload = (json.dumps({"action": action, "params": params or {}}, ensure_ascii=False) + "\n").encode()
        client.sendall(payload)
        chunks: list[bytes] = []
        while True:
            data = client.recv(65536)
            if not data:
                break
            chunks.append(data)
            if b"\n" in data:
                break
    raw = b"".join(chunks).decode("utf-8").strip()
    return json.loads(raw) if raw else {"ok": False, "error": "Empty response from daemon"}


def run_daemon_foreground(socket_path: Path | None = None) -> None:
    server = OrchDaemonServer(socket_path=socket_path)
    server.start_background()
    print(f"orch daemon listening on {server.socket_path} (mode 0600)")
    print("Pressione Ctrl+C para encerrar.")
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        print("\nDaemon encerrado.")
    finally:
        server.stop()
