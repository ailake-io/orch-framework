from __future__ import annotations

import hmac
import json
import re
import secrets
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import Any, TextIO

from orch import __version__
from orch.ast_compressor import RepoMapExtractor
from orch.security import PathJail, SecurityViolationError
from orch.storage import BlackboardStore

_REDACTED_PLACEHOLDER_RE = re.compile(r"\[REDACTED:[A-Z0-9_]+\]")


class SharedMCPServer:
    """Lightweight JSON-RPC / MCP-compatible local bridge shared by all CLI & API workers."""

    def __init__(
        self,
        store: BlackboardStore,
        repo_root: Path,
        host: str = "127.0.0.1",
        port: int = 8765,
        transport: str = "http",
    ) -> None:
        self.store = store
        self.repo_root = repo_root
        self.host = host
        self.port = port
        self.transport = transport
        self.repo_mapper = RepoMapExtractor()
        self._server: ThreadingHTTPServer | None = None
        self._thread: Thread | None = None
        # Per-agent capability tokens: only the holder of a worktree's token can act as that agent.
        self._tokens: dict[str, str] = {}
        self._tokens_lock = threading.Lock()

    @property
    def url(self) -> str:
        if self.transport == "stdio":
            return "stdio://orch-mcp"
        return f"http://{self.host}:{self.port}/mcp"

    def agent_token(self, agent_id: str) -> str:
        """Return (or issue) the secret capability token bound to ``agent_id``."""
        with self._tokens_lock:
            token = next((t for t, owner in self._tokens.items() if owner == agent_id), None)
            if token is None:
                token = secrets.token_urlsafe(32)
                self._tokens[token] = agent_id
            return token

    def agent_url(self, agent_id: str) -> str:
        """Endpoint URL carrying a secret token bound to ``agent_id``."""
        return f"{self.url}/{self.agent_token(agent_id)}"

    def revoke_agent_token(self, agent_id: str) -> None:
        """Invalidate any active MCP capability tokens for ``agent_id``."""
        with self._tokens_lock:
            stale = [token for token, owner in self._tokens.items() if owner == agent_id]
            for token in stale:
                self._tokens.pop(token, None)

    def agent_for_token(self, token: str) -> str | None:
        if not token:
            return None
        with self._tokens_lock:
            snapshot = list(self._tokens.items())
        for candidate, agent_id in snapshot:
            if hmac.compare_digest(candidate, token):
                return agent_id
        return None

    @staticmethod
    def tool_definitions() -> list[dict[str, Any]]:
        return [
            {
                "name": "acquire_lock",
                "description": "Acquire exclusive edit lease on a file",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "file_path": {"type": "string", "description": "Repository-relative file path"},
                        "intent": {"type": "string", "description": "Short reason for lock"},
                    },
                    "required": ["file_path"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "release_lock",
                "description": "Release edit lease on a file",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "file_path": {"type": "string", "description": "Repository-relative file path"},
                    },
                    "required": ["file_path"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "publish_contract",
                "description": "Share API/type contract with peer models",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "contract_key": {"type": "string"},
                        "summary": {"type": "string"},
                        "schema": {"type": "string"},
                        "provider": {"type": "string"},
                        "model": {"type": "string"},
                    },
                    "required": ["summary"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "get_delta_events",
                "description": "Read unseen peer Blackboard updates",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "last_seen_id": {"type": "integer", "minimum": 0},
                    },
                    "required": [],
                    "additionalProperties": False,
                },
            },
            {
                "name": "get_repo_map",
                "description": "Get compact AST structural map of codebase",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                    },
                    "required": [],
                    "additionalProperties": False,
                },
            },
            {
                "name": "safe_write_file",
                "description": "Write file inside sandboxed worktree with lock",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "file_path": {"type": "string", "description": "Worktree-relative path"},
                        "content": {"type": "string", "description": "Complete UTF-8 file content"},
                    },
                    "required": ["file_path", "content"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "read_peer_artifact",
                "description": "Read a non-sensitive file from a peer agent's worktree (secret-redacted)",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "peer_agent_id": {"type": "string", "description": "Target peer agent id"},
                        "file_path": {"type": "string", "description": "Worktree-relative file path"},
                    },
                    "required": ["peer_agent_id", "file_path"],
                    "additionalProperties": False,
                },
            },
        ]

    def dispatch_tool(self, agent_id: str, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        if tool_name == "acquire_lock":
            ok, msg = self.store.acquire_lock(
                file_path=args["file_path"],
                agent_id=agent_id,
                intent=args.get("intent", "edit"),
            )
            return {"ok": ok, "message": msg}

        if tool_name == "release_lock":
            self.store.release_lock(file_path=args["file_path"], agent_id=agent_id)
            return {"ok": True}

        if tool_name == "publish_contract":
            event_id = self.store.publish_event(
                agent_id=agent_id,
                provider=args.get("provider", "unknown"),
                model=args.get("model", "unknown"),
                event_type="contract_published",
                contract_key=args.get("contract_key"),
                payload={"summary": args.get("summary", ""), "schema": args.get("schema", "")},
            )
            return {"ok": True, "event_id": event_id}

        if tool_name == "get_delta_events":
            events = self.store.get_delta_events(
                last_seen_id=int(args.get("last_seen_id", 0)),
                exclude_agent=agent_id,
            )
            return {"ok": True, "events": events}

        if tool_name == "get_repo_map":
            query = args.get("query", "")
            return {
                "ok": True,
                "repo_map": self.repo_mapper.build_repo_map(
                    self.repo_root, query=query if isinstance(query, str) else ""
                ),
            }

        if tool_name == "safe_write_file":
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", agent_id):
                return {"ok": False, "error": "Invalid agent ID"}
            worktrees_root = (self.repo_root / ".orch" / "worktrees").resolve()
            wt_path = worktrees_root / agent_id
            try:
                wt_path = wt_path.resolve(strict=True)
                wt_path.relative_to(worktrees_root)
            except (OSError, ValueError):
                return {"ok": False, "error": "Agent worktree does not exist or escapes the worktree pool"}
            if not wt_path.is_dir():
                return {"ok": False, "error": "Agent worktree is not a directory"}

            jail = PathJail(wt_path)
            try:
                target = jail.resolve_safe(args["file_path"], for_write=True)
            except SecurityViolationError as exc:
                return {"ok": False, "error": str(exc)}
            except (KeyError, TypeError):
                return {"ok": False, "error": "file_path is required"}

            content = args.get("content")
            if not isinstance(content, str):
                return {"ok": False, "error": "content must be a string"}
            if _REDACTED_PLACEHOLDER_RE.search(content):
                return {"ok": False, "error": "refusing to write redacted secret placeholder into file"}

            relative_path = target.relative_to(wt_path).as_posix()
            ok, msg = self.store.acquire_lock(relative_path, agent_id, "write")
            if not ok:
                return {"ok": False, "error": msg}
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")
            except (KeyError, OSError, TypeError) as exc:
                return {"ok": False, "error": f"Unable to write file: {exc}"}
            finally:
                self.store.release_lock(relative_path, agent_id)
            return {"ok": True, "written": str(target.relative_to(wt_path))}

        if tool_name == "read_peer_artifact":
            peer_id = args.get("peer_agent_id")
            raw_path = args.get("file_path")
            if not isinstance(peer_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", peer_id):
                return {"ok": False, "error": "Invalid peer_agent_id"}
            if not isinstance(raw_path, str) or not raw_path.strip():
                return {"ok": False, "error": "file_path is required"}
            worktrees_root = (self.repo_root / ".orch" / "worktrees").resolve()
            peer_wt = worktrees_root / peer_id
            try:
                peer_wt = peer_wt.resolve(strict=True)
                peer_wt.relative_to(worktrees_root)
            except (OSError, ValueError):
                return {"ok": False, "error": "Peer worktree does not exist or escapes the worktree pool"}
            if not peer_wt.is_dir():
                return {"ok": False, "error": "Peer worktree is not a directory"}
            jail = PathJail(peer_wt)
            try:
                target = jail.resolve_safe(raw_path, for_write=False)
            except SecurityViolationError as exc:
                return {"ok": False, "error": str(exc)}
            if not target.is_file():
                return {"ok": False, "error": "Peer artifact file does not exist"}
            if target.stat().st_size > 128_000:
                return {"ok": False, "error": "Peer artifact exceeds 128000 byte read limit"}
            try:
                content = target.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                return {"ok": False, "error": "Peer artifact is not readable UTF-8 text"}
            redactor = getattr(self.store, "redactor", None)
            if redactor is not None:
                content, _ = redactor.redact(content)
            return {
                "ok": True,
                "peer_agent_id": peer_id,
                "path": target.relative_to(peer_wt).as_posix(),
                "content": content,
            }

        return {"ok": False, "error": f"Unknown tool: {tool_name}"}

    def handle_rpc_request(self, agent_id: str, body: dict[str, Any]) -> dict[str, Any] | None:
        """Process one JSON-RPC 2.0 MCP message; returns None for notifications."""
        method = body.get("method", "")

        if method == "initialize":
            result: dict[str, Any] = {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "orch-mcp", "version": __version__},
            }
        elif method == "notifications/initialized":
            return None
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": self.tool_definitions()}
        elif method == "tools/call":
            params = body.get("params", {})
            if not isinstance(params, dict) or not isinstance(params.get("arguments", {}), dict):
                tool_result: dict[str, Any] = {
                    "ok": False,
                    "error": "Tool parameters and arguments must be objects",
                }
            else:
                try:
                    tool_result = self.dispatch_tool(
                        agent_id,
                        params.get("name", ""),
                        params.get("arguments", {}),
                    )
                except (KeyError, TypeError, ValueError) as exc:
                    tool_result = {"ok": False, "error": f"Invalid tool arguments: {exc}"}
            # Include both standard MCP content/isError and structured fields for backward compatibility.
            result = {
                **tool_result,
                "content": [{"type": "text", "text": json.dumps(tool_result, ensure_ascii=False)}],
                "isError": not bool(tool_result.get("ok", True)),
            }
        else:
            result = {"status": "orch-mcp-ready"}

        return {"jsonrpc": "2.0", "id": body.get("id", 1), "result": result}

    def serve_stdio(
        self,
        agent_id: str,
        input_stream: TextIO | None = None,
        output_stream: TextIO | None = None,
    ) -> None:
        """Serve newline-delimited JSON-RPC 2.0 MCP messages over stdio for ``agent_id``."""
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", agent_id):
            raise ValueError(f"Invalid agent ID for MCP stdio transport: {agent_id!r}")
        reader = input_stream if input_stream is not None else sys.stdin
        writer = output_stream if output_stream is not None else sys.stdout
        for raw_line in reader:
            line = raw_line.strip()
            if not line:
                continue
            if len(line.encode("utf-8")) > 1_048_576:
                error_resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32600, "message": "Request too large"},
                }
                writer.write(json.dumps(error_resp, ensure_ascii=False) + "\n")
                writer.flush()
                continue
            try:
                body = json.loads(line)
                if not isinstance(body, dict):
                    raise ValueError("JSON-RPC request must be an object")
            except (ValueError, json.JSONDecodeError):
                error_resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": "Parse error"},
                }
                writer.write(json.dumps(error_resp, ensure_ascii=False) + "\n")
                writer.flush()
                continue
            response = self.handle_rpc_request(agent_id, body)
            if response is not None:
                writer.write(json.dumps(response, ensure_ascii=False) + "\n")
                writer.flush()

    def start_background(self) -> None:
        if self.transport == "stdio":
            return
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _reject(self, status: int, message: str) -> None:
                self.send_error(status, message)

            def do_POST(self) -> None:
                # Block browser CSRF / DNS rebinding: loopback Host only, JSON only, no cross-site Origin.
                host_header = self.headers.get("Host", "").lower()
                hostname = host_header.split("]", 1)[0] + "]" if host_header.startswith("[") else host_header.rsplit(":", 1)[0]
                if hostname not in {"127.0.0.1", "localhost", "[::1]", parent.host.lower()}:
                    self._reject(403, "Forbidden host")
                    return
                if self.headers.get("Origin"):
                    self._reject(403, "Cross-origin requests are not allowed")
                    return
                if self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower() != "application/json":
                    self._reject(415, "Content-Type must be application/json")
                    return
                token: str | None = None
                auth_header = self.headers.get("Authorization", "")
                if self.path == "/mcp" and auth_header:
                    scheme, _, bearer = auth_header.partition(" ")
                    if scheme.lower() == "bearer" and bearer:
                        token = bearer.strip()
                elif self.path.startswith("/mcp/"):
                    token = self.path[len("/mcp/"):]
                agent_id = parent.agent_for_token(token) if token else None
                if agent_id is None:
                    self._reject(401, "Missing or invalid agent token")
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if length < 0 or length > 1_048_576:
                        self.send_error(413, "Request body too large")
                        return
                    raw = self.rfile.read(length).decode("utf-8") if length else "{}"
                    body = json.loads(raw)
                    if not isinstance(body, dict):
                        raise ValueError("JSON-RPC request must be an object")
                except (ValueError, UnicodeDecodeError):
                    self.send_error(400, "Malformed JSON request")
                    return
                rpc_resp = parent.handle_rpc_request(agent_id, body)
                if rpc_resp is None:
                    self.send_response(204)
                    self.end_headers()
                    return

                resp = json.dumps(rpc_resp, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        self._server = ThreadingHTTPServer((self.host, self.port), Handler)
        # Port 0 lets short-lived workspace task engines run MCP side by side
        # without racing for the repository's normal fixed MCP port.
        self.port = int(self._server.server_address[1])
        self._thread = Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._server:
            self._server.shutdown()
            self._server.server_close()
