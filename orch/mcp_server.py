from __future__ import annotations

import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import Any

from orch.ast_compressor import RepoMapExtractor
from orch.security import PathJail, SecurityViolationError
from orch.storage import BlackboardStore


class SharedMCPServer:
    """Lightweight JSON-RPC / MCP-compatible local bridge shared by all CLI & API workers."""

    def __init__(self, store: BlackboardStore, repo_root: Path, host: str = "127.0.0.1", port: int = 8765) -> None:
        self.store = store
        self.repo_root = repo_root
        self.host = host
        self.port = port
        self.repo_mapper = RepoMapExtractor()
        self._server: ThreadingHTTPServer | None = None
        self._thread: Thread | None = None

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/mcp"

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
            return {"ok": True, "repo_map": self.repo_mapper.build_repo_map(self.repo_root)}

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
                target = jail.resolve_safe(args["file_path"])
            except SecurityViolationError as exc:
                return {"ok": False, "error": str(exc)}
            except (KeyError, TypeError):
                return {"ok": False, "error": "file_path is required"}

            relative_path = target.relative_to(wt_path).as_posix()
            ok, msg = self.store.acquire_lock(relative_path, agent_id, "write")
            if not ok:
                return {"ok": False, "error": msg}
            try:
                content = args["content"]
                if not isinstance(content, str):
                    return {"ok": False, "error": "content must be a string"}
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")
            except (KeyError, OSError, TypeError) as exc:
                return {"ok": False, "error": f"Unable to write file: {exc}"}
            finally:
                self.store.release_lock(relative_path, agent_id)
            return {"ok": True, "written": str(target.relative_to(wt_path))}

        return {"ok": False, "error": f"Unknown tool: {tool_name}"}

    def start_background(self) -> None:
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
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
                agent_id = self.headers.get("X-Agent-ID", body.get("agent_id", "unknown"))
                method = body.get("method", "")

                if method == "tools/list":
                    result = {
                        "tools": [
                            {"name": "acquire_lock", "description": "Acquire exclusive edit lease on a file"},
                            {"name": "release_lock", "description": "Release edit lease on a file"},
                            {"name": "publish_contract", "description": "Share API/type contract with peer models"},
                            {"name": "get_delta_events", "description": "Read unseen peer Blackboard updates"},
                            {"name": "get_repo_map", "description": "Get compact AST structural map of codebase"},
                            {"name": "safe_write_file", "description": "Write file inside sandboxed worktree with lock"},
                        ]
                    }
                elif method == "tools/call":
                    params = body.get("params", {})
                    if not isinstance(params, dict) or not isinstance(params.get("arguments", {}), dict):
                        result = {"ok": False, "error": "Tool parameters and arguments must be objects"}
                    else:
                        try:
                            result = parent.dispatch_tool(
                                agent_id,
                                params.get("name", ""),
                                params.get("arguments", {}),
                            )
                        except (KeyError, TypeError, ValueError) as exc:
                            result = {"ok": False, "error": f"Invalid tool arguments: {exc}"}
                else:
                    result = {"status": "orch-mcp-ready"}

                resp = json.dumps({"jsonrpc": "2.0", "id": body.get("id", 1), "result": result}).encode("utf-8")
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
