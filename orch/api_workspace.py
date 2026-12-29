from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Any

from orch.security import PathJail, SecurityViolationError, sanitized_process_environment
from orch.storage import BlackboardStore

_REDACTED_PLACEHOLDER_RE = re.compile(r"\[REDACTED:[A-Z0-9_]+\]")


class AgentWorkspace:
    """Small, path-jailed file API exposed to direct-API model tool calls."""

    MAX_FILE_BYTES = 128_000
    MAX_LISTED_FILES = 500
    MAX_SEARCH_RESULTS = 100
    MAX_DIFF_CHARS = 16_000
    IGNORED_DIRS = {".git", ".orch", ".venv", "venv", "node_modules", "__pycache__", "target", ".next", "dist", "build"}
    READ_ONLY_TOOLS = frozenset({
        "list_files",
        "read_file",
        "search_code",
        "git_diff",
        "get_delta_events",
        "read_peer_artifact",
    })

    def __init__(
        self,
        root: Path,
        agent_id: str,
        store: BlackboardStore,
        enforce_path_jail: bool = True,
        redact_secrets: bool = True,
        allowed_write_prefixes: list[str] | None = None,
        repo_root: Path | None = None,
    ) -> None:
        self.root = root.resolve(strict=True)
        self.agent_id = agent_id
        self.store = store
        self.redact_secrets = redact_secrets
        if repo_root is not None:
            self.repo_root: Path | None = repo_root.resolve()
        elif self.root.parent.name == "worktrees" and self.root.parent.parent.name == ".orch":
            self.repo_root = self.root.parent.parent.parent.resolve()
        else:
            self.repo_root = None
        self.jail = PathJail(
            self.root,
            enforce=enforce_path_jail,
            allowed_write_prefixes=allowed_write_prefixes,
        )

    def invoke(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(arguments, dict):
            return {"ok": False, "error": "tool arguments must be an object"}
        try:
            if name == "list_files":
                return {"ok": True, "files": self._list_files()}
            if name == "read_file":
                return self._read_file(arguments.get("path"), arguments.get("start_line"), arguments.get("end_line"))
            if name == "search_code":
                return self._search_code(
                    arguments.get("query"),
                    arguments.get("path"),
                    arguments.get("max_results", 50),
                )
            if name == "edit_file":
                return self._edit_file(arguments.get("path"), arguments.get("old_text"), arguments.get("new_text"))
            if name == "write_file":
                return self._write_file(arguments.get("path"), arguments.get("content"))
            if name == "delete_file":
                return self._delete_file(arguments.get("path"))
            if name == "git_diff":
                return self._git_diff(arguments.get("path"))
            if name == "publish_contract":
                return self._publish_contract(
                    arguments.get("contract_key"),
                    arguments.get("summary"),
                    arguments.get("schema", ""),
                )
            if name == "get_delta_events":
                return self._get_delta_events(arguments.get("last_seen_id", 0))
            if name == "read_peer_artifact":
                return self._read_peer_artifact(
                    arguments.get("peer_agent_id"),
                    arguments.get("file_path"),
                )
            return {"ok": False, "error": f"Unsupported workspace tool: {name}"}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def _redact(self, text: str) -> str:
        if self.redact_secrets and getattr(self.store, "redactor", None):
            return self.store.redactor.redact(text)[0]
        return text

    def _list_files(self, base: Path | None = None) -> list[str]:
        search_root = base or self.root
        paths: list[str] = []
        for parent, dirs, files in os.walk(search_root, followlinks=False):
            dirs[:] = sorted(
                name
                for name in dirs
                if name.lower() not in self.IGNORED_DIRS and not (Path(parent) / name).is_symlink()
            )
            for name in sorted(files):
                path = Path(parent) / name
                if path.is_symlink():
                    continue
                relative = path.relative_to(self.root)
                try:
                    self.jail.resolve_safe(relative)
                except SecurityViolationError:
                    continue
                paths.append(relative.as_posix())
                if len(paths) >= self.MAX_LISTED_FILES:
                    return paths
        return paths

    def _search_code(self, query: Any, raw_path: Any = None, max_results: Any = 50) -> dict[str, Any]:
        if not isinstance(query, str) or not query.strip():
            return {"ok": False, "error": "query must be a non-empty string"}
        if isinstance(max_results, bool) or not isinstance(max_results, int) or max_results < 1:
            return {"ok": False, "error": "max_results must be a positive integer"}
        limit = min(max_results, self.MAX_SEARCH_RESULTS)
        try:
            pattern = re.compile(query, re.IGNORECASE)
        except re.error:
            pattern = re.compile(re.escape(query), re.IGNORECASE)

        files: list[str]
        if raw_path is not None:
            if not isinstance(raw_path, str) or not raw_path.strip():
                return {"ok": False, "error": "path must be a non-empty string"}
            target = self.jail.resolve_safe(raw_path)
            if target.is_file():
                files = [target.relative_to(self.root).as_posix()]
            elif target.is_dir():
                files = self._list_files(base=target)
            else:
                return {"ok": False, "error": "path does not exist"}
        else:
            files = self._list_files()

        matches: list[dict[str, Any]] = []
        truncated = False
        for rel in files:
            path = self.root / rel
            try:
                if path.stat().st_size > self.MAX_FILE_BYTES:
                    continue
                content = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            for line_no, line in enumerate(content.splitlines(), start=1):
                if pattern.search(line):
                    matches.append({"path": rel, "line": line_no, "text": self._redact(line[:300])})
                    if len(matches) >= limit:
                        truncated = True
                        break
            if truncated:
                break
        return {"ok": True, "matches": matches, "truncated": truncated}

    def _read_file(self, raw_path: Any, start_line: Any = None, end_line: Any = None) -> dict[str, Any]:
        if not isinstance(raw_path, str) or not raw_path:
            return {"ok": False, "error": "path must be a non-empty string"}
        path = self.jail.resolve_safe(raw_path)
        if not path.is_file():
            return {"ok": False, "error": "file does not exist"}
        if path.stat().st_size > self.MAX_FILE_BYTES:
            return {"ok": False, "error": f"file exceeds {self.MAX_FILE_BYTES} byte read limit"}
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return {"ok": False, "error": "file is not UTF-8 text"}
        total_lines = content.count("\n") + (0 if content.endswith("\n") or not content else 1)
        if start_line is not None or end_line is not None:
            if not all(v is None or (isinstance(v, int) and not isinstance(v, bool) and v >= 1) for v in (start_line, end_line)):
                return {"ok": False, "error": "start_line/end_line must be positive integers"}
            lines = content.splitlines(keepends=True)
            content = "".join(lines[(start_line or 1) - 1 : end_line])
        content = self._redact(content)
        return {
            "ok": True, "path": path.relative_to(self.root).as_posix(), "total_lines": total_lines, "content": content,
        }

    def _edit_file(self, raw_path: Any, old_text: Any, new_text: Any) -> dict[str, Any]:
        if not isinstance(old_text, str) or not old_text or not isinstance(new_text, str):
            return {"ok": False, "error": "old_text must be a non-empty string and new_text a string"}
        if not isinstance(raw_path, str) or not raw_path:
            return {"ok": False, "error": "path must be a non-empty string"}
        if _REDACTED_PLACEHOLDER_RE.search(new_text):
            return {"ok": False, "error": "refusing to write redacted secret placeholder into file"}
        path = self.jail.resolve_safe(raw_path, for_write=True)
        if not path.is_file():
            return {"ok": False, "error": "file does not exist"}
        if path.stat().st_size > self.MAX_FILE_BYTES:
            return {"ok": False, "error": f"file exceeds {self.MAX_FILE_BYTES} byte limit"}
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return {"ok": False, "error": "file is not UTF-8 text"}
        count = content.count(old_text)
        if count != 1:
            return {"ok": False, "error": f"old_text must occur exactly once (found {count}); include more context"}
        return self._write_file(raw_path, content.replace(old_text, new_text, 1))

    def _write_file(self, raw_path: Any, content: Any) -> dict[str, Any]:
        if not isinstance(raw_path, str) or not raw_path:
            return {"ok": False, "error": "path must be a non-empty string"}
        if not isinstance(content, str):
            return {"ok": False, "error": "content must be a string"}
        if _REDACTED_PLACEHOLDER_RE.search(content):
            return {"ok": False, "error": "refusing to write redacted secret placeholder into file"}
        if len(content.encode("utf-8")) > self.MAX_FILE_BYTES:
            return {"ok": False, "error": f"file exceeds {self.MAX_FILE_BYTES} byte write limit"}

        path = self.jail.resolve_safe(raw_path, for_write=True)
        relative = path.relative_to(self.root).as_posix()
        acquired, message = self.store.acquire_lock(relative, self.agent_id, "api_write", ttl_seconds=300)
        if not acquired:
            return {"ok": False, "error": message}
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        finally:
            self.store.release_lock(relative, self.agent_id)
        return {"ok": True, "path": relative}

    def _delete_file(self, raw_path: Any) -> dict[str, Any]:
        if not isinstance(raw_path, str) or not raw_path:
            return {"ok": False, "error": "path must be a non-empty string"}
        path = self.jail.resolve_safe(raw_path, for_write=True)
        if not path.is_file():
            return {"ok": False, "error": "file does not exist"}
        relative = path.relative_to(self.root).as_posix()
        acquired, message = self.store.acquire_lock(relative, self.agent_id, "api_delete", ttl_seconds=300)
        if not acquired:
            return {"ok": False, "error": message}
        try:
            path.unlink()
        finally:
            self.store.release_lock(relative, self.agent_id)
        return {"ok": True, "path": relative, "deleted": True}

    def _git_diff(self, raw_path: Any = None) -> dict[str, Any]:
        extra_paths: list[str] = []
        if raw_path is not None:
            if not isinstance(raw_path, str) or not raw_path.strip():
                return {"ok": False, "error": "path must be a non-empty string"}
            target = self.jail.resolve_safe(raw_path)
            extra_paths = [target.relative_to(self.root).as_posix()]
        env = sanitized_process_environment()
        status_proc = subprocess.run(
            ["git", "status", "--short", "--", *extra_paths] if extra_paths else ["git", "status", "--short"],
            cwd=self.root,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if status_proc.returncode != 0:
            return {"ok": False, "error": status_proc.stderr.strip() or "git status failed"}
        diff_args = ["git", "diff", "--", *extra_paths] if extra_paths else ["git", "diff"]
        diff_proc = subprocess.run(
            diff_args, cwd=self.root, env=env, capture_output=True, text=True, check=False
        )
        diff_text = diff_proc.stdout
        truncated = len(diff_text) > self.MAX_DIFF_CHARS
        if truncated:
            diff_text = diff_text[: self.MAX_DIFF_CHARS] + "\n... [diff truncated]"
        return {
            "ok": True,
            "status": self._redact(status_proc.stdout.strip()),
            "diff": self._redact(diff_text),
            "truncated": truncated,
        }

    def _publish_contract(self, contract_key: Any, summary: Any, schema: Any = "") -> dict[str, Any]:
        if not isinstance(summary, str) or not summary.strip():
            return {"ok": False, "error": "summary must be a non-empty string"}
        key = str(contract_key).strip()[:128] if isinstance(contract_key, str) and contract_key.strip() else None
        event_id = self.store.publish_event(
            agent_id=self.agent_id,
            provider="api",
            model="workspace_tool",
            event_type="contract_published",
            contract_key=key,
            payload={"summary": summary.strip()[:2000], "schema": str(schema or "")[:4000]},
        )
        return {"ok": True, "event_id": event_id}

    def _get_delta_events(self, last_seen_id: Any = 0) -> dict[str, Any]:
        if isinstance(last_seen_id, bool) or not isinstance(last_seen_id, int) or last_seen_id < 0:
            return {"ok": False, "error": "last_seen_id must be a non-negative integer"}
        events = self.store.get_delta_events(last_seen_id=last_seen_id, exclude_agent=self.agent_id)
        return {"ok": True, "events": events[-50:]}

    def _read_peer_artifact(self, peer_agent_id: Any, raw_path: Any) -> dict[str, Any]:
        if not isinstance(peer_agent_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", peer_agent_id):
            return {"ok": False, "error": "Invalid peer_agent_id"}
        if not isinstance(raw_path, str) or not raw_path.strip():
            return {"ok": False, "error": "file_path is required"}
        if self.repo_root is None:
            return {"ok": False, "error": "Peer worktree lookup is unavailable outside a repository worktree pool"}
        worktrees_root = (self.repo_root / ".orch" / "worktrees").resolve()
        peer_wt = worktrees_root / peer_agent_id
        try:
            peer_wt = peer_wt.resolve(strict=True)
            peer_wt.relative_to(worktrees_root)
        except (OSError, ValueError):
            return {"ok": False, "error": "Peer worktree does not exist or escapes the worktree pool"}
        if not peer_wt.is_dir():
            return {"ok": False, "error": "Peer worktree is not a directory"}
        peer_jail = PathJail(peer_wt, enforce=self.jail.enforce)
        target = peer_jail.resolve_safe(raw_path, for_write=False)
        if not target.is_file():
            return {"ok": False, "error": "Peer artifact file does not exist"}
        if target.stat().st_size > self.MAX_FILE_BYTES:
            return {"ok": False, "error": f"file exceeds {self.MAX_FILE_BYTES} byte read limit"}
        try:
            content = target.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return {"ok": False, "error": "file is not UTF-8 text"}
        return {
            "ok": True,
            "peer_agent_id": peer_agent_id,
            "path": target.relative_to(peer_wt).as_posix(),
            "content": self._redact(content),
        }
