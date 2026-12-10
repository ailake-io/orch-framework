from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from orch.security import PathJail, SecurityViolationError
from orch.storage import BlackboardStore


class AgentWorkspace:
    """Small, path-jailed file API exposed to direct-API model tool calls."""

    MAX_FILE_BYTES = 128_000
    MAX_LISTED_FILES = 500
    IGNORED_DIRS = {".git", ".orch", ".venv", "node_modules", "__pycache__"}

    def __init__(
        self,
        root: Path,
        agent_id: str,
        store: BlackboardStore,
        enforce_path_jail: bool = True,
        redact_secrets: bool = True,
    ) -> None:
        self.root = root.resolve(strict=True)
        self.agent_id = agent_id
        self.store = store
        self.redact_secrets = redact_secrets
        self.jail = PathJail(self.root, enforce=enforce_path_jail)

    def invoke(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(arguments, dict):
            return {"ok": False, "error": "tool arguments must be an object"}
        try:
            if name == "list_files":
                return {"ok": True, "files": self._list_files()}
            if name == "read_file":
                return self._read_file(arguments.get("path"), arguments.get("start_line"), arguments.get("end_line"))
            if name == "edit_file":
                return self._edit_file(arguments.get("path"), arguments.get("old_text"), arguments.get("new_text"))
            if name == "write_file":
                return self._write_file(arguments.get("path"), arguments.get("content"))
            return {"ok": False, "error": f"Unsupported workspace tool: {name}"}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def _list_files(self) -> list[str]:
        paths: list[str] = []
        for parent, dirs, files in os.walk(self.root, followlinks=False):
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
            if not all(v is None or (isinstance(v, int) and v >= 1) for v in (start_line, end_line)):
                return {"ok": False, "error": "start_line/end_line must be positive integers"}
            lines = content.splitlines(keepends=True)
            content = "".join(lines[(start_line or 1) - 1 : end_line])
        if self.redact_secrets and getattr(self.store, "redactor", None):
            content, _ = self.store.redactor.redact(content)
        return {
            "ok": True, "path": path.relative_to(self.root).as_posix(), "total_lines": total_lines, "content": content,
        }

    def _edit_file(self, raw_path: Any, old_text: Any, new_text: Any) -> dict[str, Any]:
        if not isinstance(old_text, str) or not old_text or not isinstance(new_text, str):
            return {"ok": False, "error": "old_text must be a non-empty string and new_text a string"}
        if not isinstance(raw_path, str) or not raw_path:
            return {"ok": False, "error": "path must be a non-empty string"}
        path = self.jail.resolve_safe(raw_path)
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
        if len(content.encode("utf-8")) > self.MAX_FILE_BYTES:
            return {"ok": False, "error": f"file exceeds {self.MAX_FILE_BYTES} byte write limit"}

        path = self.jail.resolve_safe(raw_path)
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
