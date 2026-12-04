from __future__ import annotations

import json
from pathlib import Path

import pytest

from orch.api_workspace import AgentWorkspace
from orch.security import PathJail, SecretRedactor, SecurityViolationError
from orch.storage import BlackboardStore


def test_path_jail_rejects_escape_and_credentials(tmp_path: Path) -> None:
    root = tmp_path / "worktree"
    root.mkdir()
    jail = PathJail(root)

    with pytest.raises(SecurityViolationError, match="Path escape"):
        jail.resolve_safe("../outside.txt")
    with pytest.raises(SecurityViolationError, match="sensitive"):
        jail.resolve_safe(".env.staging")
    with pytest.raises(SecurityViolationError, match="metadata"):
        jail.resolve_safe(".git/config")


def test_path_jail_rejects_symlink_escape(tmp_path: Path) -> None:
    root = tmp_path / "worktree"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("secret", encoding="utf-8")
    link = root / "linked"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"Symlinks are unavailable: {exc}")

    with pytest.raises(SecurityViolationError, match="Path escape"):
        PathJail(root).resolve_safe("linked/secret.txt")


def test_redactor_preserves_json_while_masking_secret() -> None:
    value = '{"api_key":"sk-example-secret-value-123456"}'
    cleaned, count = SecretRedactor().redact(value)

    assert count >= 1
    parsed = json.loads(cleaned)
    assert parsed["api_key"].startswith("[REDACTED:")


def test_api_workspace_locks_writes_and_blocks_credentials(tmp_path: Path) -> None:
    root = tmp_path / "worktree"
    root.mkdir()
    store = BlackboardStore(tmp_path / ".orch" / "state.db")
    workspace = AgentWorkspace(root, "worker-a", store)

    result = workspace.invoke("write_file", {"path": "src/main.py", "content": "print('ok')\n"})
    assert result == {"ok": True, "path": "src/main.py"}
    assert (root / "src/main.py").read_text(encoding="utf-8") == "print('ok')\n"
    assert store.acquire_lock("src/main.py", "other-worker", "edit")[0] is True
    locked = workspace.invoke("write_file", {"path": "src/main.py", "content": "print('changed')\n"})
    assert locked["ok"] is False
    assert "locked" in locked["error"].lower()
    store.release_lock("src/main.py", "other-worker")

    blocked = workspace.invoke("write_file", {"path": ".env", "content": "TOKEN=value"})
    assert blocked["ok"] is False
    assert "sensitive" in blocked["error"]

    escaped = workspace.invoke("write_file", {"path": "../../outside", "content": "x"})
    assert escaped["ok"] is False
    assert "Path escape" in escaped["error"]


def test_lock_lease_is_shared_and_can_only_be_renewed_by_owner(tmp_path: Path) -> None:
    db_path = tmp_path / ".orch" / "state.db"
    first = BlackboardStore(db_path)
    second = BlackboardStore(db_path)

    assert first.acquire_lock("worktree:backend", "session-a:backend", "turn")[0]
    acquired, message = second.acquire_lock("worktree:backend", "session-b:backend", "turn")
    assert not acquired
    assert "session-a" in message
    assert not second.renew_lock("worktree:backend", "session-b:backend")
    assert first.renew_lock("worktree:backend", "session-a:backend")
    first.release_lock("worktree:backend", "session-a:backend")
    assert second.acquire_lock("worktree:backend", "session-b:backend", "turn")[0]

