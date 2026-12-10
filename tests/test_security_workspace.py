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



def test_mcp_http_requires_agent_token_and_json(tmp_path):
    import json as _json
    import urllib.error
    import urllib.request

    from orch.mcp_server import SharedMCPServer
    from orch.storage import BlackboardStore

    server = SharedMCPServer(BlackboardStore(tmp_path / "s.db"), tmp_path, port=0)
    server.start_background()
    try:
        body = _json.dumps({"method": "tools/call", "params": {"name": "get_delta_events", "arguments": {}}}).encode()

        def post(url, content_type="application/json", origin=None):
            req = urllib.request.Request(url, data=body, method="POST", headers={"Content-Type": content_type})
            if origin:
                req.add_header("Origin", origin)
            try:
                with urllib.request.urlopen(req) as resp:
                    return resp.status
            except urllib.error.HTTPError as exc:
                return exc.code

        good = server.agent_url("a1")
        assert post(good) == 200
        assert post(server.url) == 401
        assert post(server.url + "/forged") == 401
        assert post(good, content_type="text/plain") == 415
        assert post(good, origin="https://evil.example") == 403
        assert server.agent_url("a1") == good
        assert server.agent_url("a2") != good
    finally:
        server.stop()


def test_repo_map_skips_vendor_dirs_secret_files_and_redacts(tmp_path):
    from orch.ast_compressor import RepoMapExtractor

    (tmp_path / "node_modules" / "pkg").mkdir(parents=True)
    (tmp_path / "node_modules" / "pkg" / "index.js").write_text("function vendored() {}\n")
    (tmp_path / ".env.local.py").write_text("def leak(): pass\n")
    (tmp_path / "big.py").write_text("def huge(): pass\n" + "#" * 300_000)
    (tmp_path / "app.js").write_text(
        'function connect(key = "sk-ant-' + "a" * 30 + '") { return key }\n'
    )
    repo_map = RepoMapExtractor().build_repo_map(tmp_path)
    assert "app.js" in repo_map and "REDACTED" in repo_map
    assert "vendored" not in repo_map and "leak" not in repo_map and "huge" not in repo_map


def test_api_workspace_edit_file_and_line_range_read(tmp_path: Path) -> None:
    from orch.api_workspace import AgentWorkspace
    from orch.storage import BlackboardStore

    (tmp_path / "wt").mkdir()
    (tmp_path / "wt" / "a.py").write_text("one\ntwo\nthree\n", encoding="utf-8")
    ws = AgentWorkspace(tmp_path / "wt", "agent", BlackboardStore(tmp_path / "s.db"))
    part = ws.invoke("read_file", {"path": "a.py", "start_line": 2, "end_line": 2})
    assert part["content"] == "two\n" and part["total_lines"] == 3
    assert ws.invoke("edit_file", {"path": "a.py", "old_text": "two", "new_text": "2"})["ok"]
    assert (tmp_path / "wt" / "a.py").read_text(encoding="utf-8") == "one\n2\nthree\n"
    missing = ws.invoke("edit_file", {"path": "a.py", "old_text": "zzz", "new_text": "x"})
    assert not missing["ok"] and "found 0" in missing["error"]


def test_repo_map_ranks_files_by_goal_and_caps_size(tmp_path):
    from orch.ast_compressor import RepoMapExtractor

    for i in range(30):
        (tmp_path / f"a{i:02d}.py").write_text(f"def helper_{i}():\n    pass\n", encoding="utf-8")
    (tmp_path / "zz_billing.py").write_text("def charge_invoice():\n    pass\n", encoding="utf-8")
    repo_map = RepoMapExtractor().build_repo_map(tmp_path, query="Fix invoice charge rounding", max_chars=200)
    assert repo_map.startswith("zz_billing.py")
    assert len(repo_map) < 300
