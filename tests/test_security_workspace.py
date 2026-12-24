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


def test_redactor_masks_uris_bearer_tokens_and_high_entropy_unquoted_secrets() -> None:
    redactor = SecretRedactor()
    fake_slack = "xoxb-" + "1234567890" + "-abcdef123456"
    fake_stripe = "sk_" + "live_" + "51AbCdEfGhIjKlMnOpQrStUv"
    sample = (
        "DATABASE_URL=postgres://admin:S3cr3tP4ss!@db.internal:5432/app\n"
        "Authorization: Bearer AbCdEf0123456789_xyz987654321\n"
        f"SLACK={fake_slack}\n"
        f"STRIPE={fake_stripe}\n"
        "API_KEY=9fK2mP7qX4zR8vL1nW6cT3yB\n"
        "LOW_ENTROPY_API_KEY=aaaaaaaaaaaaaaaaaaaa\n"
    )
    cleaned, count = redactor.redact(sample)
    assert count == 5
    assert "S3cr3tP4ss!" not in cleaned
    assert "postgres://admin:[REDACTED:URI_CREDENTIAL]@db.internal:5432/app" in cleaned
    assert "Authorization: Bearer [REDACTED:BEARER_TOKEN]" in cleaned
    assert "[REDACTED:SLACK_TOKEN]" in cleaned
    assert "[REDACTED:STRIPE_KEY]" in cleaned
    assert "API_KEY=[REDACTED:GENERIC_SECRET_UNQUOTED]" in cleaned
    assert "LOW_ENTROPY_API_KEY=aaaaaaaaaaaaaaaaaaaa" in cleaned
    # Redacting already-redacted text must be idempotent.
    cleaned_again, second_count = redactor.redact(cleaned)
    assert cleaned_again == cleaned and second_count == 0


def test_path_jail_blocks_private_keys_runtime_files_and_control_file_writes(tmp_path: Path) -> None:
    root = tmp_path / "worktree"
    root.mkdir()
    jail = PathJail(root)

    for sensitive in ("tls/server.key", "cert.pem", "keystore.p12", ".mcp.json", ".gemini/settings.json", ".codex/config.toml", ".orch_agent_meta.json"):
        with pytest.raises(SecurityViolationError, match="sensitive"):
            jail.resolve_safe(sensitive)

    # Control files may be read to understand CI/config, but never overwritten by an agent.
    for protected in ("agents.yaml", "orch-workspace.yaml", ".gitmodules", ".github/workflows/ci.yml"):
        assert jail.resolve_safe(protected, for_write=False) == (root / protected).resolve()
        with pytest.raises(SecurityViolationError, match="protected control file"):
            jail.resolve_safe(protected, for_write=True)


def test_api_workspace_rejects_redacted_placeholders_and_protected_writes(tmp_path: Path) -> None:
    root = tmp_path / "worktree"
    root.mkdir()
    (root / "config.py").write_text("TOKEN = 'real'\n", encoding="utf-8")
    ws = AgentWorkspace(root, "worker-a", BlackboardStore(tmp_path / "s.db"))

    write_redacted = ws.invoke("write_file", {"path": "config.py", "content": "TOKEN = '[REDACTED:OPENAI_KEY]'\n"})
    assert not write_redacted["ok"] and "redacted" in write_redacted["error"].lower()

    edit_redacted = ws.invoke(
        "edit_file",
        {"path": "config.py", "old_text": "'real'", "new_text": "'[REDACTED:GENERIC_SECRET_ASSIGNMENT]'"},
    )
    assert not edit_redacted["ok"] and "redacted" in edit_redacted["error"].lower()
    assert (root / "config.py").read_text(encoding="utf-8") == "TOKEN = 'real'\n"

    ci_write = ws.invoke("write_file", {"path": ".github/workflows/pwn.yml", "content": "name: bad\n"})
    assert not ci_write["ok"] and "protected control file" in ci_write["error"]


def test_mcp_http_supports_bearer_header_and_token_revocation(tmp_path: Path) -> None:
    import json as _json
    import urllib.error
    import urllib.request

    from orch.mcp_server import SharedMCPServer

    wt = tmp_path / ".orch" / "worktrees" / "a1"
    wt.mkdir(parents=True)
    server = SharedMCPServer(BlackboardStore(tmp_path / "s.db"), tmp_path, port=0)
    server.start_background()
    try:
        def call(url: str, payload: dict, auth_token: str | None = None) -> tuple[int, dict]:
            headers = {"Content-Type": "application/json"}
            if auth_token:
                headers["Authorization"] = f"Bearer {auth_token}"
            req = urllib.request.Request(url, data=_json.dumps(payload).encode(), method="POST", headers=headers)
            try:
                with urllib.request.urlopen(req) as resp:
                    return resp.status, _json.loads(resp.read().decode())
            except urllib.error.HTTPError as exc:
                return exc.code, {}

        token = server.agent_token("a1")
        status, body = call(
            server.url,
            {"method": "tools/call", "params": {"name": "get_delta_events", "arguments": {}}},
            auth_token=token,
        )
        assert status == 200 and body["result"]["ok"] is True

        status, body = call(
            server.url,
            {
                "method": "tools/call",
                "params": {
                    "name": "safe_write_file",
                    "arguments": {"file_path": "x.py", "content": "KEY = '[REDACTED:OPENAI_KEY]'\n"},
                },
            },
            auth_token=token,
        )
        assert status == 200 and body["result"]["ok"] is False
        assert "redacted" in body["result"]["error"].lower()

        server.revoke_agent_token("a1")
        status, _ = call(
            server.url,
            {"method": "tools/call", "params": {"name": "get_delta_events", "arguments": {}}},
            auth_token=token,
        )
        assert status == 401
        status, _ = call(
            f"{server.url}/{token}",
            {"method": "tools/call", "params": {"name": "get_delta_events", "arguments": {}}},
        )
        assert status == 401
    finally:
        server.stop()


def test_api_workspace_search_delete_and_git_diff(tmp_path: Path) -> None:
    import subprocess

    wt = tmp_path / "wt"
    wt.mkdir()
    subprocess.run(["git", "init", "-b", "main"], cwd=wt, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "test"], cwd=wt, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.invalid"], cwd=wt, check=True)
    (wt / "app.py").write_text("def greet(name: str) -> str:\n    return f'hi {name}'\n", encoding="utf-8")
    (wt / "agents.yaml").write_text("providers: {}\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=wt, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=wt, check=True, capture_output=True)

    (wt / "app.py").write_text(
        'def greet(name: str) -> str:\n    token = "sk-ant-' + "x" * 30 + '"\n    return f"hello {name}"\n',
        encoding="utf-8",
    )
    (wt / "temp.txt").write_text("remove me\n", encoding="utf-8")
    ws = AgentWorkspace(wt, "worker-a", BlackboardStore(tmp_path / "s.db"))

    found = ws.invoke("search_code", {"query": "sk-ant-"})
    assert found["ok"] and len(found["matches"]) == 1
    assert "[REDACTED:" in found["matches"][0]["text"]
    assert "x" * 30 not in found["matches"][0]["text"]

    diff = ws.invoke("git_diff", {"path": "app.py"})
    assert diff["ok"] and "hello" in diff["diff"]
    assert "x" * 30 not in diff["diff"] and "[REDACTED:" in diff["diff"]

    deleted = ws.invoke("delete_file", {"path": "temp.txt"})
    assert deleted == {"ok": True, "path": "temp.txt", "deleted": True}
    assert not (wt / "temp.txt").exists()

    blocked_delete = ws.invoke("delete_file", {"path": "agents.yaml"})
    assert not blocked_delete["ok"] and "protected control file" in blocked_delete["error"]


def test_repo_map_extracts_types_decorators_respects_gitignore_and_caches(tmp_path: Path) -> None:
    from orch.ast_compressor import RepoMapExtractor

    (tmp_path / ".gitignore").write_text("generated/\n*.gen.py\n", encoding="utf-8")
    (tmp_path / "generated").mkdir()
    (tmp_path / "generated" / "skip.py").write_text("def should_ignore(): pass\n", encoding="utf-8")
    (tmp_path / "schema.gen.py").write_text("def also_ignored(): pass\n", encoding="utf-8")
    src = tmp_path / "service.py"
    src.write_text(
        "@dataclass\nclass User:\n    email: str\n    def greet(self, title: str, *tags: str) -> str:\n        return title\n",
        encoding="utf-8",
    )

    extractor = RepoMapExtractor()
    first_map = extractor.build_repo_map(tmp_path)
    assert "@dataclass" in first_map
    assert "email: str" in first_map
    assert "def greet(self, title: str, *tags: str) -> str" in first_map
    assert "should_ignore" not in first_map and "also_ignored" not in first_map
    assert len(extractor._sig_cache) == 1

    # Second call with unchanged file reuses cached signatures.
    assert extractor.build_repo_map(tmp_path) == first_map


def test_sqlite_connection_pool_reuses_and_closes_cleanly(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    store = BlackboardStore(tmp_path / "pool.db")

    def worker(idx: int) -> int:
        return store.publish_event(f"agent-{idx}", "p", "m", "evt", {"i": idx})

    with ThreadPoolExecutor(max_workers=6) as pool:
        ids = list(pool.map(worker, range(12)))
    assert len(ids) == 12
    assert store._pool.qsize() >= 1
    store.close()
    assert store._pool.qsize() == 0


def test_path_jail_monorepo_write_scope_allows_cross_package_reads(tmp_path: Path) -> None:
    root = tmp_path / "monorepo"
    (root / "apps" / "api").mkdir(parents=True)
    (root / "apps" / "web").mkdir(parents=True)
    (root / "packages" / "shared").mkdir(parents=True)
    (root / "packages" / "shared" / "types.py").write_text("USER_ID = int\n", encoding="utf-8")

    ws = AgentWorkspace(
        root, "api-worker", BlackboardStore(tmp_path / "s.db"), allowed_write_prefixes=["apps/api"]
    )
    # Cross-package reads inside the monorepo remain allowed.
    read_res = ws.invoke("read_file", {"path": "packages/shared/types.py"})
    assert read_res["ok"] and "USER_ID" in read_res["content"]

    # Writes inside the assigned monorepo package succeed.
    ok_write = ws.invoke("write_file", {"path": "apps/api/routes.py", "content": "def get_user(): pass\n"})
    assert ok_write == {"ok": True, "path": "apps/api/routes.py"}

    # Writes outside the assigned package are blocked.
    bad_write = ws.invoke("write_file", {"path": "apps/web/index.tsx", "content": "export {}\n"})
    assert not bad_write["ok"] and "monorepo scope" in bad_write["error"].lower()


def test_repo_map_prioritizes_monorepo_scope_paths(tmp_path: Path) -> None:
    from orch.ast_compressor import RepoMapExtractor

    (tmp_path / "apps" / "api").mkdir(parents=True)
    (tmp_path / "apps" / "web").mkdir(parents=True)
    (tmp_path / "apps" / "web" / "aaa.py").write_text("def web_view(): pass\n", encoding="utf-8")
    (tmp_path / "apps" / "api" / "zzz.py").write_text("def api_endpoint(): pass\n", encoding="utf-8")

    repo_map = RepoMapExtractor().build_repo_map(tmp_path, scope_paths=["apps/api"], max_chars=200)
    assert repo_map.startswith("apps/api/zzz.py")


def test_production_mode_rejects_sqlite_and_isolates_history_by_namespace(monkeypatch, tmp_path: Path) -> None:
    from orch.coordination import coordination_store
    from orch.storage import HistoryRecord, create_store

    monkeypatch.delenv("ORCH_DATABASE_URL", raising=False)
    monkeypatch.delenv("ORCH_DATABASE_URL_FILE", raising=False)
    monkeypatch.delenv("ORCH_COORDINATION_DATABASE_URL", raising=False)
    monkeypatch.delenv("ORCH_COORDINATION_DATABASE_URL_FILE", raising=False)
    monkeypatch.delenv("ORCH_ENV", raising=False)

    with pytest.raises(RuntimeError, match="SQLite is disabled in production mode"):
        create_store(tmp_path, deployment_mode="server")

    monkeypatch.setenv("ORCH_ENV", "production")
    with pytest.raises(RuntimeError, match="SQLite is disabled in production mode"):
        create_store(tmp_path, deployment_mode="local")
    with pytest.raises(RuntimeError, match="SQLite is disabled in production mode"):
        coordination_store()

    monkeypatch.delenv("ORCH_ENV", raising=False)
    store = create_store(tmp_path, deployment_mode="local")
    try:
        store.record_history(HistoryRecord(
            session_id="s1", task_id="t1", agent_id="backend", role="backend",
            provider="openrouter", auth_mode="api_key", requested_model="m", routed_model="m",
            action_type="code_execution", summary="repo one change", namespace="repo:111111111111111111111111",
        ))
        store.record_history(HistoryRecord(
            session_id="s2", task_id="t2", agent_id="backend", role="backend",
            provider="openrouter", auth_mode="api_key", requested_model="m", routed_model="m",
            action_type="code_execution", summary="repo two change", namespace="repo:222222222222222222222222",
        ))
        repo_one = store.query_history(namespace="repo:111111111111111111111111")
        assert len(repo_one) == 1 and repo_one[0]["summary"] == "repo one change"
    finally:
        store.close()


def test_mcp_protocol_initialize_tools_list_schema_and_content(tmp_path: Path) -> None:
    import urllib.request

    from orch.mcp_server import SharedMCPServer

    server = SharedMCPServer(BlackboardStore(tmp_path / "s.db"), tmp_path, port=0)
    server.start_background()
    try:
        token = server.agent_token("agent-1")

        def rpc(payload: dict) -> tuple[int, dict]:
            req = urllib.request.Request(
                server.url,
                data=json.dumps(payload).encode("utf-8"),
                method="POST",
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
            )
            with urllib.request.urlopen(req) as resp:
                raw = resp.read().decode("utf-8")
                return resp.status, json.loads(raw) if raw else {}

        status, init_resp = rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        assert status == 200
        assert init_resp["result"]["serverInfo"]["name"] == "orch-mcp"
        assert "tools" in init_resp["result"]["capabilities"]

        status, _ = rpc({"jsonrpc": "2.0", "method": "notifications/initialized"})
        assert status == 204

        status, ping_resp = rpc({"jsonrpc": "2.0", "id": 2, "method": "ping"})
        assert status == 200 and ping_resp["result"] == {}

        status, list_resp = rpc({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
        tools = list_resp["result"]["tools"]
        assert status == 200 and len(tools) == 6
        assert all("inputSchema" in tool for tool in tools)

        status, call_resp = rpc({
            "jsonrpc": "2.0", "id": 4, "method": "tools/call",
            "params": {"name": "get_delta_events", "arguments": {"last_seen_id": 0}},
        })
        assert status == 200
        assert call_resp["result"]["ok"] is True
        assert call_resp["result"]["isError"] is False
        assert call_resp["result"]["content"][0]["type"] == "text"
    finally:
        server.stop()


def test_runtime_protocols_match_concrete_implementations(tmp_path: Path) -> None:
    from orch.config import OrchConfig
    from orch.coordination import LocalLeaseCoordinator
    from orch.drivers import HybridAgentDriver
    from orch.mcp_server import SharedMCPServer
    from orch.protocols import (
        AgentDriverProtocol,
        EventStoreProtocol,
        LeaseCoordinatorProtocol,
        WorkspaceToolHandler,
    )

    store = BlackboardStore(tmp_path / "p.db")
    try:
        wt = tmp_path / "wt"
        wt.mkdir()
        assert isinstance(store, EventStoreProtocol)
        assert isinstance(LocalLeaseCoordinator(store), LeaseCoordinatorProtocol)
        assert isinstance(AgentWorkspace(wt, "a1", store), WorkspaceToolHandler)
        assert isinstance(HybridAgentDriver(OrchConfig(), SharedMCPServer(store, tmp_path)), AgentDriverProtocol)
    finally:
        store.close()
