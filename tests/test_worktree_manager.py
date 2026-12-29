from __future__ import annotations

import asyncio
import subprocess
import sys
from pathlib import Path

import pytest

from orch.config import MergeGateConfig
from orch.storage import BlackboardStore
from orch.worktree_manager import WorktreeManager


def git(root: Path, *args: str) -> str:
    result = subprocess.run(["git", *args], cwd=root, text=True, capture_output=True, check=True)
    return result.stdout.strip()


def make_repo(root: Path) -> None:
    root.mkdir(parents=True)
    git(root, "init", "-b", "main")
    git(root, "config", "user.name", "orch tests")
    git(root, "config", "user.email", "orch-tests@example.invalid")
    (root / "src").mkdir()
    (root / "src" / "module.py").write_text("VALUE = 1\n", encoding="utf-8")
    git(root, "add", ".")
    git(root, "commit", "-m", "initial")


def provision(manager: WorktreeManager):
    return asyncio.run(
        manager.provision_slot(
            agent_id="worker-a",
            provider="openrouter",
            requested_model="model-a",
            routed_model="model-a",
            task_id="task-a",
            mcp_url="http://127.0.0.1:8765/mcp",
        )
    )


def test_noop_agent_run_ignores_orchestration_files(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    make_repo(repo)
    manager = WorktreeManager(repo)
    slot = provision(manager)

    summary = asyncio.run(
        manager.commit_agent_changes(
            slot, "no changes", "openrouter", "model-a", "model-a", "task-a"
        )
    )
    assert summary == "no_changes"


def test_pending_agent_branch_is_preserved_on_new_task(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    make_repo(repo)
    manager = WorktreeManager(repo)
    slot = provision(manager)
    (slot.path / "src" / "module.py").write_text("VALUE = 2\n", encoding="utf-8")
    asyncio.run(manager.commit_agent_changes(slot, "agent change", "openrouter", "model-a", "model-a", "task-a"))

    with pytest.raises(RuntimeError, match="unmerged work"):
        provision(manager)

    assert "VALUE = 2" in (slot.path / "src" / "module.py").read_text(encoding="utf-8")


def test_dependent_worktree_can_start_from_prerequisite_branch(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    make_repo(repo)
    manager = WorktreeManager(repo, merge_gate=MergeGateConfig(commands=[[sys.executable, "-c", "pass"]]))
    first = asyncio.run(
        manager.provision_slot(
            agent_id="task-one",
            provider="openrouter",
            requested_model="model-a",
            routed_model="model-a",
            task_id="task-one",
            mcp_url="http://127.0.0.1:8765/mcp",
        )
    )
    (first.path / "src" / "module.py").write_text("VALUE = 2\n", encoding="utf-8")
    asyncio.run(manager.commit_agent_changes(first, "first task", "openrouter", "model-a", "model-a", "task-one"))

    second = asyncio.run(
        manager.provision_slot(
            agent_id="task-two",
            provider="openrouter",
            requested_model="model-a",
            routed_model="model-a",
            task_id="task-two",
            mcp_url="http://127.0.0.1:8765/mcp",
            base_branch=first.branch,
        )
    )

    assert "VALUE = 2" in (second.path / "src" / "module.py").read_text(encoding="utf-8")


def test_explicit_continuation_keeps_pending_branch(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    make_repo(repo)
    manager = WorktreeManager(repo)
    slot = provision(manager)
    (slot.path / "src" / "module.py").write_text("VALUE = 2\n", encoding="utf-8")
    asyncio.run(manager.commit_agent_changes(slot, "agent change", "openrouter", "model-a", "model-a", "task-a"))

    resumed = asyncio.run(
        manager.provision_slot(
            agent_id="worker-a",
            provider="openrouter",
            requested_model="model-b",
            routed_model="model-b",
            task_id="task-b",
            mcp_url="http://127.0.0.1:8765/mcp",
            resume_existing=True,
        )
    )
    assert resumed.branch == slot.branch
    assert "VALUE = 2" in (resumed.path / "src" / "module.py").read_text(encoding="utf-8")


def test_merge_gate_blocks_failure_then_can_pass(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    make_repo(repo)
    failing = [sys.executable, "-c", "raise SystemExit(3)"]
    manager = WorktreeManager(repo, merge_gate=MergeGateConfig(commands=[failing]))
    slot = provision(manager)
    (slot.path / "src" / "module.py").write_text("VALUE = 2\n", encoding="utf-8")
    asyncio.run(manager.commit_agent_changes(slot, "agent change", "openrouter", "model-a", "model-a", "task-a"))

    passed, detail = asyncio.run(manager.run_quality_checks(slot.branch))
    assert not passed
    assert "failed (3)" in detail

    manager.merge_gate.commands = [[sys.executable, "-m", "compileall", "-q", "src"]]
    passed, detail = asyncio.run(manager.run_quality_checks(slot.branch))
    assert passed
    assert "git diff --check: passed" in detail


def test_merge_gate_blocks_denied_commands_and_dirty_worktrees(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    make_repo(repo)
    manager = WorktreeManager(
        repo,
        merge_gate=MergeGateConfig(commands=[[sys.executable, "-c", "print('blocked-command')"]]),
        blocked_commands=["blocked-command"],
    )
    slot = provision(manager)
    (slot.path / "src" / "module.py").write_text("VALUE = 2\n", encoding="utf-8")
    asyncio.run(manager.commit_agent_changes(slot, "agent change", "openrouter", "model-a", "model-a", "task-a"))

    passed, detail = asyncio.run(manager.run_quality_checks(slot.branch))
    assert not passed
    assert "blocked by security firewall" in detail

    manager.firewall.blocked_patterns = []
    (slot.path / "src" / "module.py").write_text("VALUE = 3\n", encoding="utf-8")
    passed, detail = asyncio.run(manager.run_quality_checks(slot.branch))
    assert not passed
    assert "uncommitted changes" in detail


def test_merge_gate_requires_at_least_one_configured_command(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    make_repo(repo)
    manager = WorktreeManager(repo)
    slot = provision(manager)
    (slot.path / "src" / "module.py").write_text("VALUE = 2\n", encoding="utf-8")
    asyncio.run(manager.commit_agent_changes(slot, "agent change", "openrouter", "model-a", "model-a", "task-a"))

    passed, detail = asyncio.run(manager.run_quality_checks(slot.branch))

    assert not passed
    assert "No merge-gate commands configured" in detail


def test_cleanup_only_removes_clean_merged_unlocked_worktrees(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    make_repo(repo)
    manager = WorktreeManager(repo)
    slot = provision(manager)
    (slot.path / "src" / "module.py").write_text("VALUE = 2\n", encoding="utf-8")
    asyncio.run(manager.commit_agent_changes(slot, "agent change", "openrouter", "model-a", "model-a", "task-a"))

    preview = asyncio.run(manager.cleanup_worktrees())
    assert preview == ["KEEP worker-a: ai/worker-a has unmerged commits"]
    assert slot.path.exists()

    git(repo, "merge", "--no-ff", "ai/worker-a", "-m", "merge worker")
    store = BlackboardStore(repo / ".orch" / "state.db")
    assert store.acquire_lock("worktree:worker-a", "session-worker-a", "turn")[0]
    locked = asyncio.run(manager.cleanup_worktrees(store=store))
    assert "lease" in locked[0]
    assert slot.path.exists()
    store.release_lock("worktree:worker-a", "session-worker-a")

    preview = asyncio.run(manager.cleanup_worktrees())
    assert preview[0].startswith("READY worker-a:")
    removed = asyncio.run(manager.cleanup_worktrees(apply=True))
    assert removed == ["REMOVED worker-a: worktree and merged branch"]
    assert not slot.path.exists()
    assert not (repo / ".git" / "refs" / "heads" / "ai" / "worker-a").exists()


def test_cleanup_preserves_modified_runtime_config(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    make_repo(repo)
    manager = WorktreeManager(repo)
    slot = provision(manager)
    (slot.path / "src" / "module.py").write_text("VALUE = 2\n", encoding="utf-8")
    asyncio.run(manager.commit_agent_changes(slot, "agent change", "openrouter", "model-a", "model-a", "task-a"))
    git(repo, "merge", "--no-ff", "ai/worker-a", "-m", "merge worker")
    config_path = slot.path / ".mcp.json"
    config_path.write_text('{"mcpServers":{"blackboard":{"type":"http","url":"http://127.0.0.1:1/custom"}}}', encoding="utf-8")

    result = asyncio.run(manager.cleanup_worktrees(apply=True))

    assert "was modified; preserving it" in result[0]
    assert slot.path.exists()
    assert "/custom" in config_path.read_text(encoding="utf-8")



def test_merge_gate_isolates_home_and_supports_container(tmp_path):
    from pathlib import Path as _Path

    from orch.config import MergeGateConfig
    from orch.worktree_manager import WorktreeManager

    manager = WorktreeManager(tmp_path, merge_gate=MergeGateConfig(commands=[["pytest"]]))
    argv, env = manager._gate_invocation(["pytest"], tmp_path, "/tmp/gate-home")
    assert argv == ["pytest"]
    assert env["HOME"] == "/tmp/gate-home"
    assert env["XDG_CONFIG_HOME"].startswith("/tmp/gate-home")
    assert env["HOME"] != str(_Path.home())

    manager.merge_gate.container_image = "python:3.12-slim"
    argv, _env = manager._gate_invocation(["pytest", "-q"], tmp_path, "/tmp/gate-home")
    assert argv[:3] == ["docker", "run", "--rm"]
    assert "--network=none" in argv and f"{tmp_path}:/workspace" in argv
    assert argv[-3:] == ["python:3.12-slim", "pytest", "-q"]


def test_normalize_whitespace_fixes_text_and_skips_binary(tmp_path):
    from orch.worktree_manager import _normalize_whitespace

    text = tmp_path / "a.py"
    text.write_text("x = 1  \n\n\n", encoding="utf-8")
    assert _normalize_whitespace(text)
    assert text.read_text(encoding="utf-8") == "x = 1\n"
    assert not _normalize_whitespace(text)
    binary = tmp_path / "b.bin"
    binary.write_bytes(b"\0 \n\n")
    assert not _normalize_whitespace(binary)


def test_merge_gate_container_timeout_removes_orphan_container(monkeypatch, tmp_path: Path) -> None:
    import orch.worktree_manager as wt_module

    invocations: list[tuple[str, ...]] = []

    class HangingProc:
        def __init__(self, should_hang: bool) -> None:
            self.should_hang = should_hang
            self.returncode = 0
            self.killed = False

        async def communicate(self):
            if self.should_hang and not self.killed:
                await asyncio.sleep(10)
            return b"", b""

        def kill(self) -> None:
            self.killed = True

    async def fake_exec(*args, **kwargs):
        invocations.append(args)
        return HangingProc(should_hang=(args[:2] == ("docker", "run")))

    monkeypatch.setattr(wt_module.asyncio, "create_subprocess_exec", fake_exec)
    manager = WorktreeManager(
        tmp_path,
        merge_gate=MergeGateConfig(
            commands=[["pytest", "-q"]],
            timeout_seconds=1,
            container_image="python:3.12-slim",
        ),
    )

    async def fast_wait_for(coro, timeout):
        if timeout == 1:
            coro.close()
            raise TimeoutError
        return await coro

    monkeypatch.setattr(wt_module.asyncio, "wait_for", fast_wait_for)
    passed, detail = asyncio.run(manager._run_gate_commands(tmp_path, str(tmp_path), []))

    assert not passed and "timed out" in detail
    assert len(invocations) == 2
    run_cmd, rm_cmd = invocations
    assert run_cmd[:4] == ("docker", "run", "--rm", "--name")
    container_name = run_cmd[4]
    assert container_name.startswith("orch-gate-")
    assert rm_cmd == ("docker", "rm", "-f", container_name)


def test_provision_slot_places_mcp_token_in_headers_and_cleans_up(tmp_path: Path) -> None:
    import json
    import stat

    repo = tmp_path / "repo"
    make_repo(repo)
    manager = WorktreeManager(repo)
    token = "secret-mcp-token-value-123456"
    slot = asyncio.run(
        manager.provision_slot(
            agent_id="worker-a",
            provider="openrouter",
            requested_model="model-a",
            routed_model="model-a",
            task_id="task-a",
            mcp_url="http://127.0.0.1:8765/mcp",
            mcp_token=token,
        )
    )

    claude_cfg = json.loads((slot.path / ".mcp.json").read_text(encoding="utf-8"))
    gemini_cfg = json.loads((slot.path / ".gemini" / "settings.json").read_text(encoding="utf-8"))
    codex_cfg = (slot.path / ".codex" / "config.toml").read_text(encoding="utf-8")

    assert claude_cfg["mcpServers"]["blackboard"] == {
        "type": "http",
        "url": "http://127.0.0.1:8765/mcp",
        "headers": {"Authorization": f"Bearer {token}"},
    }
    assert gemini_cfg["mcpServers"]["blackboard"] == {
        "httpUrl": "http://127.0.0.1:8765/mcp",
        "headers": {"Authorization": f"Bearer {token}"},
    }
    assert (
        f'[mcp_servers.blackboard]\nurl = "http://127.0.0.1:8765/mcp"\n'
        f'http_headers = {{ Authorization = "Bearer {token}" }}\n'
    ) == codex_cfg
    assert token not in claude_cfg["mcpServers"]["blackboard"]["url"]
    assert stat.S_IMODE((slot.path / ".mcp.json").stat().st_mode) == 0o600

    (slot.path / "src" / "module.py").write_text("VALUE = 2\n", encoding="utf-8")
    asyncio.run(manager.commit_agent_changes(slot, "agent change", "openrouter", "model-a", "model-a", "task-a"))
    git(repo, "merge", "--no-ff", "ai/worker-a", "-m", "merge worker")

    removed = asyncio.run(manager.cleanup_worktrees(apply=True))
    assert removed == ["REMOVED worker-a: worktree and merged branch"]
    assert not slot.path.exists()
