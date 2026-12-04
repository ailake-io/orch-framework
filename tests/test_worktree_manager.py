from __future__ import annotations

import asyncio
import subprocess
import sys
from pathlib import Path

import pytest

from orch.config import MergeGateConfig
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

