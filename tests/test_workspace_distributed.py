from __future__ import annotations

import asyncio
import os
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from orch.workspace import WorkspaceRunner, load_run_state, merge_workspace_tasks


def git(root: Path, *args: str) -> str:
    result = subprocess.run(["git", *args], cwd=root, text=True, capture_output=True, check=True)
    return result.stdout.strip()


def make_remote_repository(remote: Path, worker_one: Path, worker_two: Path) -> None:
    seed = remote.parent / f"seed-{remote.stem}"
    seed.mkdir(parents=True)
    git(seed, "init", "-b", "main")
    git(seed, "config", "user.name", "orch test")
    git(seed, "config", "user.email", "orch-test@example.invalid")
    (seed / "source.txt").write_text("initial\n", encoding="utf-8")
    (seed / ".gitignore").write_text(".orch/\n", encoding="utf-8")
    (seed / "agents.yaml").write_text(
        yaml.safe_dump({
            "providers": {"openrouter": {"auth": "api_key", "models": {"balanced": "test-model"}}},
            "routing_policy": {
                "triage_router": {"provider": "openrouter", "tier": "fast"},
                "roles": {"backend": {"provider": "openrouter", "tier": "balanced"}},
            },
            "deployment": {"worktree_pool_size": 2},
            "merge_gate": {"commands": [[sys.executable, "-c", "pass"]]},
        }, sort_keys=False),
        encoding="utf-8",
    )
    git(seed, "add", ".")
    git(seed, "commit", "-m", "initial")
    remote.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "--bare", str(remote)], check=True, capture_output=True)
    git(seed, "remote", "add", "origin", str(remote))
    git(seed, "push", "-u", "origin", "main")
    subprocess.run(
        ["git", "symbolic-ref", "HEAD", "refs/heads/main"],
        cwd=remote,
        check=True,
        capture_output=True,
    )
    for checkout in (worker_one, worker_two):
        checkout.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", str(remote), str(checkout)], check=True, capture_output=True)
        git(checkout, "config", "user.name", "orch test")
        git(checkout, "config", "user.email", "orch-test@example.invalid")


def write_manifest(path: Path) -> None:
    path.write_text(
        yaml.safe_dump({
            "max_parallel": 2,
            "repositories": {"backend": {"path": "backend"}, "frontend": {"path": "frontend"}},
            "tasks": [
                {
                    "id": "contract", "repository": "backend", "role": "backend",
                    "prompt": "Write the API contract", "artifacts": ["openapi.yaml"],
                },
                {
                    "id": "consumer", "repository": "frontend", "role": "backend",
                    "prompt": "Use the contract", "depends_on": ["contract"],
                },
            ],
        }, sort_keys=False),
        encoding="utf-8",
    )


def test_workspace_run_can_resume_on_a_second_clone(monkeypatch, tmp_path: Path) -> None:
    first = tmp_path / "worker-one"
    second = tmp_path / "worker-two"
    for repository in ("backend", "frontend"):
        remote = tmp_path / "remotes" / f"{repository}.git"
        make_remote_repository(remote, first / repository, second / repository)
    manifest_one = first / "orch-workspace.yaml"
    manifest_two = second / "orch-workspace.yaml"
    write_manifest(manifest_one)
    write_manifest(manifest_two)

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    token = "distributed-workspace-test-token-123456"
    service_env = os.environ.copy()
    service_env.pop("ORCH_COORDINATION_CLIENTS_FILE", None)
    service_env["ORCH_COORDINATION_DB"] = str(tmp_path / "coordination.db")
    service_env["ORCH_COORDINATION_TOKEN"] = token
    process = subprocess.Popen(
        [sys.executable, "-m", "orch.cli", "coordination", "serve", "--host", "127.0.0.1", "--port", str(port)],
        env=service_env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    monkeypatch.setenv("ORCH_COORDINATION_URL", f"http://127.0.0.1:{port}")
    monkeypatch.setenv("ORCH_COORDINATION_TOKEN", token)
    monkeypatch.setenv("ORCH_COORDINATION_DB", str(tmp_path / "coordination.db"))
    observed_contexts: list[str] = []
    fail_first_consumer = True

    class FakeEngine:
        def __init__(self, repo_root: Path, config) -> None:
            self.repo_root = Path(repo_root)

        def start_services(self) -> None:
            return

        def stop_services(self) -> None:
            return

        async def dispatch_workspace_task(self, *, task_id, agent_id, objective, shared_context, **kwargs):
            nonlocal fail_first_consumer
            task_name = task_id.rsplit("-", 1)[-1]
            branch = f"ai/{agent_id}"
            worktree = self.repo_root / ".orch" / "worktrees" / agent_id
            worktree.parent.mkdir(parents=True, exist_ok=True)
            if not worktree.exists():
                git(self.repo_root, "worktree", "add", "-B", branch, str(worktree), "main")
            if task_name == "consumer":
                observed_contexts.append(shared_context)
                if fail_first_consumer:
                    fail_first_consumer = False
                    return SimpleNamespace(status="ERROR", last_summary="", last_error="simulated provider failure")
                (worktree / "contract-reference.txt").write_text(shared_context, encoding="utf-8")
            else:
                (worktree / "openapi.yaml").write_text("openapi: 3.1.0\npaths: {}\n", encoding="utf-8")
            git(worktree, "add", ".")
            git(worktree, "commit", "-m", f"complete {task_name}")
            return SimpleNamespace(status="MERGE_READY", last_summary=f"Completed {task_name}", last_error="")

    monkeypatch.setattr("orch.workspace.OrchestratorEngine", FakeEngine)

    async def scenario() -> None:
        for attempt in range(50):
            try:
                import httpx
                response = httpx.post(
                    f"http://127.0.0.1:{port}/v1/leases/acquire",
                    json={"key": "repo:probe:lease", "owner": "probe", "intent": "probe", "ttl_seconds": 120},
                    headers={"Authorization": f"Bearer {token}"}, timeout=0.2,
                )
                response.raise_for_status()
                break
            except Exception:
                if attempt == 49:
                    pytest.fail("coordination service did not start")
                await asyncio.sleep(0.05)
        first_run = await WorkspaceRunner(manifest_one).run()
        assert first_run["status"] == "completed_with_failures"
        assert first_run["tasks"]["contract"]["status"] == "merge_ready"
        assert first_run["tasks"]["consumer"]["status"] == "error"

        resumed_runs = await asyncio.gather(
            WorkspaceRunner(manifest_one, run_id=first_run["run_id"], resume=True).run(),
            WorkspaceRunner(manifest_two, run_id=first_run["run_id"], resume=True).run(),
        )
        resumed, second_worker_state = resumed_runs
        assert resumed["status"] == "ready_for_review"
        assert second_worker_state["status"] == "ready_for_review"
        assert resumed["tasks"]["consumer"]["status"] == "merge_ready"
        assert "openapi: 3.1.0" in observed_contexts[-1]
        remote_branch = subprocess.run(
            ["git", "ls-remote", "origin", resumed["tasks"]["consumer"]["branch"]],
            cwd=second / "frontend", text=True, capture_output=True, check=True,
        )
        assert remote_branch.stdout.strip()
        merge_messages = await asyncio.to_thread(
            merge_workspace_tasks, manifest_two, first_run["run_id"], ["contract", "consumer"]
        )
        assert len(merge_messages) == 2
        assert all(message.startswith("MERGED") for message in merge_messages)
        _, _, merged_state = await asyncio.to_thread(load_run_state, manifest_two, first_run["run_id"])
        assert merged_state["status"] == "merged"

    try:
        asyncio.run(scenario())
    finally:
        process.terminate()
        process.wait(timeout=5)
