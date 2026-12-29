from __future__ import annotations

import asyncio
import hashlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from pydantic import ValidationError

from orch.workspace import (
    WorkspaceManifest,
    WorkspaceRunner,
    _extract_json_object,
    generate_workspace_plan,
    merge_workspace_tasks,
    load_run_state,
    recover_workspace_merge,
    render_workspace_status,
)
from orch.workspace_web import _dashboard_payload


def git(root: Path, *args: str) -> str:
    result = subprocess.run(["git", *args], cwd=root, text=True, capture_output=True, check=True)
    return result.stdout.strip()


def make_repo(root: Path) -> None:
    root.mkdir(parents=True)
    git(root, "init", "-b", "main")
    git(root, "config", "user.name", "orch tests")
    git(root, "config", "user.email", "orch-tests@example.invalid")
    (root / "source.txt").write_text("initial\n", encoding="utf-8")
    git(root, "add", ".")
    git(root, "commit", "-m", "initial")
    (root / "agents.yaml").write_text(
        yaml.safe_dump(
            {
                "providers": {"openrouter": {"auth": "api_key", "models": {"balanced": "test-model"}}},
                "routing_policy": {
                    "triage_router": {"provider": "openrouter", "tier": "fast"},
                    "roles": {"backend": {"provider": "openrouter", "tier": "balanced"}}
                },
                "deployment": {"worktree_pool_size": 2, "mcp_port": 8765},
                "merge_gate": {"commands": [["python", "-c", "pass"]]},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    git(root, "add", "agents.yaml")
    git(root, "commit", "-m", "orch config")


def make_manifest(tmp_path: Path) -> Path:
    repo = tmp_path / "backend"
    make_repo(repo)
    path = tmp_path / "orch-workspace.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "max_parallel": 2,
                "repositories": {"backend": {"path": "backend"}},
                "tasks": [
                    {
                        "id": "contract",
                        "repository": "backend",
                        "role": "backend",
                        "prompt": "Create a contract",
                        "artifacts": ["openapi.yaml"],
                    },
                    {
                        "id": "consumer",
                        "repository": "backend",
                        "role": "backend",
                        "prompt": "Use the contract",
                        "depends_on": ["contract"],
                    },
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return path


def test_workspace_manifest_rejects_dependency_cycles() -> None:
    with pytest.raises(ValidationError, match="cycle"):
        WorkspaceManifest.model_validate(
            {
                "repositories": {"api": {"path": "../api"}},
                "tasks": [
                    {"id": "one", "repository": "api", "role": "backend", "prompt": "one", "depends_on": ["two"]},
                    {"id": "two", "repository": "api", "role": "backend", "prompt": "two", "depends_on": ["one"]},
                ],
            }
        )


def test_workspace_manifest_rejects_unsafe_artifact_paths() -> None:
    with pytest.raises(ValidationError, match="safe relative path"):
        WorkspaceManifest.model_validate(
            {
                "repositories": {"api": {"path": "../api"}},
                "tasks": [
                    {
                        "id": "publish",
                        "repository": "api",
                        "role": "backend",
                        "prompt": "publish",
                        "artifacts": ["../../secrets.env"],
                    }
                ],
            }
        )


def test_planner_generates_a_separate_validated_plan(monkeypatch, tmp_path: Path) -> None:
    manifest_path = make_manifest(tmp_path)
    output_path = tmp_path / "generated.yaml"
    response = json.dumps(
        {
            "tasks": [
                {
                    "id": "api-contract",
                    "repository": "backend",
                    "role": "backend",
                    "prompt": "Create the API contract",
                    "artifacts": ["openapi.yaml"],
                }
            ]
        }
    )

    class FakeDriver:
        async def execute(self, **kwargs):
            return SimpleNamespace(
                success=True,
                output_text=response,
                files_modified=[],
                prompt_tokens=10,
                completion_tokens=20,
                cost_usd=0.001,
            )

    class FakeEngine:
        def __init__(self, repo_root, config):
            self.driver = FakeDriver()

    monkeypatch.setattr("orch.workspace.OrchestratorEngine", FakeEngine)
    generated_path, info = asyncio.run(
        generate_workspace_plan(manifest_path, "Implement API contracts", output_path=output_path)
    )

    generated = WorkspaceManifest.load(generated_path)
    assert generated.tasks[0].id == "api-contract"
    assert info["provider"] == "openrouter"
    assert generated_path != manifest_path
    assert _extract_json_object(f"```json\n{response}\n```")["tasks"][0]["id"] == "api-contract"
    with pytest.raises(ValueError, match="valid JSON"):
        _extract_json_object("Here is your plan: {}")


def test_workspace_runs_dependencies_and_shares_redacted_artifacts(monkeypatch, tmp_path: Path) -> None:
    manifest_path = make_manifest(tmp_path)
    contexts: dict[str, str] = {}
    started: list[str] = []
    bases: dict[str, str | None] = {}

    class FakeEngine:
        def __init__(self, repo_root, config):
            self.repo_root = repo_root
            self.config = config

        def start_services(self):
            return None

        def stop_services(self):
            return None

        async def dispatch_workspace_task(
            self, *, task_id, agent_id, role, objective, shared_context, base_branch, resume_worktree
        ):
            started.append(task_id.split("-")[-1])
            contexts[task_id.split("-")[-1]] = shared_context
            bases[task_id.split("-")[-1]] = base_branch
            worktree = self.repo_root / ".orch" / "worktrees" / agent_id
            worktree.mkdir(parents=True, exist_ok=True)
            if task_id.endswith("-contract"):
                (worktree / "openapi.yaml").write_text('api_key: "sk-ant-' + "A" * 30 + '"\npaths: {}\n', encoding="utf-8")
            return SimpleNamespace(status="MERGE_READY", last_summary=f"Completed {objective}", last_error="")

    monkeypatch.setattr("orch.workspace.OrchestratorEngine", FakeEngine)
    runner = WorkspaceRunner(manifest_path)
    state = asyncio.run(runner.run())

    assert state["status"] == "ready_for_review"
    assert started.index("contract") < started.index("consumer")
    assert "[REDACTED:GENERIC_SECRET_ASSIGNMENT]" in contexts["consumer"]
    assert "sk-ant-" not in contexts["consumer"]
    assert state["tasks"]["contract"]["branch"].startswith("ai/w-")
    assert state["tasks"]["contract"]["gate_passed"] is True
    saved_artifact = runner.run_dir / state["tasks"]["contract"]["artifacts"][0]
    assert "sk-ant-" not in saved_artifact.read_text(encoding="utf-8")
    assert "consumer" in render_workspace_status(state)
    assert bases["contract"] is None
    assert bases["consumer"] == state["tasks"]["contract"]["branch"]


def test_workspace_failure_blocks_dependent_tasks(monkeypatch, tmp_path: Path) -> None:
    manifest_path = make_manifest(tmp_path)

    class FakeEngine:
        def __init__(self, repo_root, config):
            self.repo_root = repo_root

        def start_services(self):
            return None

        def stop_services(self):
            return None

        async def dispatch_workspace_task(self, *, task_id, **kwargs):
            return SimpleNamespace(status="ERROR", last_summary="", last_error="gate failed")

    monkeypatch.setattr("orch.workspace.OrchestratorEngine", FakeEngine)
    state = asyncio.run(WorkspaceRunner(manifest_path).run())

    assert state["status"] == "completed_with_failures"
    assert state["tasks"]["contract"]["status"] == "error"
    assert state["tasks"]["consumer"]["status"] == "blocked"


def test_workspace_resume_retries_failed_and_blocked_tasks(monkeypatch, tmp_path: Path) -> None:
    manifest_path = make_manifest(tmp_path)
    calls: dict[str, int] = {}

    class FakeEngine:
        def __init__(self, repo_root, config):
            self.repo_root = repo_root

        def start_services(self):
            return None

        def stop_services(self):
            return None

        async def dispatch_workspace_task(self, *, task_id, agent_id, objective, resume_worktree, **kwargs):
            task_name = task_id.rsplit("-", 1)[-1]
            calls[task_name] = calls.get(task_name, 0) + 1
            worktree = self.repo_root / ".orch" / "worktrees" / agent_id
            worktree.mkdir(parents=True, exist_ok=True)
            if task_name == "contract" and calls[task_name] == 1:
                return SimpleNamespace(status="ERROR", last_summary="", last_error="transient error")
            if task_name == "contract":
                assert resume_worktree is True
                (worktree / "openapi.yaml").write_text("paths: {}\n", encoding="utf-8")
            return SimpleNamespace(status="MERGE_READY", last_summary=f"Completed {objective}", last_error="")

    monkeypatch.setattr("orch.workspace.OrchestratorEngine", FakeEngine)
    first = asyncio.run(WorkspaceRunner(manifest_path).run())
    resumed = asyncio.run(WorkspaceRunner(manifest_path, run_id=first["run_id"], resume=True).run())

    assert first["tasks"]["consumer"]["status"] == "blocked"
    assert resumed["status"] == "ready_for_review"
    assert resumed["tasks"]["contract"]["attempts"] == 2
    assert resumed["tasks"]["consumer"]["attempts"] == 2
    assert calls == {"contract": 2, "consumer": 1}


def test_workspace_tui_renders_persisted_tasks(tmp_path: Path) -> None:
    pytest.importorskip("textual")
    from orch.workspace_tui import WorkspaceTUI

    manifest_path = make_manifest(tmp_path)
    runner = WorkspaceRunner(manifest_path)
    runner.run_dir.mkdir(parents=True)
    state = {
        "run_id": runner.run_id,
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "repository_paths": {"backend": str((tmp_path / "backend").resolve())},
        "status": "ready_for_review",
        "tasks": {
            "contract": {
                "repository": "backend", "role": "backend", "status": "merge_ready", "branch": None,
                "gate_passed": True, "summary": "Contract created", "attempts": 1,
            },
            "consumer": {
                "repository": "backend", "role": "backend", "status": "pending", "branch": None,
                "gate_passed": False, "error": "Waiting for contract", "attempts": 0,
            },
        },
    }
    runner.state_path.write_text(json.dumps(state), encoding="utf-8")

    async def scenario() -> None:
        app = WorkspaceTUI(manifest_path, runner.run_id)
        async with app.run_test() as pilot:
            await pilot.pause()
            assert app.query_one("#workspace-table").row_count == 2
            assert "1/2 ready" in str(app.query_one("#workspace-status")._Static__content)
            assert "50% complete" in str(app.query_one("#workspace-progress")._Static__content)
            assert app.selected_task_id == "contract"
            assert "Task: contract" in app._selected_details_text
            assert "Result: Contract created" in app._selected_details_text

            state["tasks"]["contract"].update({"status": "error", "gate_passed": False, "error": "Gate failed"})
            runner.state_path.write_text(json.dumps(state), encoding="utf-8")
            await pilot.pause(1.7)
            assert "0/2 ready" in str(app.query_one("#workspace-status")._Static__content)
            assert "0 running" in str(app.query_one("#workspace-status")._Static__content)
            assert "1 failed" in str(app.query_one("#workspace-status")._Static__content)
            assert "Error: Gate failed" in app._selected_details_text

    asyncio.run(scenario())


def test_workspace_web_payload_shows_progress_without_prompts_or_artifacts(tmp_path: Path) -> None:
    manifest_path = make_manifest(tmp_path)
    runner = WorkspaceRunner(manifest_path)
    runner.run_dir.mkdir(parents=True)
    state = {
        "run_id": runner.run_id,
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "repository_paths": {"backend": str((tmp_path / "backend").resolve())},
        "status": "running",
        "tasks": {
            "contract": {
                "status": "merge_ready", "branch": "orch/contract", "gate_passed": True,
                "summary": "Contrato criado", "attempts": 1, "artifacts": ["secret.txt"],
            },
            "consumer": {"status": "pending", "gate_passed": False},
        },
    }
    runner.state_path.write_text(json.dumps(state), encoding="utf-8")

    payload = _dashboard_payload(manifest_path, runner.run_id)
    assert payload["status"] == "running"
    assert payload["tasks"][0]["summary"] == "Contrato criado"
    assert payload["tasks"][0]["dependencies"] == []
    assert payload["tasks"][1]["dependencies"] == ["contract"]
    assert "prompt" not in json.dumps(payload)
    assert "secret.txt" not in json.dumps(payload)


def test_independent_workspace_tasks_run_in_parallel(monkeypatch, tmp_path: Path) -> None:
    manifest_path = make_manifest(tmp_path)
    manifest_data = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    manifest_data["tasks"][0].pop("artifacts")
    manifest_data["tasks"][1].pop("depends_on")
    manifest_path.write_text(yaml.safe_dump(manifest_data), encoding="utf-8")
    active = 0
    maximum = 0
    engine_creations = 0
    engine_stops = 0

    class FakeEngine:
        def __init__(self, repo_root, config):
            nonlocal engine_creations
            engine_creations += 1

        def start_services(self):
            return None

        def stop_services(self):
            nonlocal engine_stops
            engine_stops += 1

        async def dispatch_workspace_task(self, **kwargs):
            nonlocal active, maximum
            active += 1
            maximum = max(maximum, active)
            await asyncio.sleep(0.03)
            active -= 1
            return SimpleNamespace(status="MERGE_READY", last_summary="ok", last_error="")

    monkeypatch.setattr("orch.workspace.OrchestratorEngine", FakeEngine)
    state = asyncio.run(WorkspaceRunner(manifest_path).run())

    assert state["status"] == "ready_for_review"
    assert maximum == 2
    assert engine_creations == 1 and engine_stops == 1


def test_workspace_merge_requires_prerequisites_and_merges_in_order(monkeypatch, tmp_path: Path) -> None:
    manifest_path = make_manifest(tmp_path)
    runner = WorkspaceRunner(manifest_path)
    runner.run_dir.mkdir(parents=True)
    state = {
        "version": 1,
        "run_id": runner.run_id,
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "repository_paths": {"backend": str((tmp_path / "backend").resolve())},
        "status": "ready_for_review",
        "tasks": {
            "contract": {"repository": "backend", "status": "merge_ready", "branch": f"ai/w-{runner.run_id[:8]}-contract"},
            "consumer": {"repository": "backend", "status": "merge_ready", "branch": f"ai/w-{runner.run_id[:8]}-consumer"},
        },
    }
    runner.state_path.write_text(json.dumps(state), encoding="utf-8")
    calls: list[str] = []

    class FakeManager:
        def __init__(self, *args, **kwargs):
            self.head = "initial-head"
            self.base_dir = tmp_path / "fake-worktrees"

        async def _git(self, *args):
            if args[0] == "status":
                return 0, "", ""
            if args[0] == "reset":
                self.head = args[-1]
                return 0, "", ""
            return 0, self.head, ""

        async def run_quality_checks(self, branch):
            return True, f"gate passed: {branch}"

        async def merge_branch(self, branch):
            calls.append(branch)
            self.head = f"merge-{len(calls)}"
            return True, "gate passed and merged"

    monkeypatch.setattr("orch.workspace.WorktreeManager", FakeManager)
    with pytest.raises(ValueError, match="prerequisite"):
        merge_workspace_tasks(manifest_path, runner.run_id, ["consumer"])

    messages = merge_workspace_tasks(manifest_path, runner.run_id, ["consumer", "contract"])
    assert calls == [
        f"ai/w-{runner.run_id[:8]}-contract",
        f"ai/w-{runner.run_id[:8]}-consumer",
    ]
    assert all(message.startswith("MERGED") for message in messages)


def test_workspace_merge_rolls_back_prior_local_integration_on_later_failure(monkeypatch, tmp_path: Path) -> None:
    backend = tmp_path / "backend"
    frontend = tmp_path / "frontend"
    make_repo(backend)
    make_repo(frontend)
    manifest_path = tmp_path / "orch-workspace.yaml"
    manifest_path.write_text(
        yaml.safe_dump(
            {
                "repositories": {"backend": {"path": "backend"}, "frontend": {"path": "frontend"}},
                "tasks": [
                    {"id": "api", "repository": "backend", "role": "backend", "prompt": "api"},
                    {"id": "web", "repository": "frontend", "role": "backend", "prompt": "web", "depends_on": ["api"]},
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    runner = WorkspaceRunner(manifest_path)
    runner.run_dir.mkdir(parents=True)
    state = {
        "version": 1,
        "run_id": runner.run_id,
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "repository_paths": {"backend": str(backend.resolve()), "frontend": str(frontend.resolve())},
        "status": "ready_for_review",
        "tasks": {
            "api": {"repository": "backend", "status": "merge_ready", "branch": f"ai/w-{runner.run_id[:8]}-api"},
            "web": {"repository": "frontend", "status": "merge_ready", "branch": f"ai/w-{runner.run_id[:8]}-web"},
        },
    }
    runner.state_path.write_text(json.dumps(state), encoding="utf-8")

    class FakeManager:
        def __init__(self, repo_root, **kwargs):
            self.repo = Path(repo_root).name
            self.head = f"{self.repo}-base"
            self.resets: list[str] = []
            self.base_dir = tmp_path / f"{self.repo}-worktrees"

        async def _git(self, *args):
            if args[0] == "status":
                return 0, "", ""
            if args[0] == "reset":
                self.head = args[-1]
                self.resets.append(self.head)
                return 0, "", ""
            return 0, self.head, ""

        async def run_quality_checks(self, branch):
            return True, "gate passed"

        async def merge_branch(self, branch):
            if branch.endswith("-web"):
                return False, "simulated integration conflict"
            self.head = f"{self.repo}-merge"
            return True, "merged"

    managers: dict[str, FakeManager] = {}

    def make_manager(repo_root, **kwargs):
        manager = FakeManager(repo_root, **kwargs)
        managers[manager.repo] = manager
        return manager

    monkeypatch.setattr("orch.workspace.WorktreeManager", make_manager)
    messages = merge_workspace_tasks(manifest_path, runner.run_id, ["api", "web"])

    _, _, final_state = load_run_state(manifest_path, runner.run_id)
    assert any(message.startswith("ROLLED BACK api") for message in messages)
    assert managers["backend"].head == "backend-base"
    assert managers["backend"].resets == ["backend-base"]
    assert final_state["tasks"]["api"]["status"] == "merge_ready"
    assert final_state["tasks"]["web"]["status"] == "merge_failed"


@pytest.mark.parametrize("rollback", [False, True])
def test_workspace_recovery_reconciles_interrupted_merge(tmp_path: Path, rollback: bool) -> None:
    manifest_path = make_manifest(tmp_path)
    repo = tmp_path / "backend"
    base_head = git(repo, "rev-parse", "HEAD")
    run_id = "a1b2c3d4e5f6"
    task_id = "contract"
    branch = f"ai/w-{run_id[:8]}-{task_id}"
    git(repo, "checkout", "-b", branch)
    (repo / "recovery.txt").write_text("merged before crash\n", encoding="utf-8")
    git(repo, "add", "recovery.txt")
    git(repo, "commit", "-m", "task output")
    git(repo, "checkout", "main")
    git(repo, "merge", "--no-ff", branch, "-m", f"merge: integrate {branch} via orch Merge Gate")
    merge_head = git(repo, "rev-parse", "HEAD")

    run_dir = tmp_path / ".orch" / "workspace-runs" / run_id
    run_dir.mkdir(parents=True)
    state = {
        "run_id": run_id,
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "repository_paths": {"backend": str(repo.resolve())},
        "tasks": {
            "contract": {"repository": "backend", "status": "merging", "branch": branch},
            "consumer": {"repository": "backend", "status": "pending", "branch": None},
        },
        "merge_journal": [{
            "task_id": task_id, "repository": "backend", "branch": branch,
            "original_head": base_head, "status": "started", "merge_head": None,
        }],
    }
    (run_dir / "run.json").write_text(json.dumps(state), encoding="utf-8")

    messages = recover_workspace_merge(manifest_path, run_id, rollback=rollback)

    _, _, recovered = load_run_state(manifest_path, run_id)
    if rollback:
        assert git(repo, "rev-parse", "HEAD") == base_head
        assert recovered["tasks"][task_id]["status"] == "merge_ready"
        assert any(message.startswith("ROLLED BACK contract") for message in messages)
    else:
        assert git(repo, "rev-parse", "HEAD") == merge_head
        assert recovered["tasks"][task_id]["status"] == "merged"
        assert any(message.startswith("RECOVERED contract") for message in messages)


def test_workspace_run_rejects_manifest_changes(tmp_path: Path) -> None:
    manifest_path = make_manifest(tmp_path)
    runner = WorkspaceRunner(manifest_path)
    runner.run_dir.mkdir(parents=True)
    state = {
        "run_id": runner.run_id,
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "repository_paths": {"backend": str((tmp_path / "backend").resolve())},
        "tasks": {"contract": {}, "consumer": {}},
    }
    runner.state_path.write_text(json.dumps(state), encoding="utf-8")
    manifest_path.write_text(manifest_path.read_text(encoding="utf-8") + "\n# changed after run\n", encoding="utf-8")

    with pytest.raises(ValueError, match="does not match"):
        load_run_state(manifest_path, runner.run_id)


def test_monorepo_packages_with_fan_in_and_hybrid_multi_repo(monkeypatch, tmp_path: Path) -> None:
    from orch.config import MergeGateConfig
    from orch.worktree_manager import WorktreeManager

    monorepo = tmp_path / "monorepo"
    make_repo(monorepo)
    (monorepo / ".gitignore").write_text(".orch/\n", encoding="utf-8")
    for subdir in ("packages/shared", "apps/api", "apps/web"):
        (monorepo / subdir).mkdir(parents=True)
        (monorepo / subdir / "README.md").write_text(f"{subdir}\n", encoding="utf-8")
    git(monorepo, "add", ".")
    git(monorepo, "commit", "-m", "monorepo packages")

    mobile = tmp_path / "mobile"
    make_repo(mobile)
    (mobile / ".gitignore").write_text(".orch/\n", encoding="utf-8")
    git(mobile, "add", ".gitignore")
    git(mobile, "commit", "-m", "ignore .orch")

    manifest_path = tmp_path / "orch-workspace.yaml"
    manifest_path.write_text(
        yaml.safe_dump(
            {
                "max_parallel": 4,
                "repositories": {
                    "shared": {"path": "monorepo", "subdir": "packages/shared"},
                    "api": {"path": "monorepo/apps/api"},
                    "web": {"path": "monorepo/apps/web"},
                    "mobile": {"path": "mobile"},
                },
                "tasks": [
                    {"id": "types", "repository": "shared", "role": "backend", "prompt": "define types"},
                    {"id": "api-impl", "repository": "api", "role": "backend", "prompt": "build api", "depends_on": ["types"]},
                    {"id": "web-impl", "repository": "web", "role": "backend", "prompt": "build web", "depends_on": ["types"]},
                    {
                        "id": "e2e",
                        "repository": "web",
                        "role": "backend",
                        "prompt": "run e2e across api and web",
                        "depends_on": ["api-impl", "web-impl"],
                    },
                    {"id": "mobile-sync", "repository": "mobile", "role": "backend", "prompt": "update mobile app"},
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    seen_scopes: dict[str, list[str]] = {}
    seen_merges: dict[str, list[str]] = {}
    e2e_saw_both = False

    class RealWorktreeFakeDriverEngine:
        def __init__(self, repo_root: Path, config):
            self.repo_root = repo_root
            self.manager = WorktreeManager(
                repo_root,
                merge_gate=MergeGateConfig(commands=[["python", "-c", "pass"]]),
            )

        def start_services(self):
            return None

        def stop_services(self):
            return None

        async def dispatch_workspace_task(
            self,
            *,
            task_id: str,
            agent_id: str,
            role: str,
            objective: str,
            shared_context: str = "",
            base_branch: str | None = None,
            resume_worktree: bool = False,
            merge_branches: list[str] | None = None,
            scope: list[str] | None = None,
        ):
            nonlocal e2e_saw_both
            short = task_id.split("-", 2)[-1]
            seen_scopes[short] = list(scope or [])
            seen_merges[short] = list(merge_branches or [])
            slot = await self.manager.provision_slot(
                agent_id=agent_id,
                provider="openrouter",
                requested_model="m",
                routed_model="m",
                task_id=task_id,
                mcp_url="http://127.0.0.1:8765/mcp",
                base_branch=base_branch,
                merge_branches=merge_branches,
            )
            if short == "types":
                (slot.path / "packages" / "shared" / "schema.py").write_text("SCHEMA = 1\n", encoding="utf-8")
            elif short == "api-impl":
                assert (slot.path / "packages" / "shared" / "schema.py").exists()
                (slot.path / "apps" / "api" / "endpoint.py").write_text("API = 1\n", encoding="utf-8")
            elif short == "web-impl":
                assert (slot.path / "packages" / "shared" / "schema.py").exists()
                (slot.path / "apps" / "web" / "page.tsx").write_text("export const WEB = 1;\n", encoding="utf-8")
            elif short == "e2e":
                e2e_saw_both = (
                    (slot.path / "apps" / "api" / "endpoint.py").exists()
                    and (slot.path / "apps" / "web" / "page.tsx").exists()
                )
                (slot.path / "apps" / "web" / "e2e.spec.ts").write_text("export const OK = true;\n", encoding="utf-8")
            elif short == "mobile-sync":
                (slot.path / "mobile.txt").write_text("synced\n", encoding="utf-8")
            await self.manager.commit_agent_changes(slot, f"feat: {short}", "openrouter", "m", "m", task_id)
            return SimpleNamespace(status="MERGE_READY", last_summary=f"done {short}", last_error="")

    monkeypatch.setattr("orch.workspace.OrchestratorEngine", RealWorktreeFakeDriverEngine)
    runner = WorkspaceRunner(manifest_path)
    state = asyncio.run(runner.run())

    assert state["status"] == "ready_for_review"
    assert seen_scopes["types"] == ["packages/shared"]
    assert seen_scopes["api-impl"] == ["apps/api"]
    assert seen_scopes["web-impl"] == ["apps/web"]
    assert seen_scopes["mobile-sync"] == []
    assert len(seen_merges["e2e"]) == 1
    assert e2e_saw_both is True

    # Merging monorepo fan-in tasks + external repo succeeds cleanly in topological order.
    messages = merge_workspace_tasks(manifest_path, runner.run_id, ["types", "api-impl", "web-impl", "e2e", "mobile-sync"])
    assert all(msg.startswith("MERGED") for msg in messages)
    assert (monorepo / "packages" / "shared" / "schema.py").exists()
    assert (monorepo / "apps" / "api" / "endpoint.py").exists()
    assert (monorepo / "apps" / "web" / "page.tsx").exists()
    assert (monorepo / "apps" / "web" / "e2e.spec.ts").exists()
    assert (mobile / "mobile.txt").exists()
