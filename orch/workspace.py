from __future__ import annotations

import asyncio
import hashlib
import json
import re
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from orch.config import OrchConfig, load_config
from orch.router import OrchestratorEngine
from orch.security import PathJail, SecretRedactor, sanitized_process_environment
from orch.worktree_manager import WorktreeManager

MAX_ARTIFACT_BYTES = 128 * 1024
MAX_SHARED_CONTEXT_BYTES = 512 * 1024


class WorkspaceRepository(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str

    @field_validator("path")
    @classmethod
    def validate_path(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("repository path must not be empty")
        return value


class WorkspaceTask(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    repository: str
    role: str
    prompt: str
    depends_on: list[str] = Field(default_factory=list)
    artifacts: list[str] = Field(default_factory=list)

    @field_validator("id")
    @classmethod
    def validate_id(cls, value: str) -> str:
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,31}", value):
            raise ValueError("task id must be 1-32 letters, numbers, underscores, or hyphens")
        return value

    @field_validator("prompt", "role", "repository")
    @classmethod
    def validate_nonempty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("value must not be empty")
        return value.strip()

    @field_validator("artifacts")
    @classmethod
    def validate_artifacts(cls, values: list[str]) -> list[str]:
        if len(values) > 20:
            raise ValueError("a task cannot declare more than 20 artifacts")
        if len(values) != len(set(values)):
            raise ValueError("artifact paths must be unique within a task")
        for value in values:
            path = PurePosixPath(value)
            if (
                not value
                or "\\" in value
                or "\x00" in value
                or path.is_absolute()
                or not path.parts
                or any(part in {"", ".", ".."} for part in path.parts)
            ):
                raise ValueError(f"artifact path must be a safe relative path: {value!r}")
        return values


class WorkspaceManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: int = 1
    max_parallel: int = Field(default=4, ge=1, le=32)
    repositories: dict[str, WorkspaceRepository]
    tasks: list[WorkspaceTask]

    @model_validator(mode="after")
    def validate_graph(self) -> WorkspaceManifest:
        if self.version != 1:
            raise ValueError(f"unsupported workspace manifest version: {self.version}")
        repo_ids = set(self.repositories)
        for repo_id in repo_ids:
            if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,31}", repo_id):
                raise ValueError(f"invalid repository id: {repo_id!r}")
        task_ids = [task.id for task in self.tasks]
        if not task_ids:
            raise ValueError("workspace must define at least one task")
        if len(task_ids) > 100:
            raise ValueError("workspace cannot define more than 100 tasks")
        if len(task_ids) != len(set(task_ids)):
            raise ValueError("task ids must be unique")
        known_tasks = set(task_ids)
        by_id = {task.id: task for task in self.tasks}
        for task in self.tasks:
            if task.repository not in repo_ids:
                raise ValueError(f"task '{task.id}' references unknown repository '{task.repository}'")
            if len(task.depends_on) != len(set(task.depends_on)):
                raise ValueError(f"task '{task.id}' has duplicate dependencies")
            for dependency in task.depends_on:
                if dependency == task.id:
                    raise ValueError(f"task '{task.id}' cannot depend on itself")
                if dependency not in known_tasks:
                    raise ValueError(f"task '{task.id}' references unknown dependency '{dependency}'")
            same_repo_dependencies = [
                dependency
                for dependency in task.depends_on
                if by_id[dependency].repository == task.repository
            ]
            if len(same_repo_dependencies) > 1:
                raise ValueError(
                    f"task '{task.id}' can depend on at most one direct task in the same repository; "
                    "chain same-repository dependencies or combine their changes first"
                )

        state: dict[str, int] = {}

        def visit(task_id: str) -> None:
            if state.get(task_id) == 1:
                raise ValueError(f"workspace task dependency cycle includes '{task_id}'")
            if state.get(task_id) == 2:
                return
            state[task_id] = 1
            for dependency in by_id[task_id].depends_on:
                visit(dependency)
            state[task_id] = 2

        for task_id in task_ids:
            visit(task_id)
        return self

    @classmethod
    def load(cls, path: Path) -> WorkspaceManifest:
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError) as exc:
            raise ValueError(f"cannot read workspace manifest '{path}': {exc}") from exc
        if not isinstance(raw, dict):
            raise ValueError("workspace manifest must be a YAML mapping")
        return cls.model_validate(raw)

    def repository_path(self, manifest_path: Path, repository: str) -> Path:
        configured = Path(self.repositories[repository].path).expanduser()
        return (manifest_path.parent / configured).resolve()

    def topological_tasks(self, selected: set[str] | None = None) -> list[WorkspaceTask]:
        by_id = {task.id: task for task in self.tasks}
        result: list[WorkspaceTask] = []
        seen: set[str] = set()

        def visit(task_id: str) -> None:
            if task_id in seen:
                return
            seen.add(task_id)
            for dependency in by_id[task_id].depends_on:
                visit(dependency)
            if selected is None or task_id in selected:
                result.append(by_id[task_id])

        for task in self.tasks:
            visit(task.id)
        return result


class WorkspaceRunner:
    """Executes a declared task DAG across isolated repository worktrees."""

    def __init__(self, manifest_path: Path, manifest: WorkspaceManifest | None = None) -> None:
        self.manifest_path = manifest_path.resolve()
        self.manifest = manifest or WorkspaceManifest.load(self.manifest_path)
        self.run_id = uuid.uuid4().hex[:12]
        self.run_dir = _state_directory(self.manifest_path, self.run_id)
        self.state_path = self.run_dir / "run.json"
        self._configs: dict[str, OrchConfig] = {}
        self._repo_semaphores: dict[str, asyncio.Semaphore] = {}
        self._global_semaphore = asyncio.Semaphore(self.manifest.max_parallel)
        self._state: dict[str, Any] = {
            "version": 1,
            "run_id": self.run_id,
            "manifest": str(self.manifest_path),
            "manifest_sha256": hashlib.sha256(self.manifest_path.read_bytes()).hexdigest(),
            "repository_paths": {
                repository_id: str(self.manifest.repository_path(self.manifest_path, repository_id))
                for repository_id in self.manifest.repositories
            },
            "status": "running",
            "started_at": _now(),
            "finished_at": None,
            "tasks": {},
        }

    def validate_environment(self) -> None:
        canonical_paths: set[Path] = set()
        for repository_id in self.manifest.repositories:
            repo_root = self.manifest.repository_path(self.manifest_path, repository_id)
            if not repo_root.is_dir():
                raise ValueError(f"repository '{repository_id}' does not exist: {repo_root}")
            if repo_root in canonical_paths:
                raise ValueError(f"repository path is listed more than once: {repo_root}")
            canonical_paths.add(repo_root)
            result = subprocess.run(
                ["git", "rev-parse", "--show-toplevel"],
                cwd=repo_root,
                env=sanitized_process_environment(),
                text=True,
                capture_output=True,
                check=False,
            )
            if result.returncode != 0 or Path(result.stdout.strip()).resolve() != repo_root:
                raise ValueError(f"repository '{repository_id}' must point to the Git repository root: {repo_root}")
            head_result = subprocess.run(
                ["git", "rev-parse", "--verify", "HEAD"],
                cwd=repo_root,
                env=sanitized_process_environment(),
                text=True,
                capture_output=True,
                check=False,
            )
            if head_result.returncode != 0:
                raise ValueError(f"repository '{repository_id}' needs an initial Git commit before workspace tasks can run")
            config = load_config(repo_root)
            for task in self.manifest.tasks:
                if task.repository == repository_id and task.role not in config.routing_policy.roles:
                    raise ValueError(
                        f"task '{task.id}' uses role '{task.role}', which is not configured in {repo_root / 'agents.yaml'}"
                    )
            self._configs[repository_id] = config
            self._repo_semaphores[repository_id] = asyncio.Semaphore(
                max(1, config.deployment.worktree_pool_size)
            )

    async def run(self) -> dict[str, Any]:
        self.validate_environment()
        if self.run_dir.exists():
            raise ValueError(f"workspace run directory already exists: {self.run_dir}")
        self.run_dir.mkdir(parents=True, exist_ok=True)
        for task in self.manifest.tasks:
            self._state["tasks"][task.id] = {
                "repository": task.repository,
                "role": task.role,
                "status": "pending",
                "branch": None,
                "worktree": None,
                "gate_passed": False,
                "summary": "",
                "error": "",
                "artifacts": [],
                "merge_error": "",
            }
        self._save_state()

        pending = {task.id for task in self.manifest.tasks}
        task_by_id = {task.id: task for task in self.manifest.tasks}
        while pending:
            progressed = False
            for task_id in tuple(pending):
                task = task_by_id[task_id]
                dependencies = [self._state["tasks"][item]["status"] for item in task.depends_on]
                if any(status in {"error", "blocked"} for status in dependencies):
                    task_state = self._state["tasks"][task_id]
                    task_state["status"] = "blocked"
                    task_state["error"] = "A prerequisite task did not pass its Merge Gate."
                    pending.remove(task_id)
                    progressed = True
            if progressed:
                self._save_state()
            ready = [
                task_by_id[task_id]
                for task_id in pending
                if all(self._state["tasks"][dep]["status"] == "merge_ready" for dep in task_by_id[task_id].depends_on)
            ]
            if not ready:
                if pending:
                    # The manifest validator prevents cycles; this covers unexpected task-state corruption.
                    for task_id in pending:
                        self._state["tasks"][task_id]["status"] = "blocked"
                        self._state["tasks"][task_id]["error"] = "Prerequisites are not in a runnable state."
                    pending.clear()
                    self._save_state()
                break
            for task in ready:
                pending.remove(task.id)
                self._state["tasks"][task.id]["status"] = "running"
            self._save_state()
            outcomes = await asyncio.gather(*(self._execute_task(task) for task in ready), return_exceptions=True)
            for task, outcome in zip(ready, outcomes):
                task_state = self._state["tasks"][task.id]
                if isinstance(outcome, BaseException):
                    task_state["status"] = "error"
                    task_state["error"] = f"{type(outcome).__name__}: {outcome}"
                else:
                    task_state.update(outcome)
            self._save_state()

        statuses = {item["status"] for item in self._state["tasks"].values()}
        self._state["status"] = "ready_for_review" if statuses == {"merge_ready"} else "completed_with_failures"
        self._state["finished_at"] = _now()
        self._save_state()
        return self._state

    async def _execute_task(self, task: WorkspaceTask) -> dict[str, Any]:
        repo_root = self.manifest.repository_path(self.manifest_path, task.repository)
        task_state = self._state["tasks"][task.id]
        agent_id = f"w-{self.run_id[:8]}-{task.id}"
        task_state["branch"] = f"ai/{agent_id}"
        task_state["worktree"] = str(repo_root / ".orch" / "worktrees" / agent_id)
        self._save_state()
        context = self._dependency_context(task)
        objective = task.prompt
        same_repo_dependencies = [
            dependency
            for dependency in task.depends_on
            if next(item for item in self.manifest.tasks if item.id == dependency).repository == task.repository
        ]
        base_branch = (
            self._state["tasks"][same_repo_dependencies[0]]["branch"] if same_repo_dependencies else None
        )
        async with self._global_semaphore, self._repo_semaphores[task.repository]:
            config = self._configs[task.repository]
            # Workspace tasks can run concurrently within a repo. Each engine
            # receives an ephemeral MCP port instead of contending for 8765.
            config.deployment.mcp_port = 0
            engine = OrchestratorEngine(repo_root=repo_root, config=config)
            engine.start_services()
            try:
                node = await engine.dispatch_workspace_task(
                    task_id=f"ws-{self.run_id}-{task.id}",
                    agent_id=agent_id,
                    role=task.role,
                    objective=objective,
                    shared_context=context,
                    base_branch=base_branch,
                )
            finally:
                engine.stop_services()
        if node.status != "MERGE_READY":
            return {
                "status": "error",
                "gate_passed": False,
                "summary": node.last_summary,
                "error": node.last_error or node.status,
            }
        artifacts = self._collect_artifacts(task, Path(task_state["worktree"]))
        return {
            "status": "merge_ready",
            "gate_passed": True,
            "summary": node.last_summary,
            "error": "",
            "artifacts": artifacts,
        }

    def _dependency_context(self, task: WorkspaceTask) -> str:
        parts: list[str] = []
        total_bytes = 0
        for dependency_id in task.depends_on:
            dep_state = self._state["tasks"][dependency_id]
            for relative in dep_state.get("artifacts", []):
                artifact_path = (self.run_dir / relative).resolve()
                try:
                    artifact_path.relative_to(self.run_dir.resolve())
                except ValueError:
                    continue
                if not artifact_path.is_file() or artifact_path.stat().st_size > MAX_ARTIFACT_BYTES:
                    continue
                content = artifact_path.read_text(encoding="utf-8", errors="replace")
                encoded_size = len(content.encode("utf-8"))
                if total_bytes + encoded_size > MAX_SHARED_CONTEXT_BYTES:
                    parts.append("[remaining dependency artifacts omitted: shared context size limit reached]")
                    return "\n\n".join(parts)
                total_bytes += encoded_size
                parts.append(f"--- Artifact from prerequisite task {dependency_id}: {relative} ---\n{content}")
        if not parts:
            return ""
        return "\n\n".join(parts)

    def _collect_artifacts(self, task: WorkspaceTask, worktree: Path) -> list[str]:
        if not task.artifacts:
            return []
        jail = PathJail(worktree)
        redactor = SecretRedactor()
        collected: list[str] = []
        for relative in task.artifacts:
            source = jail.resolve_safe(relative)
            if not source.is_file() or source.stat().st_size > MAX_ARTIFACT_BYTES:
                raise ValueError(f"declared artifact is missing, not a regular file, or exceeds 128 KiB: {relative}")
            content = source.read_text(encoding="utf-8")
            clean_content, _ = redactor.redact(content)
            relative_target = Path("artifacts") / task.id / Path(*PurePosixPath(relative).parts)
            target = self.run_dir / relative_target
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                target.resolve().relative_to(self.run_dir.resolve())
            except ValueError as exc:
                raise ValueError(f"artifact output escapes workspace state directory: {relative}") from exc
            target.write_text(clean_content, encoding="utf-8")
            collected.append(relative_target.as_posix())
        return collected

    def _save_state(self) -> None:
        if not self.run_dir.exists():
            return
        temporary = self.state_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(self._state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temporary.replace(self.state_path)


def load_run_state(manifest_path: Path, run_id: str) -> tuple[WorkspaceManifest, Path, dict[str, Any]]:
    if not re.fullmatch(r"[a-f0-9]{12}", run_id):
        raise ValueError("run id must be the 12-character id printed by 'orch workspace run'")
    manifest_path = manifest_path.resolve()
    manifest = WorkspaceManifest.load(manifest_path)
    run_dir = _state_directory(manifest_path, run_id)
    state_path = run_dir / "run.json"
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot load workspace run '{run_id}': {exc}") from exc
    current_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    current_repositories = {
        repository_id: str(manifest.repository_path(manifest_path, repository_id))
        for repository_id in manifest.repositories
    }
    if (
        state.get("run_id") != run_id
        or state.get("manifest_sha256") != current_hash
        or state.get("repository_paths") != current_repositories
        or set(state.get("tasks", {})) != {task.id for task in manifest.tasks}
    ):
        raise ValueError("workspace run does not match the current manifest")
    return manifest, run_dir, state


def merge_workspace_tasks(manifest_path: Path, run_id: str, task_ids: list[str]) -> list[str]:
    manifest, _run_dir, state = load_run_state(manifest_path, run_id)
    selected = set(task_ids)
    if not selected:
        raise ValueError("select at least one task to merge")
    unknown = selected - {task.id for task in manifest.tasks}
    if unknown:
        raise ValueError(f"unknown task id(s): {', '.join(sorted(unknown))}")
    if len(selected) != len(task_ids):
        raise ValueError("task ids must be unique")
    for task_id in selected:
        if state["tasks"][task_id]["status"] not in {"merge_ready", "merge_failed"}:
            raise ValueError(f"task '{task_id}' is not ready for merge")
    by_id = {task.id: task for task in manifest.tasks}
    for task_id in selected:
        for dependency in by_id[task_id].depends_on:
            if state["tasks"][dependency]["status"] != "merged" and dependency not in selected:
                raise ValueError(f"merge prerequisite '{dependency}' first or include it in this merge selection")

    configs: dict[str, OrchConfig] = {}
    managers: dict[str, WorktreeManager] = {}
    for task in manifest.topological_tasks(selected):
        repo_id = task.repository
        if repo_id not in managers:
            repo_root = manifest.repository_path(manifest_path.resolve(), repo_id)
            config = load_config(repo_root)
            configs[repo_id] = config
            managers[repo_id] = WorktreeManager(
                repo_root,
                pool_size=config.deployment.worktree_pool_size,
                merge_gate=config.merge_gate,
                require_merge_gate=config.security.require_merge_gate,
                blocked_commands=config.security.blocked_commands,
            )
    messages: list[str] = []
    for task in manifest.topological_tasks(selected):
        task_state = state["tasks"][task.id]
        branch = task_state.get("branch")
        expected_agent_id = f"w-{run_id[:8]}-{task.id}"
        if branch != f"ai/{expected_agent_id}":
            raise ValueError(f"stored branch for task '{task.id}' does not match the expected workspace branch")
        try:
            passed, detail = asyncio.run(managers[task.repository].merge_branch(branch))
        except Exception as exc:
            passed, detail = False, f"{type(exc).__name__}: {exc}"
        if passed:
            task_state["status"] = "merged"
            task_state["merge_error"] = ""
            messages.append(f"MERGED {task.id} ({task.repository}) {branch}: {detail}")
        else:
            task_state["status"] = "merge_failed"
            task_state["merge_error"] = detail
            messages.append(f"MERGE FAILED {task.id} ({task.repository}) {branch}: {detail}")
            break
        _save_external_state(manifest_path, run_id, state)
    statuses = {item["status"] for item in state["tasks"].values()}
    state["status"] = "merged" if statuses == {"merged"} else "partial" if "merged" in statuses else "ready_for_review"
    _save_external_state(manifest_path, run_id, state)
    return messages


def _save_external_state(manifest_path: Path, run_id: str, state: dict[str, Any]) -> None:
    state_path = _state_directory(manifest_path.resolve(), run_id) / "run.json"
    temporary = state_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(state_path)


def render_workspace_status(state: dict[str, Any]) -> str:
    lines = [f"Workspace run {state['run_id']} — {state['status']}"]
    for task_id, task in state["tasks"].items():
        branch = task.get("branch") or "(branch not created)"
        lines.append(
            f"- {task_id} [{task['repository']}/{task['role']}]: {task['status']} — {branch}"
        )
        if task.get("summary"):
            lines.append(f"  Result: {task['summary']}")
        if task.get("error"):
            lines.append(f"  Error: {task['error']}")
        if task.get("merge_error"):
            lines.append(f"  Merge: {task['merge_error']}")
        if task.get("artifacts"):
            lines.append(f"  Artifacts: {', '.join(task['artifacts'])}")
    return "\n".join(lines)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _state_directory(manifest_path: Path, run_id: str) -> Path:
    base = manifest_path.resolve().parent
    orch_dir = base / ".orch"
    state_root = orch_dir / "workspace-runs"
    for candidate in (orch_dir, state_root):
        if candidate.is_symlink():
            raise ValueError(f"workspace state directory must not be a symlink: {candidate}")
    resolved = state_root.resolve()
    try:
        resolved.relative_to(base)
    except ValueError as exc:
        raise ValueError("workspace state directory escapes the manifest directory") from exc
    return resolved / run_id
