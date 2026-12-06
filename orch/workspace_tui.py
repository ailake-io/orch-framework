from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import DataTable, Footer, Header, RichLog, Static

from orch.config import load_config
from orch.worktree_manager import WorktreeManager
from orch.workspace import load_run_state, merge_workspace_tasks


class WorkspaceTUI(App):
    """Review and integrate a persisted multi-repository workspace run."""

    CSS = """
    #workspace-status { height: 3; border: solid $accent; padding: 0 1; }
    #workspace-split { height: 1fr; }
    #workspace-summary { width: 48%; border: solid $primary; }
    #workspace-diff { width: 52%; border: solid $secondary; }
    #workspace-log { height: 8; border: solid $accent; }
    """

    BINDINGS = [
        ("ctrl+q", "quit", "Quit"),
        ("ctrl+r", "refresh_selected", "Refresh Diff"),
        ("ctrl+m", "merge_selected", "Merge Task + Prerequisites"),
    ]

    def __init__(self, manifest_path: Path, run_id: str) -> None:
        super().__init__()
        self.manifest_path = manifest_path.resolve()
        self.run_id = run_id
        self.selected_task_id: str | None = None
        self._last_state: dict[str, Any] = {}

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield Static("Workspace run status", id="workspace-status", markup=False)
        with Horizontal(id="workspace-split"):
            with Vertical(id="workspace-summary"):
                yield DataTable(id="workspace-table")
                yield RichLog(id="workspace-log", highlight=True, markup=False)
            with Vertical(id="workspace-diff"):
                yield Static("Select a task to inspect its branch diff", id="workspace-diff-header", markup=False)
                yield RichLog(id="workspace-diff-log", highlight=False, markup=False)
        yield Footer()

    async def on_mount(self) -> None:
        table = self.query_one("#workspace-table", DataTable)
        table.cursor_type = "row"
        table.add_columns("Task", "Repository", "Status", "Gate", "Branch", "Result")
        self._refresh_state()
        self.set_interval(1.5, self._refresh_state)

    def _refresh_state(self) -> None:
        status_widget = self.query_one("#workspace-status", Static)
        table = self.query_one("#workspace-table", DataTable)
        try:
            _manifest, _run_dir, state = load_run_state(self.manifest_path, self.run_id)
        except Exception as exc:
            status_widget.update(f"Workspace run {self.run_id}: unable to load status ({type(exc).__name__}: {exc})")
            return
        self._last_state = state
        status_widget.update(
            f"Run {self.run_id} | {state['status']} | started {state.get('started_at', '')}"
        )
        table.clear()
        for task_id, task in state["tasks"].items():
            result = task.get("summary") or task.get("error") or task.get("merge_error") or ""
            table.add_row(
                task_id,
                task["repository"],
                task["status"],
                "passed" if task.get("gate_passed") else "pending",
                task.get("branch") or "—",
                result[:100],
                key=task_id,
            )
        if self.selected_task_id not in state["tasks"]:
            self.selected_task_id = next(iter(state["tasks"]), None)

    async def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        if event.row_key and event.row_key.value:
            self.selected_task_id = str(event.row_key.value)
            await self.action_refresh_selected()

    async def action_refresh_selected(self) -> None:
        task_id = self.selected_task_id
        if not task_id or task_id not in self._last_state.get("tasks", {}):
            return
        task_state = self._last_state["tasks"][task_id]
        header = self.query_one("#workspace-diff-header", Static)
        diff = self.query_one("#workspace-diff-log", RichLog)
        header.update(f"{task_id} | {task_state['repository']} | {task_state.get('branch') or 'no branch'}")
        diff.clear()
        branch = task_state.get("branch")
        if not branch:
            diff.write(task_state.get("error") or "This task has not created a branch yet.")
            return
        expected_branch = f"ai/w-{self.run_id[:8]}-{task_id}"
        if branch != expected_branch:
            diff.write("Stored branch name does not match the expected workspace task branch.")
            return
        manifest, _, _ = load_run_state(self.manifest_path, self.run_id)
        repo_root = manifest.repository_path(self.manifest_path, task_state["repository"])
        config = load_config(repo_root)
        manager = WorktreeManager(
            repo_root,
            pool_size=config.deployment.worktree_pool_size,
            merge_gate=config.merge_gate,
            require_merge_gate=config.security.require_merge_gate,
            blocked_commands=config.security.blocked_commands,
        )
        try:
            diff_text = await manager.get_branch_diff(branch)
        except Exception as exc:
            diff_text = f"Unable to inspect branch: {type(exc).__name__}: {exc}"
        diff.write(diff_text)

    async def action_merge_selected(self) -> None:
        task_id = self.selected_task_id
        if not task_id:
            return
        log = self.query_one("#workspace-log", RichLog)
        try:
            manifest, _, state = load_run_state(self.manifest_path, self.run_id)
            selected: list[str] = []
            visited: set[str] = set()

            def include_dependencies(current: str) -> None:
                if current in visited:
                    return
                visited.add(current)
                task = next(item for item in manifest.tasks if item.id == current)
                for dependency in task.depends_on:
                    if state["tasks"][dependency]["status"] != "merged":
                        include_dependencies(dependency)
                if state["tasks"][current]["status"] != "merged":
                    selected.append(current)

            include_dependencies(task_id)
            if not selected:
                log.write(f"{task_id} and its prerequisites are already merged.")
                return
            messages = await asyncio.to_thread(merge_workspace_tasks, self.manifest_path, self.run_id, selected)
            for message in messages:
                log.write(message)
            self._refresh_state()
            await self.action_refresh_selected()
        except Exception as exc:
            log.write(f"Merge failed: {type(exc).__name__}: {exc}")

