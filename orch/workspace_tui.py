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
    """Monitor, inspect, and integrate a persisted multi-repository workspace run."""

    CSS = """
    #workspace-status { height: 2; border: solid $accent; padding: 0 1; }
    #workspace-progress { height: 1; padding: 0 1; }
    #workspace-split { height: 1fr; }
    #workspace-summary { width: 52%; border: solid $primary; }
    #workspace-diff { width: 48%; }
    #workspace-task-details { height: 13; border: solid $secondary; padding: 0 1; }
    #workspace-diff-header { height: 2; border: solid $accent; padding: 0 1; }
    #workspace-diff-log { height: 1fr; border: solid $secondary; }
    #workspace-log { height: 8; border: solid $accent; }
    """

    BINDINGS = [
        ("ctrl+q", "quit", "Quit"),
        ("ctrl+r", "refresh_selected", "Refresh Selected"),
        ("ctrl+m", "merge_selected", "Merge Task + Prerequisites"),
    ]

    def __init__(self, manifest_path: Path, run_id: str) -> None:
        super().__init__()
        self.manifest_path = manifest_path.resolve()
        self.run_id = run_id
        self.selected_task_id: str | None = None
        self._last_state: dict[str, Any] = {}
        self._manifest: Any | None = None
        self._selected_details_text = ""

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield Static("Workspace run status", id="workspace-status", markup=False)
        yield Static("Progress: waiting for workspace state", id="workspace-progress", markup=False)
        with Horizontal(id="workspace-split"):
            with Vertical(id="workspace-summary"):
                yield DataTable(id="workspace-table")
                yield RichLog(id="workspace-log", highlight=True, markup=False)
            with Vertical(id="workspace-diff"):
                yield RichLog(id="workspace-task-details", highlight=False, markup=False)
                yield Static("Branch diff | Ctrl+R to refresh", id="workspace-diff-header", markup=False)
                yield RichLog(id="workspace-diff-log", highlight=False, markup=False)
        yield Footer()

    async def on_mount(self) -> None:
        table = self.query_one("#workspace-table", DataTable)
        table.cursor_type = "row"
        table.add_columns("Task", "Repository", "Role", "Status", "Gate", "Branch", "Result")
        self._schedule_refresh()
        self.set_interval(1.5, self._schedule_refresh)

    def _schedule_refresh(self) -> None:
        self.run_worker(self._refresh_state_async(), exclusive=True)

    async def _refresh_state_async(self) -> None:
        try:
            manifest, _run_dir, state = await asyncio.to_thread(load_run_state, self.manifest_path, self.run_id)
        except Exception as exc:
            status_widget = self.query_one("#workspace-status", Static)
            status_widget.update(f"Workspace run {self.run_id}: unable to load status ({type(exc).__name__}: {exc})")
            return
        self._apply_state(manifest, state)

    def _refresh_state(self) -> None:
        try:
            manifest, _run_dir, state = load_run_state(self.manifest_path, self.run_id)
        except Exception as exc:
            status_widget = self.query_one("#workspace-status", Static)
            status_widget.update(f"Workspace run {self.run_id}: unable to load status ({type(exc).__name__}: {exc})")
            return
        self._apply_state(manifest, state)

    def _apply_state(self, manifest: Any, state: dict[str, Any]) -> None:
        status_widget = self.query_one("#workspace-status", Static)
        progress_widget = self.query_one("#workspace-progress", Static)
        table = self.query_one("#workspace-table", DataTable)
        selected_task_id = self.selected_task_id
        self._manifest = manifest
        self._last_state = state
        tasks = state.get("tasks", {})
        statuses = [task.get("status", "unknown") for task in tasks.values()]
        total = len(statuses)
        completed = sum(status in {"merge_ready", "merged"} for status in statuses)
        running = sum(status in {"running", "merging"} for status in statuses)
        failed = sum(status in {"error", "blocked", "merge_failed"} for status in statuses)
        percent = round(completed * 100 / total) if total else 0
        status_widget.update(
            f"Run {self.run_id} | {state.get('status', 'unknown')} | "
            f"{completed}/{total} ready | {running} running | {failed} failed | "
            f"started {state.get('started_at', 'unknown')}"
        )
        bar_width = 24
        filled = round(bar_width * percent / 100)
        progress_widget.update(f"[{('#' * filled) + ('-' * (bar_width - filled))}] {percent}% complete")
        table.clear()
        for task_id, task in tasks.items():
            result = task.get("summary") or task.get("error") or task.get("merge_error") or ""
            table.add_row(
                task_id,
                task.get("repository", "—"),
                task.get("role", "—"),
                task.get("status", "unknown"),
                "passed" if task.get("gate_passed") else "pending",
                task.get("branch") or "—",
                str(result)[:100],
                key=task_id,
            )
        if selected_task_id not in tasks:
            selected_task_id = next(iter(tasks), None)
        self.selected_task_id = selected_task_id
        if selected_task_id is not None:
            row_index = list(tasks).index(selected_task_id)
            table.move_cursor(row=row_index, column=0)
        self._update_selected_details()

    async def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        if event.row_key and event.row_key.value:
            self.selected_task_id = str(event.row_key.value)
            await self.action_refresh_selected()

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.row_key and event.row_key.value:
            self.selected_task_id = str(event.row_key.value)
            self._update_selected_details()

    async def action_refresh_selected(self) -> None:
        task_id = self.selected_task_id
        if not task_id or task_id not in self._last_state.get("tasks", {}):
            return
        task_state = self._last_state["tasks"][task_id]
        header = self.query_one("#workspace-diff-header", Static)
        diff = self.query_one("#workspace-diff-log", RichLog)
        header.update(f"Branch diff: {task_id} | {task_state.get('branch') or 'no branch'}")
        diff.clear()
        branch = task_state.get("branch")
        if not branch:
            diff.write(task_state.get("error") or "This task has not created a branch yet.")
            return
        expected_branch = f"ai/w-{self.run_id[:8]}-{task_id}"
        if branch != expected_branch:
            diff.write("Stored branch name does not match the expected workspace task branch.")
            return
        manifest, _, _ = await asyncio.to_thread(load_run_state, self.manifest_path, self.run_id)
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

    def _update_selected_details(self) -> None:
        details = self.query_one("#workspace-task-details", RichLog)
        details.clear()
        task_id = self.selected_task_id
        task_state = self._last_state.get("tasks", {}).get(task_id) if task_id else None
        if not task_state:
            self._selected_details_text = "Select a task to inspect its status, dependencies, and errors."
            details.write(self._selected_details_text)
            return
        manifest_tasks = {task.id: task for task in self._manifest.tasks} if self._manifest else {}
        task = manifest_tasks.get(task_id)
        dependencies = ", ".join(task.depends_on) if task and task.depends_on else "none"
        lines = [
            f"Task: {task_id} | {task_state.get('repository', '—')} / {task_state.get('role', '—')}",
            (
                f"Status: {task_state.get('status', 'unknown')} | Merge Gate: "
                f"{'passed' if task_state.get('gate_passed') else 'pending'} | "
                f"Attempts: {task_state.get('attempts', 0)}"
            ),
            f"Branch: {task_state.get('branch') or 'not created'}",
            f"Dependencies: {dependencies}",
        ]
        if task_state.get("summary"):
            lines.append(f"Result: {task_state['summary']}")
        if task_state.get("error"):
            lines.append(f"Error: {task_state['error']}")
        if task_state.get("merge_error"):
            lines.append(f"Merge error: {task_state['merge_error']}")
        artifacts = task_state.get("artifacts") or []
        if artifacts:
            lines.append(f"Artifacts: {', '.join(str(path) for path in artifacts)}")
        self._selected_details_text = "\n".join(lines)
        details.write(self._selected_details_text)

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

