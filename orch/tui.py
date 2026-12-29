from __future__ import annotations

from datetime import datetime
from typing import Any

from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import DataTable, Footer, Header, Input, RichLog, Static, TabbedContent, TabPane

from orch.router import OrchestratorEngine


class OrchTUI(App):
    """Unified single-terminal control plane for multi-provider AI development."""

    CSS = """
    Screen {
        layout: vertical;
    }
    #session-status {
        height: 1;
        padding: 0 1;
        background: $surface;
    }
    #agents-table {
        height: 9;
        border: solid $accent;
    }
    #main-split {
        height: 1fr;
    }
    #left-pane {
        width: 52%;
        border: solid $primary;
    }
    #right-pane {
        width: 48%;
        border: solid $secondary;
    }
    #command-input {
        dock: bottom;
        height: 3;
    }
    """

    BINDINGS = [
        ("ctrl+q", "quit", "Quit"),
        ("ctrl+r", "refresh_diff", "Refresh Diff"),
        ("ctrl+m", "merge_selected", "Merge Selected"),
    ]

    def __init__(
        self,
        engine: OrchestratorEngine,
        initial_prompt: str | None = None,
        initial_parallel: bool = False,
    ) -> None:
        super().__init__()
        self.engine = engine
        self.initial_prompt = initial_prompt
        self.initial_parallel = initial_parallel
        self.selected_agent_id: str = next(iter(engine.agents.keys()), "backend")

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield Static("Session ready", id="session-status", markup=False)
        yield DataTable(id="agents-table")
        with Horizontal(id="main-split"):
            with Vertical(id="left-pane"):
                with TabbedContent():
                    with TabPane("Blackboard & Locks", id="tab-bb"):
                        yield RichLog(id="blackboard-log", highlight=True, markup=True)
                    with TabPane("Model History", id="tab-hist"):
                        yield RichLog(id="history-log", highlight=True, markup=True)
            with Vertical(id="right-pane"):
                yield Static("Diff & Git Trailers Inspector (Ctrl+M to Merge)", id="diff-header")
                yield RichLog(id="diff-view", highlight=True, markup=False)
        yield Input(
            placeholder="Command: /task <prompt> | @<agent> <msg> | /gate | /merge | /sync | /cancel | /history",
            id="command-input",
        )
        yield Footer()

    async def on_mount(self) -> None:
        table = self.query_one("#agents-table", DataTable)
        table.cursor_type = "row"
        table.add_columns("Agent", "Role", "Provider", "Auth", "Model", "Status", "Tokens (Cached)", "Cost ($)")
        self._refresh_agents_table()

        self.engine.start_services()
        self.run_worker(self._listen_events(), exclusive=False)
        self.set_interval(1.5, self._refresh_agents_table)

        bb = self.query_one("#blackboard-log", RichLog)
        bb.write(f"[bold green]MCP Blackboard active at {self.engine.mcp.url}[/bold green]")

        if self.initial_prompt:
            mode_note = " (parallel DAG)" if self.initial_parallel else ""
            bb.write(f"[bold cyan]Dispatching task{mode_note}:[/bold cyan] {self.initial_prompt}")
            self.run_worker(
                self.engine.dispatch_prompt(self.initial_prompt, parallel=self.initial_parallel),
                exclusive=False,
            )

    def _refresh_agents_table(self) -> None:
        status_bar = self.query_one("#session-status", Static)
        total_cost = self.engine.total_cost_usd()
        budget = self.engine.config.routing_policy.max_cost_usd
        budget_text = f" / ${budget:.4f} cap" if budget is not None else ""
        active = sum(
            1 for n in self.engine.agents.values() if n.status in {"WORKING", "QUEUED", "ESCALATING"}
        )
        status_bar.update(
            f"Session {self.engine.session_id} | Active: {active}/{len(self.engine.agents)} | "
            f"Cost: ${total_cost:.4f} (planner ${self.engine.planner_cost_usd:.4f}){budget_text}"
        )

        table = self.query_one("#agents-table", DataTable)
        table.clear()
        for node in self.engine.agents.values():
            tok_str = f"{node.tokens_total} ({node.cached_tokens})"
            table.add_row(
                node.agent_id,
                node.role,
                node.provider,
                node.auth_mode,
                node.model,
                node.status,
                tok_str,
                f"${node.cost_usd:.4f}",
                key=node.agent_id,
            )

    async def _listen_events(self) -> None:
        q = self.engine.store.subscribe()
        bb = self.query_one("#blackboard-log", RichLog)
        hist = self.query_one("#history-log", RichLog)
        try:
            while True:
                evt: dict[str, Any] = await q.get()
                ts = datetime.now().strftime("%H:%M:%S")
                etype = evt.get("event_type", "event")
                agent = evt.get("agent_id", "system")

                if etype == "history_recorded":
                    hist.write(
                        f"[bold]{ts}[/bold] [{evt.get('provider')}/{evt.get('routed_model')}] "
                        f"([cyan]{agent}[/cyan]): {evt.get('summary')} (${evt.get('cost_usd', 0.0):.4f})"
                    )
                else:
                    payload = evt.get("payload") or {}
                    detail = payload.get("error") or payload.get("summary") or payload or evt.get("file_path") or ""
                    color = "red" if etype in {"turn_failed", "dispatch_failed", "turn_rejected"} else "yellow"
                    bb.write(f"[dim]{ts}[/dim] [bold {color}]{etype}[/bold {color}] ([cyan]{agent}[/cyan]): {detail}")
                self._refresh_agents_table()
        finally:
            self.engine.store.unsubscribe(q)

    async def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        if event.row_key and event.row_key.value:
            self.selected_agent_id = str(event.row_key.value)
            await self.action_refresh_diff()

    async def action_refresh_diff(self) -> None:
        node = self.engine.agents.get(self.selected_agent_id)
        if not node:
            return
        header = self.query_one("#diff-header", Static)
        header.update(f"Branch: {node.branch} | Model: {node.provider}/{node.model} (Ctrl+M to Merge)")
        diff_text = await self.engine.wt_manager.get_branch_diff(node.branch)
        diff_view = self.query_one("#diff-view", RichLog)
        diff_view.clear()
        diff_view.write(diff_text)

    async def action_merge_selected(self) -> None:
        node = self.engine.agents.get(self.selected_agent_id)
        if not node:
            return
        bb = self.query_one("#blackboard-log", RichLog)
        ok, msg = await self.engine.merge_agent_branch(node.agent_id)
        if ok:
            bb.write(f"[bold green]Merge Gate passed for {node.branch}:[/bold green] {msg}")
        else:
            bb.write(f"[bold red]Merge blocked/failed on {node.branch}:[/bold red] {msg}")
        self._refresh_agents_table()

    async def action_run_gate(self, agent_id: str) -> None:
        node = self.engine.agents.get(agent_id)
        bb = self.query_one("#blackboard-log", RichLog)
        if not node:
            bb.write(f"[red]Unknown agent '{agent_id}'[/red]")
            return
        if node.status in {"WORKING", "QUEUED", "PAUSED", "ESCALATING"}:
            bb.write(f"[red]Cannot run Merge Gate while {agent_id} is {node.status}[/red]")
            return
        if not node.gate_failed:
            bb.write(f"[yellow]No failed Merge Gate to retry for {agent_id}[/yellow]")
            return

        passed, detail = await self.engine.wt_manager.run_quality_checks(node.branch)
        node.gate_failed = not passed
        node.status = "MERGE_READY" if passed else "ERROR"
        node.last_error = "" if passed else detail
        event_type = "merge_gate_passed" if passed else "merge_gate_failed"
        self.engine.store.publish_event(
            agent_id=node.agent_id,
            provider=node.provider,
            model=node.model,
            event_type=event_type,
            payload={"summary": detail, **({"error": detail} if not passed else {})},
        )
        color = "green" if passed else "red"
        bb.write(f"[bold {color}]{event_type} for {node.branch}:[/bold {color}] {detail}")
        self._refresh_agents_table()

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        raw = event.value.strip()
        event.input.value = ""
        if not raw:
            return

        bb = self.query_one("#blackboard-log", RichLog)

        if raw.startswith("/task "):
            goal = raw[6:].strip()
            parallel = False
            if goal.startswith("--parallel "):
                parallel = True
                goal = goal[len("--parallel "):].strip()
            bb.write(f"[bold cyan]New Task{' (parallel DAG)' if parallel else ''}:[/bold cyan] {goal}")
            self.run_worker(self.engine.dispatch_prompt(goal, parallel=parallel), exclusive=False)

        elif raw.startswith("@"):
            parts = raw[1:].split(" ", 1)
            target_id = parts[0]
            msg = parts[1] if len(parts) > 1 else ""
            node = self.engine.agents.get(target_id)
            if node and msg:
                bb.write(f"[bold magenta]Directive -> @{target_id}:[/bold magenta] {msg}")
                self.run_worker(
                    self.engine.run_agent_turn(node, extra_instruction=msg, continue_session=True),
                    exclusive=False,
                )
            else:
                bb.write(f"[red]Unknown agent '@{target_id}'[/red]")

        elif raw.startswith("/model "):
            _, agent_id, model_name = (raw.split(" ", 2) + ["", ""])[:3]
            node = self.engine.agents.get(agent_id)
            if node and model_name:
                self.engine.config.hot_swap_role(node.role, model=model_name)
                node.model = model_name
                bb.write(f"[green]Hot-swapped {agent_id} model -> {model_name}[/green]")
                self._refresh_agents_table()

        elif raw.startswith("/switch "):
            _, agent_id, prov, model_name = (raw.split(" ", 3) + ["", "", ""])[:4]
            node = self.engine.agents.get(agent_id)
            if node and prov and model_name:
                self.engine.config.hot_swap_role(node.role, provider=prov, model=model_name)
                node.provider = prov
                node.model = model_name
                bb.write(f"[green]Switched {agent_id} -> {prov}/{model_name}[/green]")
                self._refresh_agents_table()

        elif raw.startswith("/pin-all "):
            _, prov, model_name = (raw.split(" ", 2) + ["", ""])[:3]
            if prov and model_name:
                self.engine.config.pin_all(prov, model_name)
                for n in self.engine.agents.values():
                    n.provider = prov
                    n.model = model_name
                bb.write(f"[yellow]Pinned all agents to {prov}/{model_name}[/yellow]")
                self._refresh_agents_table()

        elif raw.startswith("/pause "):
            agent_id = raw.split(" ", 1)[1].strip()
            if agent_id in self.engine.agents:
                self.engine.agents[agent_id].paused = True
                bb.write(f"[yellow]Paused {agent_id}[/yellow]")

        elif raw.startswith("/resume "):
            agent_id = raw.split(" ", 1)[1].strip()
            if agent_id in self.engine.agents:
                self.engine.agents[agent_id].paused = False
                bb.write(f"[green]Resumed {agent_id}[/green]")

        elif raw.startswith("/cancel "):
            agent_id = raw.split(" ", 1)[1].strip()
            if self.engine.cancel_agent(agent_id):
                bb.write(f"[yellow]Cancellation requested for {agent_id}[/yellow]")
            else:
                bb.write(f"[red]No active turn to cancel for '{agent_id}'[/red]")

        elif raw == "/history" or raw.startswith("/history "):
            tokens = raw.split()[1:]
            filters: dict[str, Any] = {}
            for tok in tokens:
                key, sep, val = tok.partition("=")
                if not sep or not val:
                    continue
                if key == "agent":
                    filters["agent_id"] = val
                elif key in {"provider", "model", "status"}:
                    filters[key] = val
                elif key == "file":
                    filters["file_path"] = val
                elif key == "session":
                    filters["session_id"] = val
            tabs = self.query_one(TabbedContent)
            tabs.active = "tab-hist"
            hist = self.query_one("#history-log", RichLog)
            rows = self.engine.store.query_history(limit=30, **filters)
            hist.clear()
            if not rows:
                hist.write("[dim]No matching history entries.[/dim]")
            else:
                for item in rows:
                    parent = f" parent=#{item['parent_event_id']}" if item.get("parent_event_id") is not None else ""
                    hist.write(
                        f"[bold]#{item['event_id']}[/bold] [{item['provider']}/{item['routed_model']}] "
                        f"([cyan]{item['agent_id']}[/cyan]{parent}): {item['summary']} (${item['cost_usd']:.4f})"
                    )
            bb.write(f"[dim]Loaded {len(rows)} history entries (filters={filters or 'none'})[/dim]")

        elif raw == "/sync" or raw.startswith("/sync "):
            target = raw.split(" ", 1)[1].strip() if " " in raw else ""
            agent_ids = [target] if target else None
            results = await self.engine.sync_peer_worktrees(agent_ids=agent_ids)
            if not results:
                bb.write("[dim]No peer worktrees require sync.[/dim]")
            else:
                for aid, (ok, detail) in results.items():
                    color = "green" if ok else "red"
                    bb.write(f"[bold {color}]sync {aid}:[/bold {color}] {detail}")
            self._refresh_agents_table()

        elif raw.startswith("/merge "):
            self.selected_agent_id = raw.split(" ", 1)[1].strip()
            await self.action_merge_selected()

        elif raw.startswith("/gate "):
            await self.action_run_gate(raw.split(" ", 1)[1].strip())

        else:
            bb.write(f"[bold cyan]Task:[/bold cyan] {raw}")
            self.run_worker(self.engine.dispatch_prompt(raw), exclusive=False)

    async def on_unmount(self) -> None:
        self.engine.stop_services()
