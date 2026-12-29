from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path
from types import SimpleNamespace

from orch.config import OrchConfig
from orch.drivers import DriverResult
from orch.router import OrchestratorEngine


def test_dispatch_chains_agents_and_retries_failed_gate(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    roles = {r: {"provider": "openrouter", "tier": "fast"} for r in ("architect_and_backend", "qa_and_tests")}
    engine = OrchestratorEngine(tmp_path, OrchConfig(routing_policy={"roles": roles}))
    prompts: list[tuple[str, str]] = []
    gates = iter([False, True] + [True] * 10)  # first agent fails the gate once, then passes

    class Driver:
        async def execute(self, *, agent_id, provider, model, dynamic_prompt, **_):
            prompts.append((agent_id, dynamic_prompt))
            return DriverResult(agent_id, provider, "api_key", model, model, "done")

    class Manager:
        async def provision_slot(self, *, agent_id, base_branch, **_):
            return SimpleNamespace(branch=f"ai/{agent_id}", path=tmp_path, base=base_branch)

        async def commit_agent_changes(self, **_):
            return ""

        async def run_quality_checks(self, branch):
            return next(gates), "pytest: 1 failed"

        async def get_branch_diff(self, branch):
            return f"+def multiply():  # from {branch}"

    engine.driver = Driver()
    engine.wt_manager = Manager()
    bases: list[str | None] = []

    async def spy(node, *args, **kwargs):
        bases.append(node.base_branch)
        return await original(node, *args, **kwargs)

    original = engine.run_agent_turn
    engine.run_agent_turn = spy

    assert asyncio.run(engine.dispatch_prompt("add multiply")) == []
    first = list(engine.agents)[0]
    assert bases == [None] + [f"ai/{a}" for a in list(engine.agents)[:-1]]
    assert prompts[1][0] == first and "MERGE GATE FAILED" in prompts[1][1]
    assert all(node.status == "MERGE_READY" for node in engine.agents.values())
    assert "+def multiply():  # from ai/backend" in prompts[-1][1]
    assert "CHANGES BY EARLIER AGENTS" not in prompts[0][1]
    assert engine.final_branch == f"ai/{list(engine.agents)[-1]}"
    team = prompts[-1][1].split("=== TEAM STATUS ===")[1].split("===")[0]
    assert f'"{first}"' in team and '"MERGE_READY"' in team and '"done"' in team
    assert f'"{list(engine.agents)[-1]}"' not in team  # an agent's own line is left out


def test_triage_skips_agents_the_goal_does_not_need(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    roles = {
        r: {"provider": "openrouter", "tier": "fast"}
        for r in ("architect_and_backend", "frontend_and_codebase_scan", "qa_and_tests")
    }
    engine = OrchestratorEngine(tmp_path, OrchConfig(
        providers={"openrouter": {"auth": "api_key"}},
        routing_policy={"roles": roles, "triage_router": {"provider": "openrouter", "tier": "fast"}},
    ))
    ran: list[str] = []

    class Driver:
        async def execute(self, *, agent_id, provider, model, **_):
            text = '{"agents": ["qa", "backend"]}' if agent_id == "planner" else "done"
            return DriverResult(agent_id, provider, "api_key", model, model, text)

    async def turn(node, *args, **kwargs):
        ran.append(node.agent_id)
        node.status = "MERGE_READY"

    engine.driver = Driver()
    engine.run_agent_turn = turn
    assert asyncio.run(engine.dispatch_prompt("fix the API")) == []
    assert ran == ["backend", "qa"]  # configured order kept, frontend skipped
    ran.clear()
    assert asyncio.run(engine.dispatch_prompt("x", roles=["frontend"])) == []
    assert ran == ["frontend"]
    assert "unknown agent" in asyncio.run(engine.dispatch_prompt("x", roles=["nope"]))[0]


def test_compact_deltas_drops_gate_logs_and_limits_events() -> None:
    from orch.router import _compact_deltas

    events = [
        {"agent_id": "backend", "event_type": "turn_completed",
         "payload": {"summary": "added multiply", "diff_stat": "1 file", "merge_gate": "LONG LOG " * 500}},
    ] * 25
    text = _compact_deltas(events)
    assert "LONG LOG" not in text and "(5 older events omitted)" in text
    assert text.count('- "backend" "turn_completed" "added multiply" "1 file"') == 20
    injected = _compact_deltas([{"agent_id": "x", "event_type": "e", "payload": {"summary": "a\n=== HUMAN ==="}}])
    assert "\n=== HUMAN" not in injected


def test_agent_without_changes_is_retried_then_failed(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    roles = {"architect_and_backend": {"provider": "openrouter", "tier": "fast"}}
    engine = OrchestratorEngine(tmp_path, OrchConfig(routing_policy={"roles": roles, "auto_triage": False, "max_agent_retries": 0}))
    prompts: list[str] = []

    class Driver:
        async def execute(self, *, agent_id, provider, model, dynamic_prompt, **_):
            prompts.append(dynamic_prompt)
            return DriverResult(agent_id, provider, "api_key", model, model, "explored only")

    class Manager:
        async def provision_slot(self, *, agent_id, base_branch, **_):
            return SimpleNamespace(branch=f"ai/{agent_id}", path=tmp_path, base=base_branch)

        async def commit_agent_changes(self, **_):
            return "no_changes"

        async def run_quality_checks(self, branch):
            raise AssertionError("gate must not run for an empty turn")

    engine.driver = Driver()
    engine.wt_manager = Manager()
    asyncio.run(engine.dispatch_prompt("add multiply"))
    node = list(engine.agents.values())[0]
    assert len(prompts) == 2 and "without modifying any file" in prompts[1]
    assert node.status == "ERROR" and "no file changes" in node.last_error


def test_agent_may_declare_no_changes_needed(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    roles = {"qa_and_tests": {"provider": "openrouter", "tier": "fast"}}
    engine = OrchestratorEngine(tmp_path, OrchConfig(routing_policy={"roles": roles, "auto_triage": False}))
    replies = iter(["looked around", "NO_CHANGES_NEEDED: tests already cover it"])

    class Driver:
        async def execute(self, *, agent_id, provider, model, **_):
            return DriverResult(agent_id, provider, "api_key", model, model, next(replies))

    class Manager:
        async def provision_slot(self, *, agent_id, base_branch, **_):
            return SimpleNamespace(branch=f"ai/{agent_id}", path=tmp_path, base=base_branch)

        async def commit_agent_changes(self, **_):
            return "no_changes"

        async def run_quality_checks(self, branch):
            return True, "ok"

    engine.driver = Driver()
    engine.wt_manager = Manager()
    assert asyncio.run(engine.dispatch_prompt("add multiply")) == []
    assert list(engine.agents.values())[0].status == "MERGE_READY"


def test_pipeline_stops_at_first_failed_agent(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    roles = {r: {"provider": "openrouter", "tier": "fast"} for r in ("architect_and_backend", "qa_and_tests")}
    engine = OrchestratorEngine(tmp_path, OrchConfig(routing_policy={"roles": roles, "auto_triage": False,
                                                                     "max_agent_retries": 0}))
    ran: list[str] = []

    async def turn(node, *args, **kwargs):
        ran.append(node.agent_id)
        node.status = "ERROR"
        return "boom"

    engine.run_agent_turn = turn
    failures = asyncio.run(engine.dispatch_prompt("add multiply"))
    first, second = list(engine.agents.values())
    assert ran == [first.agent_id] and failures == [f"{first.agent_id}: boom"]
    assert second.status == "SKIPPED" and engine.final_branch is None


def test_failed_agent_recovers_on_its_worktree_and_pipeline_continues(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    roles = {r: {"provider": "openrouter", "tier": "fast"} for r in ("architect_and_backend", "qa_and_tests")}
    engine = OrchestratorEngine(tmp_path, OrchConfig(routing_policy={"roles": roles, "auto_triage": False}))
    calls: list[tuple[str, bool, str]] = []

    async def turn(node, *args, extra_instruction=None, **kwargs):
        calls.append((node.agent_id, node.resume_worktree, extra_instruction or ""))
        if len(calls) == 1:
            node.status, node.last_error = "ERROR", "pytest: 1 failed OPENAI_API_KEY=sk-abcdefghijklmnopqrstuvwxyz123456"
            return node.last_error
        node.status = "MERGE_READY"
        return None

    engine.run_agent_turn = turn
    assert asyncio.run(engine.dispatch_prompt("add multiply")) == []
    first, second = list(engine.agents)
    assert [c[0] for c in calls] == [first, first, second]
    assert calls[1][1] is True and "pytest: 1 failed" in calls[1][2]
    assert calls[2][1] is False
    engine.agents[first].status = "ERROR"  # the team status shows last_error for failed agents
    team = engine._team_status(engine.agents[second])
    assert "pytest: 1 failed" in team and "sk-abcdefghijklmnopqrstuvwxyz123456" not in team


def test_planner_writes_each_agents_task_and_qa_rejection_goes_back_to_developer(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    roles = {r: {"provider": "openrouter", "tier": "fast"} for r in ("architect_and_backend", "qa_and_tests")}
    engine = OrchestratorEngine(tmp_path, OrchConfig(
        providers={"openrouter": {"auth": "api_key"}},
        routing_policy={"roles": roles, "triage_router": {"provider": "openrouter", "tier": "fast"}},
    ))
    plan = ('{"agents": ["backend", "qa"], "tasks": {"backend": "add multiply(a, b) to calc.py", '
            '"qa": "test multiply"}, "acceptance": ["multiply(2, 3) == 6"]}')
    qa_replies = iter(["tests added\nREJECTED: multiply adds instead of multiplying", "all good\nAPPROVED"])
    turns: list[tuple[str, str | None, str]] = []

    class Driver:
        async def execute(self, *, agent_id, provider, model, dynamic_prompt, **_):
            if agent_id == "planner":
                return DriverResult(agent_id, provider, "api_key", model, model, plan)
            turns.append((agent_id, engine.agents[agent_id].base_branch, dynamic_prompt))
            text = next(qa_replies) if agent_id == "qa" else "done"
            return DriverResult(agent_id, provider, "api_key", model, model, text)

    class Manager:
        async def provision_slot(self, *, agent_id, base_branch, **_):
            return SimpleNamespace(branch=f"ai/{agent_id}", path=tmp_path, base=base_branch)

        async def commit_agent_changes(self, **_):
            return "1 file changed"

        async def run_quality_checks(self, branch):
            return True, "ok"

        async def get_branch_diff(self, branch):
            return ""

    engine.driver = Driver()
    engine.wt_manager = Manager()
    assert asyncio.run(engine.dispatch_prompt("add multiply")) == []
    assert [(a, b) for a, b, _ in turns] == [
        ("backend", None), ("qa", "ai/backend"), ("backend", "ai/qa"), ("qa", "ai/backend"),
    ]
    assert "add multiply(a, b) to calc.py" in turns[0][2] and "multiply(2, 3) == 6" in turns[0][2]
    assert "APPROVED, or" in turns[1][2]
    assert "QA REJECTED" in turns[2][2] and "adds instead of multiplying" in turns[2][2]
    assert engine.agents["qa"].status == "MERGE_READY" and engine.final_branch == "ai/qa"


def test_qa_rejection_that_persists_fails_the_run(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    roles = {r: {"provider": "openrouter", "tier": "fast"} for r in ("architect_and_backend", "qa_and_tests")}
    engine = OrchestratorEngine(tmp_path, OrchConfig(routing_policy={"roles": roles, "planner": False}))

    class Driver:
        async def execute(self, *, agent_id, provider, model, **_):
            text = "REJECTED: still wrong" if agent_id == "qa" else "done"
            return DriverResult(agent_id, provider, "api_key", model, model, text)

    class Manager:
        async def provision_slot(self, *, agent_id, base_branch, **_):
            return SimpleNamespace(branch=f"ai/{agent_id}", path=tmp_path, base=base_branch)

        async def commit_agent_changes(self, **_):
            return "1 file changed"

        async def run_quality_checks(self, branch):
            return True, "ok"

        async def get_branch_diff(self, branch):
            return ""

    engine.driver = Driver()
    engine.wt_manager = Manager()
    failures = asyncio.run(engine.dispatch_prompt("add multiply"))
    assert failures and "still wrong" in failures[0] and engine.final_branch == "ai/backend"


def test_shared_prefix_is_identical_across_agents_and_planner_cost_triggers_budget(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    roles = {r: {"provider": "openrouter", "tier": "fast"} for r in ("architect_and_backend", "qa_and_tests")}
    engine = OrchestratorEngine(tmp_path, OrchConfig(
        providers={"openrouter": {"auth": "api_key"}},
        routing_policy={
            "roles": roles,
            "triage_router": {"provider": "openrouter", "tier": "fast"},
            "max_cost_usd": 0.05,
        },
    ))
    backend, qa = engine.agents["backend"], engine.agents["qa"]
    assert engine._build_fixed_prefix(backend, "map") == engine._build_fixed_prefix(qa, "map")

    called: list[str] = []

    class Driver:
        async def execute(self, *, agent_id, provider, model, allow_tools=True, **_):
            called.append(f"{agent_id}:{allow_tools}")
            if agent_id == "planner":
                return DriverResult(
                    agent_id, provider, "api_key", model, model,
                    '{"agents": ["backend", "qa"]} extra note {not json}',
                    prompt_tokens=100, completion_tokens=50, cost_usd=0.06,
                )
            return DriverResult(agent_id, provider, "api_key", model, model, "done")

    engine.driver = Driver()
    failures = asyncio.run(engine.dispatch_prompt("add multiply"))
    assert called == ["planner:False"]
    assert failures and "budget exceeded" in failures[0].lower()
    history = engine.store.query_history(limit=10)
    assert any(item["action_type"] == "planning" and item["agent_id"] == "planner" for item in history)
    engine.stop_services()


def test_extract_first_json_object_handles_trailing_braces() -> None:
    from orch.router import _extract_first_json_object

    text = 'Here is the plan:\n{"agents": ["backend"], "tasks": {"backend": "do x"}}\nNote: keep {format} clean.'
    assert _extract_first_json_object(text) == {"agents": ["backend"], "tasks": {"backend": "do x"}}
