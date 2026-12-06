from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path

from orch.config import DeploymentConfig, OrchConfig, ProviderConfig, RoleTarget, RoutingPolicy
from orch.router import OrchestratorEngine


def make_engine(root: Path) -> OrchestratorEngine:
    config = OrchConfig(
        deployment=DeploymentConfig(worktree_pool_size=1, db_path=".orch/test-state.db"),
        providers={"openrouter": ProviderConfig(auth="api_key")},
        routing_policy=RoutingPolicy(
            roles={
                "alpha": RoleTarget(provider="openrouter"),
                "beta": RoleTarget(provider="openrouter"),
            }
        ),
    )
    return OrchestratorEngine(root, config)


def make_clone(root: Path) -> None:
    root.mkdir(parents=True)
    subprocess.run(["git", "init", "-b", "main"], cwd=root, check=True, capture_output=True)
    subprocess.run(
        ["git", "remote", "add", "origin", "git@github.com:ailake-io/orch-framework.git"],
        cwd=root,
        check=True,
    )


def test_agent_runs_are_serialized_and_duplicate_turn_is_rejected(tmp_path: Path) -> None:
    async def scenario() -> None:
        engine = make_engine(tmp_path)
        alpha, beta = list(engine.agents.values())
        alpha_entered = asyncio.Event()
        beta_entered = asyncio.Event()
        release_alpha = asyncio.Event()
        active = 0
        max_active = 0

        async def fake_turn(
            node,
            repo_map=None,
            extra_instruction=None,
            continue_session=False,
            objective=None,
        ):
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            node.status = "WORKING"
            if node is alpha:
                alpha_entered.set()
                await release_alpha.wait()
            else:
                beta_entered.set()
            node.status = "MERGE_READY"
            active -= 1

        engine._run_agent_turn_impl = fake_turn
        first = asyncio.create_task(engine.run_agent_turn(alpha))
        second = asyncio.create_task(engine.run_agent_turn(beta))
        await alpha_entered.wait()
        duplicate = await engine.run_agent_turn(alpha)
        assert duplicate and "already has an active task" in duplicate
        await asyncio.sleep(0)
        assert not beta_entered.is_set()

        release_alpha.set()
        assert await asyncio.gather(first, second) == [None, None]
        assert beta_entered.is_set()
        assert max_active == 1

    asyncio.run(scenario())


def test_worktree_lease_rejects_a_second_engine_instance(tmp_path: Path, monkeypatch) -> None:
    async def scenario() -> None:
        monkeypatch.setenv("ORCH_COORDINATION_DB", str(tmp_path / "shared-coordination.db"))
        first = make_engine(tmp_path)
        second = make_engine(tmp_path)
        node = first.agents["alpha"]
        entered = asyncio.Event()
        release = asyncio.Event()

        async def held_turn(*args, **kwargs):
            entered.set()
            await release.wait()

        first._run_agent_turn_impl = held_turn
        running = asyncio.create_task(first.run_agent_turn(node))
        await entered.wait()
        rejected = await second.run_agent_turn(second.agents["alpha"])
        assert rejected and "another orch process" in rejected
        release.set()
        assert await running is None

    asyncio.run(scenario())


def test_worktree_lease_is_shared_between_clones_of_same_remote(tmp_path: Path, monkeypatch) -> None:
    async def scenario() -> None:
        monkeypatch.setenv("ORCH_COORDINATION_DB", str(tmp_path / "shared-coordination.db"))
        first_root = tmp_path / "clone-one"
        second_root = tmp_path / "clone-two"
        make_clone(first_root)
        make_clone(second_root)
        first = make_engine(first_root)
        second = make_engine(second_root)
        entered = asyncio.Event()
        release = asyncio.Event()

        async def held_turn(*args, **kwargs):
            entered.set()
            await release.wait()

        first._run_agent_turn_impl = held_turn
        running = asyncio.create_task(first.run_agent_turn(first.agents["alpha"]))
        await entered.wait()
        rejected = await second.run_agent_turn(second.agents["alpha"])
        assert rejected and "another orch process" in rejected
        release.set()
        assert await running is None

    asyncio.run(scenario())


def test_repository_capacity_is_shared_between_engine_instances(tmp_path: Path, monkeypatch) -> None:
    async def scenario() -> None:
        monkeypatch.setenv("ORCH_COORDINATION_DB", str(tmp_path / "shared-capacity.db"))
        first = make_engine(tmp_path)
        second = make_engine(tmp_path)
        first_entered = asyncio.Event()
        release_first = asyncio.Event()
        second_entered = asyncio.Event()
        active = 0
        maximum = 0

        async def hold_first(node, *args, **kwargs):
            nonlocal active, maximum
            active += 1
            maximum = max(maximum, active)
            first_entered.set()
            await release_first.wait()
            active -= 1
            node.status = "MERGE_READY"

        async def start_second(node, *args, **kwargs):
            nonlocal active, maximum
            active += 1
            maximum = max(maximum, active)
            second_entered.set()
            node.status = "MERGE_READY"
            active -= 1

        first._run_agent_turn_impl = hold_first
        second._run_agent_turn_impl = start_second
        first_task = asyncio.create_task(first.run_agent_turn(first.agents["alpha"]))
        await first_entered.wait()
        second_task = asyncio.create_task(second.run_agent_turn(second.agents["beta"]))
        await asyncio.sleep(0.1)
        assert not second_entered.is_set()
        release_first.set()
        assert await asyncio.gather(first_task, second_task) == [None, None]
        assert second_entered.is_set()
        assert maximum == 1

    asyncio.run(scenario())

