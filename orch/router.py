from __future__ import annotations

import asyncio
import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from orch.ast_compressor import RepoMapExtractor
from orch.config import OrchConfig, RoleTarget
from orch.drivers import HybridAgentDriver
from orch.mcp_server import SharedMCPServer
from orch.storage import BlackboardStore, HistoryRecord
from orch.worktree_manager import WorktreeManager


@dataclass
class TaskNode:
    task_id: str
    agent_id: str
    role: str
    objective: str
    status: str = "IDLE"          # IDLE | WORKING | LOCK_WAIT | ESCALATING | MERGE_READY | MERGED | ERROR
    provider: str = ""
    model: str = ""
    auth_mode: str = ""
    branch: str = ""
    tokens_total: int = 0
    cached_tokens: int = 0
    cost_usd: float = 0.0
    last_seen_event_id: int = 0
    paused: bool = False
    inbox: list[str] = field(default_factory=list)


class OrchestratorEngine:
    """Coordinates DAG task routing, speculative contract sharing, model cascading, and history tracking."""

    def __init__(self, repo_root: Path, config: OrchConfig) -> None:
        self.repo_root = repo_root.resolve()
        self.config = config
        self.session_id = f"sess-{uuid.uuid4().hex[:8]}"
        self.store = BlackboardStore(self.repo_root / config.deployment.db_path)
        self.wt_manager = WorktreeManager(self.repo_root, pool_size=config.deployment.worktree_pool_size)
        self.mcp = SharedMCPServer(
            store=self.store,
            repo_root=self.repo_root,
            host=config.deployment.mcp_host,
            port=config.deployment.mcp_port,
        )
        self.driver = HybridAgentDriver(config=self.config, mcp_server=self.mcp)
        self.repo_mapper = RepoMapExtractor()
        self.agents: dict[str, TaskNode] = {}
        self._init_default_agents()

    def _init_default_agents(self) -> None:
        role_to_agent = {
            "architect_and_backend": "backend",
            "frontend_and_codebase_scan": "frontend",
            "boilerplate_and_migrations": "worker-fast",
            "qa_and_tests": "qa",
        }
        for role, target in self.config.routing_policy.roles.items():
            agent_id = role_to_agent.get(role, role)
            prov = self.config.resolve_provider(target.provider)
            model = self.config.resolve_model(prov, target.tier, target.model_override)
            auth = self.config.providers[prov].auth if prov in self.config.providers else "api_key"
            self.agents[agent_id] = TaskNode(
                task_id=f"T-{uuid.uuid4().hex[:4]}",
                agent_id=agent_id,
                role=role,
                objective="Awaiting task",
                provider=prov,
                model=model,
                auth_mode=auth,
                branch=f"ai/{agent_id}",
            )

    def start_services(self) -> None:
        self.mcp.start_background()

    def stop_services(self) -> None:
        self.mcp.stop()

    def _build_fixed_prefix(self, agent: TaskNode, repo_map: str) -> str:
        """Immutable prefix block designed to maximize provider prompt/prefix caching."""
        return (
            f"You are agent '{agent.agent_id}' (role: {agent.role}) inside the orch multi-AI framework.\n"
            f"RULES:\n"
            f"1. Work strictly inside your isolated Git Worktree.\n"
            f"2. Before editing shared files, call acquire_lock via MCP ({self.mcp.url}).\n"
            f"3. Publish API schemas, interfaces, or data contracts via publish_contract so peer models stay aligned.\n"
            f"4. Never output secrets or credentials.\n\n"
            f"=== REPOSITORY AST MAP ===\n{repo_map}"
        )

    async def dispatch_prompt(self, user_prompt: str) -> None:
        repo_map = self.repo_mapper.build_repo_map(self.repo_root)

        # Publish initial shared task envelope to Blackboard
        self.store.publish_event(
            agent_id="triage-router",
            provider=self.config.routing_policy.triage_router.provider,
            model=self.config.resolve_model(
                self.config.routing_policy.triage_router.provider,
                self.config.routing_policy.triage_router.tier,
            ),
            event_type="task_dispatched",
            contract_key="root_goal",
            payload={"goal": user_prompt},
        )

        role_instructions = {
            "backend": f"Design and implement backend logic, endpoints, and data contracts for: {user_prompt}",
            "frontend": f"Implement UI/client integration consuming published backend contracts for: {user_prompt}",
            "worker-fast": f"Generate schemas, migrations, and supporting boilerplate for: {user_prompt}",
            "qa": f"Write automated tests and verify edge cases for: {user_prompt}",
        }

        tasks = []
        for agent_id, node in self.agents.items():
            node.objective = role_instructions.get(agent_id, user_prompt)
            tasks.append(asyncio.create_task(self.run_agent_turn(node, repo_map)))

        await asyncio.gather(*tasks, return_exceptions=True)

    async def run_agent_turn(
        self,
        node: TaskNode,
        repo_map: str | None = None,
        extra_instruction: str | None = None,
        continue_session: bool = False,
    ) -> None:
        while node.paused:
            await asyncio.sleep(0.3)

        role_target: RoleTarget = self.config.routing_policy.roles.get(
            node.role, RoleTarget(provider=node.provider, tier="balanced")
        )
        provider = self.config.resolve_provider(role_target.provider)
        model = self.config.resolve_model(provider, role_target.tier, role_target.model_override)
        node.provider = provider
        node.model = model
        node.status = "WORKING"

        slot = await self.wt_manager.provision_slot(
            agent_id=node.agent_id,
            provider=provider,
            requested_model=model,
            routed_model=model,
            task_id=node.task_id,
            mcp_url=self.mcp.url,
        )
        node.branch = slot.branch

        deltas = self.store.get_delta_events(node.last_seen_event_id, exclude_agent=node.agent_id)
        if deltas:
            node.last_seen_event_id = max(d["id"] for d in deltas)

        delta_summary = json.dumps(deltas, ensure_ascii=False, indent=2) if deltas else "No new peer updates."
        human_notes = "\n".join(node.inbox) if node.inbox else ""
        node.inbox.clear()
        if extra_instruction:
            human_notes = f"{human_notes}\n{extra_instruction}".strip()

        fixed_prefix = self._build_fixed_prefix(node, repo_map or self.repo_mapper.build_repo_map(self.repo_root))
        dynamic_prompt = (
            f"=== DELTA EVENTS FROM PEER MODELS ===\n{delta_summary}\n\n"
            f"=== OBJECTIVE ===\n{node.objective}\n"
            + (f"\n=== HUMAN SUPERVISOR DIRECTIVE ===\n{human_notes}\n" if human_notes else "")
        )

        result = await self.driver.execute(
            agent_id=node.agent_id,
            provider=provider,
            model=model,
            system_prefix=fixed_prefix,
            dynamic_prompt=dynamic_prompt,
            worktree_path=slot.path,
            continue_session=continue_session,
        )

        # Model cascading escalation if initial tier failed and escalate_to is configured
        if not result.success and role_target.escalate_to:
            node.status = "ESCALATING"
            esc_prov = self.config.resolve_provider(role_target.escalate_to.provider)
            esc_model = self.config.resolve_model(
                esc_prov, role_target.escalate_to.tier, role_target.escalate_to.model_override
            )
            result = await self.driver.execute(
                agent_id=node.agent_id,
                provider=esc_prov,
                model=esc_model,
                system_prefix=fixed_prefix,
                dynamic_prompt=dynamic_prompt + f"\n\nPrevious attempt failed: {result.output_text[:400]}",
                worktree_path=slot.path,
                continue_session=False,
            )

        diff_stat = await self.wt_manager.commit_agent_changes(
            slot=slot,
            message=f"feat({node.agent_id}): {node.objective[:60]}",
            provider=result.provider,
            requested_model=result.requested_model,
            routed_model=result.routed_model,
            task_id=node.task_id,
        )

        node.tokens_total += result.prompt_tokens + result.completion_tokens
        node.cached_tokens += result.cached_tokens
        node.cost_usd += result.cost_usd
        node.status = "MERGE_READY" if result.success else "ERROR"

        summary_snippet = result.output_text[:280].replace("\n", " ")
        self.store.publish_event(
            agent_id=node.agent_id,
            provider=result.provider,
            model=result.routed_model,
            event_type="turn_completed" if result.success else "turn_failed",
            payload={"summary": summary_snippet, "diff_stat": diff_stat},
        )

        self.store.record_history(
            HistoryRecord(
                session_id=self.session_id,
                task_id=node.task_id,
                agent_id=node.agent_id,
                role=node.role,
                provider=result.provider,
                auth_mode=result.auth_mode,
                requested_model=result.requested_model,
                routed_model=result.routed_model,
                action_type="code_execution",
                summary=summary_snippet,
                files_touched=result.files_modified,
                diff_stat=diff_stat,
                prompt_tokens=result.prompt_tokens,
                cached_tokens=result.cached_tokens,
                completion_tokens=result.completion_tokens,
                cost_usd=result.cost_usd,
                latency_ms=result.latency_ms,
                status="completed" if result.success else "failed",
            )
        )
