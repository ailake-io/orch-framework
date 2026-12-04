from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass
class WorktreeSlot:
    slot_id: str
    path: Path
    branch: str
    assigned_agent: str | None = None


class WorktreeManager:
    """Manages isolated Git Worktrees with per-agent author identity and Git Trailers."""

    def __init__(self, repo_root: Path, pool_size: int = 4) -> None:
        self.repo_root = repo_root.resolve()
        self.base_dir = self.repo_root / ".orch" / "worktrees"
        self.pool_size = pool_size
        self.slots: list[WorktreeSlot] = []

    async def _git(self, *args: str, cwd: Path | None = None, env: dict[str, str] | None = None) -> tuple[int, str, str]:
        proc = await asyncio.create_subprocess_exec(
            "git",
            *args,
            cwd=str(cwd or self.repo_root),
            env={**os.environ, **(env or {})},
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        out, err = await proc.communicate()
        return proc.returncode or 0, out.decode("utf-8", errors="ignore"), err.decode("utf-8", errors="ignore")

    async def ensure_repo_initialized(self) -> str:
        code, branch, _ = await self._git("rev-parse", "--abbrev-ref", "HEAD")
        if code != 0:
            await self._git("init", "-b", "main")
            await self._git("config", "user.name", "orch-system")
            await self._git("config", "user.email", "orch@local")
            return "main"
        return branch.strip() or "main"

    async def provision_slot(
        self,
        agent_id: str,
        provider: str,
        requested_model: str,
        routed_model: str,
        task_id: str,
        mcp_url: str,
    ) -> WorktreeSlot:
        base_branch = await self.ensure_repo_initialized()
        self.base_dir.mkdir(parents=True, exist_ok=True)
        wt_path = self.base_dir / agent_id
        branch_name = f"ai/{agent_id}"

        if not wt_path.exists():
            await self._git("worktree", "add", "-B", branch_name, str(wt_path), base_branch)
        else:
            await self._git("checkout", "-B", branch_name, cwd=wt_path)

        self._install_trailer_hook(wt_path, agent_id, provider, requested_model, routed_model, task_id)
        self._inject_mcp_configs(wt_path, mcp_url)

        slot = WorktreeSlot(slot_id=agent_id, path=wt_path, branch=branch_name, assigned_agent=agent_id)
        self.slots.append(slot)
        return slot

    def _install_trailer_hook(
        self,
        wt_path: Path,
        agent_id: str,
        provider: str,
        requested_model: str,
        routed_model: str,
        task_id: str,
    ) -> None:
        meta = {
            "Agent-ID": agent_id,
            "Model-Provider": provider,
            "Requested-Model": requested_model,
            "Routed-Model": routed_model,
            "Task-ID": task_id,
        }
        (wt_path / ".orch_agent_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def _inject_mcp_configs(self, wt_path: Path, mcp_url: str) -> None:
        # 1. Claude Code (.mcp.json)
        claude_mcp = {"mcpServers": {"blackboard": {"type": "http", "url": mcp_url}}}
        (wt_path / ".mcp.json").write_text(json.dumps(claude_mcp, indent=2), encoding="utf-8")

        # 2. Gemini CLI (.gemini/settings.json)
        gemini_dir = wt_path / ".gemini"
        gemini_dir.mkdir(exist_ok=True)
        gemini_cfg = {"mcpServers": {"blackboard": {"httpUrl": mcp_url}}}
        (gemini_dir / "settings.json").write_text(json.dumps(gemini_cfg, indent=2), encoding="utf-8")

        # 3. Codex CLI (.codex/config.toml)
        codex_dir = wt_path / ".codex"
        codex_dir.mkdir(exist_ok=True)
        codex_toml = f'[mcp_servers.blackboard]\nurl = "{mcp_url}"\n'
        (codex_dir / "config.toml").write_text(codex_toml, encoding="utf-8")

    def agent_git_env(self, agent_id: str, provider: str, model: str) -> dict[str, str]:
        author_name = f"{agent_id} ({provider}:{model})"
        author_email = f"{agent_id}@orch.local"
        return {
            "AGENT_ID": agent_id,
            "GIT_AUTHOR_NAME": author_name,
            "GIT_AUTHOR_EMAIL": author_email,
            "GIT_COMMITTER_NAME": author_name,
            "GIT_COMMITTER_EMAIL": author_email,
        }

    async def commit_agent_changes(
        self,
        slot: WorktreeSlot,
        message: str,
        provider: str,
        requested_model: str,
        routed_model: str,
        task_id: str,
    ) -> str:
        env = self.agent_git_env(slot.assigned_agent or slot.slot_id, provider, routed_model)
        await self._git("add", "-A", "--", ".", ":!.mcp.json", ":!.gemini", ":!.codex", ":!.orch_agent_meta.json", cwd=slot.path, env=env)
        code, status, _ = await self._git("status", "--porcelain", cwd=slot.path, env=env)
        if code != 0 or not status.strip():
            return "no_changes"

        trailers = (
            f"\n\nAgent-ID: {slot.assigned_agent}\n"
            f"Model-Provider: {provider}\n"
            f"Requested-Model: {requested_model}\n"
            f"Routed-Model: {routed_model}\n"
            f"Task-ID: {task_id}"
        )
        await self._git("commit", "-m", message + trailers, cwd=slot.path, env=env)
        _, stat, _ = await self._git("show", "--shortstat", "--format=", "HEAD", cwd=slot.path, env=env)
        return stat.strip()

    async def get_branch_diff(self, branch: str) -> str:
        base_branch = await self.ensure_repo_initialized()
        _, diff, _ = await self._git("diff", f"{base_branch}..{branch}")
        return diff or "(no diff yet)"

    async def merge_branch(self, branch: str) -> tuple[bool, str]:
        base_branch = await self.ensure_repo_initialized()
        await self._git("checkout", base_branch)
        code, out, err = await self._git("merge", "--no-ff", branch, "-m", f"merge: integrate {branch} via orch Merge Gate")
        if code != 0:
            await self._git("merge", "--abort")
            return False, err or out
        return True, out or f"Merged {branch} into {base_branch}"
