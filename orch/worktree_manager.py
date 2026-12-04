from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass
from pathlib import Path

from orch.config import MergeGateConfig
from orch.security import ShellFirewall, sanitized_process_environment


@dataclass
class WorktreeSlot:
    slot_id: str
    path: Path
    branch: str
    assigned_agent: str | None = None


class WorktreeManager:
    """Manages isolated Git Worktrees with per-agent author identity and Git Trailers."""

    def __init__(
        self,
        repo_root: Path,
        pool_size: int = 4,
        merge_gate: MergeGateConfig | None = None,
        require_merge_gate: bool = True,
        blocked_commands: list[str] | None = None,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.base_dir = self.repo_root / ".orch" / "worktrees"
        self.pool_size = pool_size
        self.merge_gate = merge_gate or MergeGateConfig()
        self.require_merge_gate = require_merge_gate
        self.firewall = ShellFirewall(blocked_commands or [])
        self.slots: list[WorktreeSlot] = []
        self.integration_branch: str | None = None

    async def _git(self, *args: str, cwd: Path | None = None, env: dict[str, str] | None = None) -> tuple[int, str, str]:
        proc = await asyncio.create_subprocess_exec(
            "git",
            *args,
            cwd=str(cwd or self.repo_root),
            env=sanitized_process_environment(env),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        out, err = await proc.communicate()
        return proc.returncode or 0, out.decode("utf-8", errors="ignore"), err.decode("utf-8", errors="ignore")

    async def ensure_repo_initialized(self) -> str:
        code, branch, _ = await self._git("rev-parse", "--abbrev-ref", "HEAD")
        if code != 0:
            init_code, _, init_err = await self._git("init", "-b", "main")
            if init_code != 0:
                raise RuntimeError(f"Current directory is not a usable Git repository: {init_err}")
            await self._git("config", "user.name", "orch-system")
            await self._git("config", "user.email", "orch@local")
            branch = "main"
        head_code, _, _ = await self._git("rev-parse", "--verify", "HEAD")
        if head_code != 0:
            raise RuntimeError("Create an initial Git commit before running orch; worktrees need a committed base.")
        branch_name = branch.strip() or "main"
        if self.integration_branch is None:
            self.integration_branch = branch_name
        return self.integration_branch

    async def provision_slot(
        self,
        agent_id: str,
        provider: str,
        requested_model: str,
        routed_model: str,
        task_id: str,
        mcp_url: str,
        resume_existing: bool = False,
    ) -> WorktreeSlot:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", agent_id):
            raise ValueError(f"Invalid agent ID for worktree: {agent_id!r}")
        base_branch = await self.ensure_repo_initialized()
        self.base_dir.mkdir(parents=True, exist_ok=True)
        wt_path = self.base_dir / agent_id
        worktrees_root = self.base_dir.resolve()
        resolved_wt_path = wt_path.resolve()
        try:
            resolved_wt_path.relative_to(worktrees_root)
        except ValueError as exc:
            raise RuntimeError(f"Agent worktree path escapes the configured pool: {resolved_wt_path}") from exc
        branch_name = f"ai/{agent_id}"

        if not resolved_wt_path.exists():
            code, out, err = await self._git("worktree", "add", "-B", branch_name, str(wt_path), base_branch)
        else:
            dirty, dirty_reason = await self._worktree_has_user_changes(resolved_wt_path)
            if dirty:
                raise RuntimeError(
                    f"Existing worktree '{resolved_wt_path}' has uncommitted changes ({dirty_reason}); "
                    "preserve or commit them before starting another task for this agent."
                )
            branch_code, _, branch_err = await self._git(
                "show-ref", "--verify", "--quiet", f"refs/heads/{branch_name}"
            )
            preserve_unmerged_branch = False
            if branch_code == 0:
                ancestor_code, _, ancestor_err = await self._git(
                    "merge-base", "--is-ancestor", branch_name, base_branch
                )
                if ancestor_code == 1:
                    if not resume_existing:
                        raise RuntimeError(
                            f"Branch '{branch_name}' has unmerged work. Review/merge it, or use an explicit "
                            "agent directive to continue on that branch."
                        )
                    # Explicit continuation keeps the existing unmerged branch checked out.
                    preserve_unmerged_branch = True
                elif ancestor_code != 0:
                    raise RuntimeError(f"Unable to inspect pending work on '{branch_name}': {ancestor_err}")
            elif branch_code != 1:
                raise RuntimeError(f"Unable to inspect agent branch '{branch_name}': {branch_err}")
            if not preserve_unmerged_branch:
                code, out, err = await self._git("checkout", "-B", branch_name, base_branch, cwd=resolved_wt_path)
            else:
                code, out, err = 0, "", ""
        if code != 0:
            raise RuntimeError(f"Unable to provision worktree '{wt_path}': {err or out}")

        self._install_trailer_hook(resolved_wt_path, agent_id, provider, requested_model, routed_model, task_id)
        self._inject_mcp_configs(resolved_wt_path, mcp_url)

        slot = WorktreeSlot(slot_id=agent_id, path=resolved_wt_path, branch=branch_name, assigned_agent=agent_id)
        self.slots.append(slot)
        return slot

    async def _worktree_has_user_changes(self, worktree: Path) -> tuple[bool, str]:
        for label, args in (
            ("tracked working-tree changes", ("diff", "--quiet")),
            ("staged changes", ("diff", "--cached", "--quiet")),
        ):
            code, _, err = await self._git(*args, cwd=worktree)
            if code == 1:
                return True, label
            if code != 0:
                raise RuntimeError(f"Unable to inspect existing worktree ({label}): {err}")

        code, untracked, err = await self._git(
            "ls-files", "--others", "--exclude-standard", "-z", "--", ".",
            ":!.mcp.json", ":!.gemini", ":!.codex", ":!.orch_agent_meta.json",
            cwd=worktree,
        )
        if code != 0:
            raise RuntimeError(f"Unable to inspect untracked worktree files: {err}")
        if untracked:
            first_path = untracked.split("\0", 1)[0]
            return True, f"untracked file {first_path!r}"
        return False, ""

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
        code, _, err = await self._git(
            "add", "-A", "--", ".", ":!.mcp.json", ":!.gemini", ":!.codex", ":!.orch_agent_meta.json",
            cwd=slot.path, env=env,
        )
        if code != 0:
            raise RuntimeError(f"Unable to stage agent changes: {err}")
        code, _, err = await self._git("diff", "--cached", "--quiet", cwd=slot.path, env=env)
        if code == 0:
            return "no_changes"
        if code != 1:
            raise RuntimeError(f"Unable to inspect staged agent changes: {err}")

        trailers = (
            f"\n\nAgent-ID: {slot.assigned_agent}\n"
            f"Model-Provider: {provider}\n"
            f"Requested-Model: {requested_model}\n"
            f"Routed-Model: {routed_model}\n"
            f"Task-ID: {task_id}"
        )
        code, out, err = await self._git("commit", "-m", message + trailers, cwd=slot.path, env=env)
        if code != 0:
            raise RuntimeError(f"Unable to commit agent changes: {err or out}")
        code, stat, err = await self._git("show", "--shortstat", "--format=", "HEAD", cwd=slot.path, env=env)
        if code != 0:
            raise RuntimeError(f"Unable to inspect agent commit: {err}")
        return stat.strip()

    async def get_branch_diff(self, branch: str) -> str:
        base_branch = await self.ensure_repo_initialized()
        _, diff, _ = await self._git("diff", f"{base_branch}..{branch}")
        return diff or "(no diff yet)"

    async def run_quality_checks(self, branch: str) -> tuple[bool, str]:
        if not self.require_merge_gate:
            return True, "Merge Gate disabled by configuration"

        base_branch = await self.ensure_repo_initialized()
        if not branch.startswith("ai/") or "/" not in branch:
            return False, f"Branch '{branch}' is not an orch agent branch"
        agent_id = branch.split("/", 1)[1]
        worktrees_root = self.base_dir.resolve()
        worktree = (worktrees_root / agent_id).resolve()
        if not worktree.is_dir():
            return False, f"Agent worktree does not exist: {worktree}"
        try:
            worktree.relative_to(worktrees_root)
        except ValueError:
            return False, "Agent worktree escapes the configured worktree pool"
        code, checked_out_branch, err = await self._git("branch", "--show-current", cwd=worktree)
        if code != 0 or checked_out_branch.strip() != branch:
            return False, f"Expected '{branch}' in its worktree: {err or checked_out_branch.strip()}"
        dirty, dirty_reason = await self._worktree_has_user_changes(worktree)
        if dirty:
            return False, f"Worktree has uncommitted changes ({dirty_reason}); commit them before running the Merge Gate."

        code, out, err = await self._git("diff", "--check", f"{base_branch}...{branch}", cwd=worktree)
        if code != 0:
            return False, f"Whitespace/conflict-marker check failed:\n{err or out}"

        if not self.merge_gate.commands:
            return False, "No merge-gate commands configured; set merge_gate.commands in agents.yaml"

        results: list[str] = ["git diff --check: passed"]
        for command in self.merge_gate.commands:
            if not command or any(not isinstance(part, str) or not part for part in command):
                return False, "Each merge-gate command must be a non-empty argument list"
            try:
                self.firewall.validate(" ".join(command))
            except PermissionError as exc:
                return False, str(exc)
            try:
                proc = await asyncio.create_subprocess_exec(
                    *command,
                    cwd=str(worktree),
                    env=sanitized_process_environment(
                        {"GIT_AUTHOR_NAME": "orch-merge-gate", "GIT_COMMITTER_NAME": "orch-merge-gate"}
                    ),
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                try:
                    stdout, stderr = await asyncio.wait_for(
                        proc.communicate(), timeout=self.merge_gate.timeout_seconds
                    )
                except asyncio.TimeoutError:
                    proc.kill()
                    await proc.communicate()
                    return False, f"Merge-gate command timed out after {self.merge_gate.timeout_seconds}s: {command[0]}"
            except OSError as exc:
                return False, f"Could not start merge-gate command '{command[0]}': {exc}"
            out_text = stdout.decode("utf-8", errors="replace").strip()
            err_text = stderr.decode("utf-8", errors="replace").strip()
            detail = (err_text or out_text)[-2000:]
            if proc.returncode != 0:
                return False, f"Merge-gate command failed ({proc.returncode}): {command!r}\n{detail}"
            results.append(f"{command!r}: passed" + (f"\n{detail}" if detail else ""))
        return True, "\n".join(results)

    async def merge_branch(self, branch: str) -> tuple[bool, str]:
        if self.require_merge_gate:
            passed, result = await self.run_quality_checks(branch)
            if not passed:
                return False, f"Merge Gate failed:\n{result}"
        base_branch = await self.ensure_repo_initialized()
        code, status, err = await self._git("status", "--porcelain")
        if code != 0:
            return False, f"Unable to inspect integration worktree: {err}"
        if status.strip():
            return False, "Integration worktree has uncommitted changes; commit or stash them before merging."
        code, out, err = await self._git("checkout", base_branch)
        if code != 0:
            return False, f"Unable to select integration branch '{base_branch}': {err or out}"
        code, out, err = await self._git("merge", "--no-ff", branch, "-m", f"merge: integrate {branch} via orch Merge Gate")
        if code != 0:
            await self._git("merge", "--abort")
            return False, err or out
        return True, out or f"Merged {branch} into {base_branch}"
