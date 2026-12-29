from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from orch.config import MergeGateConfig
from orch.security import ShellFirewall, sanitized_process_environment
from orch.storage import BlackboardStore


@dataclass
class WorktreeSlot:
    slot_id: str
    path: Path
    branch: str
    assigned_agent: str | None = None


class WorktreeManager:
    """Manages isolated Git Worktrees with per-agent author identity and Git Trailers."""

    _FORBIDDEN_CACHE_PARTS = frozenset({".git", ".orch", ".ssh", ".aws", ".azure", ".gnupg", ".kube", ".env"})

    def __init__(
        self,
        repo_root: Path,
        pool_size: int = 4,
        merge_gate: MergeGateConfig | None = None,
        require_merge_gate: bool = True,
        blocked_commands: list[str] | None = None,
        shared_cache_paths: list[str] | None = None,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.base_dir = self.repo_root / ".orch" / "worktrees"
        self.pool_size = pool_size
        self.merge_gate = merge_gate or MergeGateConfig()
        self.require_merge_gate = require_merge_gate
        self.firewall = ShellFirewall(blocked_commands or [])
        self.shared_cache_paths = self._normalize_cache_paths(shared_cache_paths or [])
        self.slots: list[WorktreeSlot] = []
        self.integration_branch: str | None = None

    @classmethod
    def _normalize_cache_paths(cls, raw_paths: list[str]) -> list[str]:
        normalized: list[str] = []
        for raw in raw_paths:
            cleaned = raw.strip().strip("/")
            path = PurePosixPath(cleaned)
            if (
                not cleaned
                or "\\" in cleaned
                or "\x00" in cleaned
                or path.is_absolute()
                or not path.parts
                or any(part in {"", ".", ".."} for part in path.parts)
                or any(part.lower() in cls._FORBIDDEN_CACHE_PARTS or part.lower().startswith(".env.") for part in path.parts)
            ):
                raise ValueError(f"Unsafe shared_cache_paths entry: {raw!r}")
            posix = path.as_posix()
            if posix not in normalized:
                normalized.append(posix)
        return normalized

    def _link_shared_caches(self, wt_path: Path) -> list[str]:
        """Safely symlink declared dependency/build cache dirs from repo root into a worktree."""
        linked: list[str] = []
        for rel in self.shared_cache_paths:
            source = (self.repo_root / rel).resolve()
            try:
                source.relative_to(self.repo_root)
            except ValueError:
                continue
            if not source.is_dir():
                continue
            target = wt_path / rel
            if target.is_symlink():
                try:
                    if target.resolve() == source:
                        linked.append(rel)
                except OSError:
                    pass
                continue
            if target.exists():
                continue
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.symlink_to(source, target_is_directory=True)
                linked.append(rel)
            except OSError:
                continue
        return linked

    async def prewarm_pool(
        self,
        agent_ids: list[str],
        *,
        mcp_url: str = "stdio://orch-mcp",
        mcp_transport: str = "stdio",
    ) -> list[dict[str, Any]]:
        """Pre-create clean worktrees and link shared caches to reduce first-turn latency."""
        await self.ensure_repo_initialized()
        summary: list[dict[str, Any]] = []
        for agent_id in agent_ids[: max(1, self.pool_size)]:
            start = time.perf_counter()
            try:
                slot = await self.provision_slot(
                    agent_id=agent_id,
                    provider="system",
                    requested_model="prewarm",
                    routed_model="prewarm",
                    task_id="prewarm",
                    mcp_url=mcp_url,
                    mcp_transport=mcp_transport,
                )
                elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
                summary.append({
                    "agent_id": agent_id,
                    "branch": slot.branch,
                    "path": str(slot.path),
                    "status": "ready",
                    "latency_ms": elapsed_ms,
                    "shared_caches": list(self.shared_cache_paths),
                })
            except Exception as exc:
                elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
                summary.append({
                    "agent_id": agent_id,
                    "status": "skipped",
                    "reason": str(exc),
                    "latency_ms": elapsed_ms,
                })
        return summary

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
        base_branch: str | None = None,
        mcp_token: str | None = None,
        mcp_transport: str = "http",
        merge_branches: list[str] | None = None,
    ) -> WorktreeSlot:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", agent_id):
            raise ValueError(f"Invalid agent ID for worktree: {agent_id!r}")
        integration_branch = await self.ensure_repo_initialized()
        checkout_base = base_branch or integration_branch
        if base_branch:
            valid_code, _, valid_err = await self._git("check-ref-format", "--branch", base_branch)
            exists_code, _, exists_err = await self._git("show-ref", "--verify", "--quiet", f"refs/heads/{base_branch}")
            if valid_code != 0 or exists_code != 0:
                raise ValueError(f"Invalid or missing base branch '{base_branch}': {valid_err or exists_err}")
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
            code, out, err = await self._git("worktree", "add", "-B", branch_name, str(wt_path), checkout_base)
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
                    "merge-base", "--is-ancestor", branch_name, checkout_base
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
                code, out, err = await self._git("checkout", "-B", branch_name, checkout_base, cwd=resolved_wt_path)
            else:
                code, out, err = 0, "", ""
        if code != 0:
            raise RuntimeError(f"Unable to provision worktree '{wt_path}': {err or out}")

        # Monorepo fan-in: combine additional prerequisite branches from the same Git repository.
        if merge_branches and not (resolved_wt_path.exists() and resume_existing):
            merge_env = self.agent_git_env(agent_id, provider, routed_model)
            for extra_branch in merge_branches:
                if extra_branch == checkout_base or extra_branch == branch_name:
                    continue
                valid_c, _, valid_e = await self._git("check-ref-format", "--branch", extra_branch)
                exists_c, _, exists_e = await self._git(
                    "show-ref", "--verify", "--quiet", f"refs/heads/{extra_branch}"
                )
                if valid_c != 0 or exists_c != 0:
                    raise ValueError(f"Invalid or missing prerequisite branch '{extra_branch}': {valid_e or exists_e}")
                anc_code, _, _ = await self._git(
                    "merge-base", "--is-ancestor", extra_branch, "HEAD", cwd=resolved_wt_path
                )
                if anc_code == 0:
                    continue
                m_code, m_out, m_err = await self._git(
                    "merge", "--no-ff", "--no-edit", extra_branch,
                    "-m", f"merge: combine prerequisite {extra_branch} into {branch_name}",
                    cwd=resolved_wt_path, env=merge_env,
                )
                if m_code != 0:
                    await self._git("merge", "--abort", cwd=resolved_wt_path)
                    raise RuntimeError(
                        f"Unable to combine prerequisite branch '{extra_branch}' into '{branch_name}': {m_err or m_out}"
                    )

        linked_caches = self._link_shared_caches(resolved_wt_path)
        self._inject_mcp_configs(
            resolved_wt_path,
            mcp_url,
            mcp_token=mcp_token,
            mcp_transport=mcp_transport,
            agent_id=agent_id,
        )
        self._install_trailer_hook(
            resolved_wt_path,
            agent_id,
            provider,
            requested_model,
            routed_model,
            task_id,
            shared_cache_links=linked_caches,
        )
        await self._activate_worktree_hook(resolved_wt_path, agent_id)

        slot = WorktreeSlot(slot_id=agent_id, path=resolved_wt_path, branch=branch_name, assigned_agent=agent_id)
        self.slots.append(slot)
        return slot

    _IGNORED_UNTRACKED_FILES = frozenset({
        ".mcp.json",
        ".gemini/settings.json",
        ".codex/config.toml",
        ".orch_agent_meta.json",
    })

    @classmethod
    def _is_ignored_untracked(cls, rel_path: str) -> bool:
        if rel_path in cls._IGNORED_UNTRACKED_FILES:
            return True
        if rel_path.endswith(".pyc"):
            return True
        return "__pycache__" in rel_path.split("/")

    async def _worktree_has_user_changes(self, worktree: Path) -> tuple[bool, str]:
        code, status, err = await self._git(
            "status", "--porcelain=v1", "-z", "--untracked-files=all", cwd=worktree
        )
        if code != 0:
            raise RuntimeError(f"Unable to inspect existing worktree: {err}")
        if not status:
            return False, ""
        entries = status.split("\0")
        idx = 0
        staged_found = False
        untracked_path: str | None = None
        while idx < len(entries):
            entry = entries[idx]
            idx += 1
            if not entry:
                continue
            xy = entry[:2]
            path = entry[3:]
            if xy[0] in ("R", "C") or xy[1] in ("R", "C"):
                idx += 1  # skip original path record emitted for renames/copies
            if xy == "??":
                cleaned_path = path.rstrip("/")
                is_shared_cache = (
                    cleaned_path in self.shared_cache_paths
                    and (worktree / cleaned_path).is_symlink()
                )
                if not is_shared_cache and not self._is_ignored_untracked(path) and untracked_path is None:
                    untracked_path = path
            else:
                if xy[1] != " ":
                    return True, "tracked working-tree changes"
                if xy[0] != " ":
                    staged_found = True
        if staged_found:
            return True, "staged changes"
        if untracked_path is not None:
            return True, f"untracked file {untracked_path!r}"
        return False, ""

    async def cleanup_worktrees(
        self,
        *,
        apply: bool = False,
        active_lock_paths: set[str] | None = None,
        store: BlackboardStore | None = None,
        lock_namespace: str | None = None,
        coordinator: Any = None,
    ) -> list[str]:
        """List or remove clean, merged worktrees under the managed pool."""
        base_branch = await self.ensure_repo_initialized()
        active_lock_paths = active_lock_paths or set()
        if not self.base_dir.exists():
            return ["No managed worktrees found."]

        results: list[str] = []
        for path in sorted(self.base_dir.iterdir()):
            if not path.is_dir() or path.is_symlink():
                continue
            agent_id = path.name
            branch = f"ai/{agent_id}"
            resolved = path.resolve()
            try:
                resolved.relative_to(self.base_dir.resolve())
            except ValueError:
                results.append(f"KEEP {agent_id}: worktree path escapes managed directory")
                continue
            lock_owner = f"clean:{uuid.uuid4().hex}"
            lock_key = f"{lock_namespace}:worktree:{agent_id}" if lock_namespace else f"worktree:{agent_id}"
            if coordinator is not None:
                acquired, lock_message = await coordinator.acquire(
                    lock_key, lock_owner, "worktree_cleanup", ttl_seconds=120
                )
                if not acquired:
                    results.append(f"KEEP {agent_id}: an orch process holds its worktree lease ({lock_message})")
                    continue
            elif store is not None:
                acquired, lock_message = store.acquire_lock(
                    lock_key, lock_owner, "worktree_cleanup", ttl_seconds=120
                )
                if not acquired:
                    results.append(f"KEEP {agent_id}: an orch process holds its worktree lease ({lock_message})")
                    continue
            elif f"worktree:{agent_id}" in active_lock_paths:
                results.append(f"KEEP {agent_id}: an orch process holds its worktree lease")
                continue
            try:
                results.append(await self._cleanup_one_worktree(
                    agent_id=agent_id,
                    branch=branch,
                    worktree=resolved,
                    base_branch=base_branch,
                    apply=apply,
                ))
            finally:
                if coordinator is not None:
                    await coordinator.release(lock_key, lock_owner)
                elif store is not None:
                    store.release_lock(lock_key, lock_owner)
        return results or ["No managed worktrees found."]

    async def _cleanup_one_worktree(
        self, *, agent_id: str, branch: str, worktree: Path, base_branch: str, apply: bool
    ) -> str:
        branch_code, _, branch_err = await self._git(
            "show-ref", "--verify", "--quiet", f"refs/heads/{branch}"
        )
        if branch_code != 0:
            return f"KEEP {agent_id}: expected branch {branch} is missing" + (f" ({branch_err.strip()})" if branch_err.strip() else "")
        checked_code, checked_branch, checked_err = await self._git("branch", "--show-current", cwd=worktree)
        if checked_code != 0 or checked_branch.strip() != branch:
            return f"KEEP {agent_id}: worktree is not on {branch} ({checked_err.strip() or checked_branch.strip()})"
        dirty, dirty_reason = await self._worktree_has_user_changes(worktree)
        if dirty:
            return f"KEEP {agent_id}: uncommitted work ({dirty_reason})"
        ancestor_code, _, ancestor_err = await self._git("merge-base", "--is-ancestor", branch, base_branch)
        if ancestor_code == 1:
            return f"KEEP {agent_id}: {branch} has unmerged commits"
        if ancestor_code != 0:
            return f"KEEP {agent_id}: cannot verify merge status ({ancestor_err.strip()})"
        if not apply:
            return f"READY {agent_id}: clean, merged worktree and branch can be removed"
        generated_ok, generated_reason = await self._remove_generated_runtime_files(worktree, agent_id)
        if not generated_ok:
            return f"KEEP {agent_id}: {generated_reason}"
        code, out, err = await self._git("worktree", "remove", str(worktree))
        if code != 0:
            return f"KEEP {agent_id}: worktree removal failed ({err.strip() or out.strip()})"
        shutil.rmtree(self.repo_root / ".orch" / "worktree-hooks" / agent_id, ignore_errors=True)
        code, out, err = await self._git("branch", "-d", branch)
        if code != 0:
            return f"REMOVED {agent_id} worktree; branch removal failed ({err.strip() or out.strip()})"
        return f"REMOVED {agent_id}: worktree and merged branch"

    async def _remove_generated_runtime_files(self, worktree: Path, agent_id: str) -> tuple[bool, str]:
        """Remove only recognizable, untracked orch-injected files before git worktree remove."""
        meta_path = worktree / ".orch_agent_meta.json"
        try:
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            return False, "agent metadata is missing or changed; preserving runtime files"
        if not (
            isinstance(metadata, dict)
            and metadata.get("Agent-ID") == agent_id
            and {"Model-Provider", "Requested-Model", "Routed-Model", "Task-ID"}.issubset(metadata)
            and isinstance(metadata.get("Runtime-File-SHA256"), dict)
        ):
            return False, "agent metadata is not a recognized orch file; preserving runtime files"
        def _valid_headers(entry: dict[str, Any]) -> bool:
            headers = entry.get("headers")
            if headers is None:
                return True
            return (
                isinstance(headers, dict)
                and set(headers) == {"Authorization"}
                and isinstance(headers["Authorization"], str)
                and headers["Authorization"].startswith("Bearer ")
            )

        def _valid_stdio_args(entry: dict[str, Any]) -> bool:
            return (
                isinstance(entry.get("command"), str)
                and isinstance(entry.get("args"), list)
                and all(isinstance(part, str) for part in entry["args"])
                and "mcp" in entry["args"]
                and "stdio" in entry["args"]
            )

        def _valid_claude_entry(entry: dict[str, Any]) -> bool:
            if set(entry) <= {"type", "url", "headers"} and entry.get("type") == "http":
                return isinstance(entry.get("url"), str) and _valid_headers(entry)
            if set(entry) <= {"type", "command", "args"} and entry.get("type") == "stdio":
                return _valid_stdio_args(entry)
            return False

        def _valid_gemini_entry(entry: dict[str, Any]) -> bool:
            if set(entry) <= {"httpUrl", "headers"} and isinstance(entry.get("httpUrl"), str):
                return _valid_headers(entry)
            if set(entry) <= {"command", "args"}:
                return _valid_stdio_args(entry)
            return False

        expected = {
            ".mcp.json": lambda value: isinstance(value, dict)
            and isinstance(value.get("mcpServers"), dict)
            and set(value["mcpServers"]) == {"blackboard"}
            and isinstance(value["mcpServers"]["blackboard"], dict)
            and _valid_claude_entry(value["mcpServers"]["blackboard"]),
            ".gemini/settings.json": lambda value: isinstance(value, dict)
            and isinstance(value.get("mcpServers"), dict)
            and set(value["mcpServers"]) == {"blackboard"}
            and isinstance(value["mcpServers"]["blackboard"], dict)
            and _valid_gemini_entry(value["mcpServers"]["blackboard"]),
        }
        to_remove: list[Path] = [meta_path]
        for relative, validate in expected.items():
            path = worktree / relative
            if not path.exists():
                continue
            if path.is_symlink() or not path.is_file():
                return False, f"runtime file {relative} is not a regular file"
            tracked_code, _, tracked_err = await self._git("ls-files", "--error-unmatch", relative, cwd=worktree)
            if tracked_code == 0:
                continue
            if tracked_code != 1:
                return False, f"cannot inspect runtime file {relative}: {tracked_err.strip()}"
            try:
                raw = path.read_text(encoding="utf-8")
                value = json.loads(raw)
            except (OSError, UnicodeError, json.JSONDecodeError):
                return False, f"runtime file {relative} was changed; preserving it"
            if not validate(value):
                return False, f"runtime file {relative} was changed; preserving it"
            expected_hash = metadata["Runtime-File-SHA256"].get(relative)
            if expected_hash != hashlib.sha256(path.read_bytes()).hexdigest():
                return False, f"runtime file {relative} was modified; preserving it"
            to_remove.append(path)
        codex_file = worktree / ".codex" / "config.toml"
        if codex_file.exists():
            if codex_file.is_symlink() or not codex_file.is_file():
                return False, "runtime file .codex/config.toml is not a regular file"
            tracked_code, _, tracked_err = await self._git("ls-files", "--error-unmatch", ".codex/config.toml", cwd=worktree)
            if tracked_code not in (0, 1):
                return False, f"cannot inspect runtime file .codex/config.toml: {tracked_err.strip()}"
            if tracked_code == 1:
                try:
                    content = codex_file.read_text(encoding="utf-8")
                except (OSError, UnicodeError):
                    return False, "runtime file .codex/config.toml was changed; preserving it"
                http_match = re.fullmatch(
                    r'\[mcp_servers\.blackboard\]\s*url = "[^"\n]+"\s*'
                    r'(?:http_headers = \{ Authorization = "Bearer [^"\n]+" \}\s*)?',
                    content,
                )
                stdio_match = re.fullmatch(
                    r'\[mcp_servers\.blackboard\]\s*command = "[^"\n]+"\s*args = \[[^\n]+\]\s*',
                    content,
                )
                if not (http_match or stdio_match):
                    return False, "runtime file .codex/config.toml was changed; preserving it"
                expected_hash = metadata["Runtime-File-SHA256"].get(".codex/config.toml")
                if expected_hash != hashlib.sha256(codex_file.read_bytes()).hexdigest():
                    return False, "runtime file .codex/config.toml was modified; preserving it"
                to_remove.append(codex_file)
        for cache_rel in metadata.get("Shared-Cache-Links") or []:
            if isinstance(cache_rel, str):
                cache_path = worktree / cache_rel
                if cache_path.is_symlink():
                    to_remove.append(cache_path)
        for path in to_remove:
            path.unlink()
        return True, ""

    def _install_trailer_hook(
        self,
        wt_path: Path,
        agent_id: str,
        provider: str,
        requested_model: str,
        routed_model: str,
        task_id: str,
        *,
        shared_cache_links: list[str] | None = None,
    ) -> None:
        meta = {
            "Agent-ID": agent_id,
            "Model-Provider": provider,
            "Requested-Model": requested_model,
            "Routed-Model": routed_model,
            "Task-ID": task_id,
            "Shared-Cache-Links": list(shared_cache_links or []),
            "Runtime-File-SHA256": {
                relative: hashlib.sha256((wt_path / relative).read_bytes()).hexdigest()
                for relative in (".mcp.json", ".gemini/settings.json", ".codex/config.toml")
            },
        }
        meta_file = wt_path / ".orch_agent_meta.json"
        meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        meta_file.chmod(0o600)

        def _clean(value: str) -> str:
            return re.sub(r"[\r\n\x00]+", " ", str(value)).strip()

        hook_dir = self.repo_root / ".orch" / "worktree-hooks" / agent_id
        hook_dir.mkdir(parents=True, exist_ok=True)
        hook_path = hook_dir / "prepare-commit-msg"
        # Single-quoted heredoc guarantees trailer values are literal text, never executed by /bin/sh.
        hook_script = (
            "#!/bin/sh\n"
            'MSG_FILE="$1"\n'
            'if [ -z "$MSG_FILE" ] || [ ! -f "$MSG_FILE" ]; then exit 0; fi\n'
            'if grep -q "^Agent-ID:" "$MSG_FILE"; then exit 0; fi\n'
            "cat <<'ORCH_TRAILERS' >> \"$MSG_FILE\"\n"
            "\n"
            f"Agent-ID: {_clean(agent_id)}\n"
            f"Model-Provider: {_clean(provider)}\n"
            f"Requested-Model: {_clean(requested_model)}\n"
            f"Routed-Model: {_clean(routed_model)}\n"
            f"Task-ID: {_clean(task_id)}\n"
            "ORCH_TRAILERS\n"
        )
        hook_path.write_text(hook_script, encoding="utf-8")
        hook_path.chmod(0o700)

    async def _activate_worktree_hook(self, wt_path: Path, agent_id: str) -> None:
        hook_dir = (self.repo_root / ".orch" / "worktree-hooks" / agent_id).resolve()
        if not hook_dir.is_dir():
            return
        code, _, _ = await self._git("config", "extensions.worktreeConfig", "true")
        if code != 0:
            return
        await self._git("config", "--worktree", "core.hooksPath", str(hook_dir), cwd=wt_path)

    def _inject_mcp_configs(
        self,
        wt_path: Path,
        mcp_url: str,
        mcp_token: str | None = None,
        *,
        mcp_transport: str = "http",
        agent_id: str | None = None,
    ) -> None:
        if mcp_transport == "stdio":
            stdio_args = [
                "-m",
                "orch.cli",
                "mcp",
                "stdio",
                "--agent",
                agent_id or wt_path.name,
                "--repo",
                str(self.repo_root),
            ]
            # 1. Claude Code (.mcp.json)
            claude_path = wt_path / ".mcp.json"
            claude_path.write_text(
                json.dumps(
                    {
                        "mcpServers": {
                            "blackboard": {
                                "type": "stdio",
                                "command": sys.executable,
                                "args": stdio_args,
                            }
                        }
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            claude_path.chmod(0o600)

            # 2. Gemini CLI (.gemini/settings.json)
            gemini_dir = wt_path / ".gemini"
            gemini_dir.mkdir(exist_ok=True)
            gemini_path = gemini_dir / "settings.json"
            gemini_path.write_text(
                json.dumps(
                    {
                        "mcpServers": {
                            "blackboard": {
                                "command": sys.executable,
                                "args": stdio_args,
                            }
                        }
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            gemini_path.chmod(0o600)

            # 3. Codex CLI (.codex/config.toml)
            codex_dir = wt_path / ".codex"
            codex_dir.mkdir(exist_ok=True)
            args_toml = ", ".join(json.dumps(part) for part in stdio_args)
            codex_toml = (
                "[mcp_servers.blackboard]\n"
                f"command = {json.dumps(sys.executable)}\n"
                f"args = [{args_toml}]\n"
            )
            codex_path = codex_dir / "config.toml"
            codex_path.write_text(codex_toml, encoding="utf-8")
            codex_path.chmod(0o600)
            return

        headers = {"Authorization": f"Bearer {mcp_token}"} if mcp_token else None

        # 1. Claude Code (.mcp.json)
        claude_entry: dict[str, Any] = {"type": "http", "url": mcp_url}
        if headers:
            claude_entry["headers"] = headers
        claude_path = wt_path / ".mcp.json"
        claude_path.write_text(json.dumps({"mcpServers": {"blackboard": claude_entry}}, indent=2), encoding="utf-8")
        claude_path.chmod(0o600)

        # 2. Gemini CLI (.gemini/settings.json)
        gemini_dir = wt_path / ".gemini"
        gemini_dir.mkdir(exist_ok=True)
        gemini_entry: dict[str, Any] = {"httpUrl": mcp_url}
        if headers:
            gemini_entry["headers"] = headers
        gemini_path = gemini_dir / "settings.json"
        gemini_path.write_text(json.dumps({"mcpServers": {"blackboard": gemini_entry}}, indent=2), encoding="utf-8")
        gemini_path.chmod(0o600)

        # 3. Codex CLI (.codex/config.toml)
        codex_dir = wt_path / ".codex"
        codex_dir.mkdir(exist_ok=True)
        codex_toml = f'[mcp_servers.blackboard]\nurl = "{mcp_url}"\n'
        if mcp_token:
            codex_toml += f'http_headers = {{ Authorization = "Bearer {mcp_token}" }}\n'
        codex_path = codex_dir / "config.toml"
        codex_path.write_text(codex_toml, encoding="utf-8")
        codex_path.chmod(0o600)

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
        cache_excludes = [f":!{rel}" for rel in self.shared_cache_paths]
        code, _, err = await self._git(
            "add", "-A", "--", ".", ":!.mcp.json", ":!.gemini/settings.json", ":!.codex/config.toml", ":!.orch_agent_meta.json", ":!*__pycache__*", ":!*.pyc", *cache_excludes,
            cwd=slot.path, env=env,
        )
        if code != 0:
            raise RuntimeError(f"Unable to stage agent changes: {err}")
        # Models often leave trailing whitespace or extra blank lines at EOF; `git diff --check` in the
        # Merge Gate rejects them, which would cost a whole paid fix turn. Normalize deterministically.
        _, changed, _ = await self._git(
            "diff", "--cached", "--name-only", "--diff-filter=AM", "-z", cwd=slot.path, env=env
        )
        fixed = [name for name in changed.split("\0") if name and _normalize_whitespace(slot.path / name)]
        if fixed:
            await self._git("add", "--", *fixed, cwd=slot.path, env=env)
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
        with tempfile.TemporaryDirectory(prefix="orch-gate-home-") as gate_home:
            return await self._run_gate_commands(worktree, gate_home, results)

    def _gate_invocation(
        self,
        command: list[str],
        worktree: Path,
        gate_home: str,
        *,
        container_name: str | None = None,
    ) -> tuple[list[str], dict[str, str]]:
        extra = {"GIT_AUTHOR_NAME": "orch-merge-gate", "GIT_COMMITTER_NAME": "orch-merge-gate"}
        image = self.merge_gate.container_image
        if image:
            user = f"{os.getuid()}:{os.getgid()}" if hasattr(os, "getuid") else "1000:1000"
            wrapped = ["docker", "run", "--rm"]
            if container_name:
                wrapped.extend(["--name", container_name])
            wrapped.extend([
                "--network=none", "--user", user,
                "--cap-drop=ALL", "--security-opt=no-new-privileges",
                "-e", "HOME=/tmp", "-v", f"{worktree}:/workspace", "-w", "/workspace",
                image, *command,
            ])
            return wrapped, sanitized_process_environment(extra)
        env = sanitized_process_environment(extra)
        if self.merge_gate.isolate_home:
            env.update({
                "HOME": gate_home,
                "XDG_CONFIG_HOME": os.path.join(gate_home, ".config"),
                "XDG_CACHE_HOME": os.path.join(gate_home, ".cache"),
            })
        return command, env

    async def _remove_gate_container(self, container_name: str) -> None:
        """Best-effort removal of a timed-out or cancelled Merge Gate container."""
        try:
            cleanup = await asyncio.create_subprocess_exec(
                "docker", "rm", "-f", container_name,
                env=sanitized_process_environment(),
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            try:
                await asyncio.wait_for(cleanup.communicate(), timeout=5)
            except TimeoutError:
                cleanup.kill()
                await cleanup.communicate()
        except OSError:
            pass

    async def _run_gate_commands(self, worktree: Path, gate_home: str, results: list[str]) -> tuple[bool, str]:
        for command in self.merge_gate.commands:
            if not command or any(not isinstance(part, str) or not part for part in command):
                return False, "Each merge-gate command must be a non-empty argument list"
            try:
                self.firewall.validate(" ".join(command))
            except PermissionError as exc:
                return False, str(exc)
            container_name = f"orch-gate-{uuid.uuid4().hex[:12]}" if self.merge_gate.container_image else None
            try:
                argv, gate_env = self._gate_invocation(
                    command, worktree, gate_home, container_name=container_name
                )
                proc = await asyncio.create_subprocess_exec(
                    *argv,
                    cwd=str(worktree),
                    env=gate_env,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                try:
                    stdout, stderr = await asyncio.wait_for(
                        proc.communicate(), timeout=self.merge_gate.timeout_seconds
                    )
                except TimeoutError:
                    proc.kill()
                    await proc.communicate()
                    if container_name:
                        await self._remove_gate_container(container_name)
                    return False, f"Merge-gate command timed out after {self.merge_gate.timeout_seconds}s: {command[0]}"
                except asyncio.CancelledError:
                    proc.kill()
                    await proc.communicate()
                    if container_name:
                        await self._remove_gate_container(container_name)
                    raise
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

    async def sync_branch_with_base(self, branch: str) -> tuple[bool, str]:
        """Selectively rebase a clean managed agent worktree onto the latest integration branch."""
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
        code, checked, err = await self._git("branch", "--show-current", cwd=worktree)
        if code != 0 or checked.strip() != branch:
            return False, f"Worktree is not on '{branch}': {err or checked.strip()}"
        dirty, dirty_reason = await self._worktree_has_user_changes(worktree)
        if dirty:
            return False, f"Worktree has uncommitted changes ({dirty_reason}); skipping rebase."
        anc_code, _, _ = await self._git("merge-base", "--is-ancestor", base_branch, "HEAD", cwd=worktree)
        if anc_code == 0:
            return True, f"{branch} is already up to date with {base_branch}"
        r_code, r_out, r_err = await self._git("rebase", base_branch, cwd=worktree)
        if r_code != 0:
            await self._git("rebase", "--abort", cwd=worktree)
            return False, f"Rebase conflict on {branch} against {base_branch} (aborted cleanly): {r_err or r_out}"
        return True, f"Rebased {branch} onto {base_branch}"


def _normalize_whitespace(path: Path) -> bool:
    """Strip trailing whitespace and extra EOF blank lines from a text file; True if it changed.

    ponytail: rewrites the whole file, so pre-existing trailing spaces on untouched lines also go.
    """
    if path.is_symlink() or not path.is_file():
        return False
    data = path.read_bytes()
    if b"\0" in data or b"\r" in data:
        return False  # binary or CRLF file: leave as is
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    lines = [line.rstrip(" \t") for line in text.split("\n")]
    normalized = "\n".join(lines).rstrip("\n")
    normalized = normalized + "\n" if normalized else ""
    if normalized == text:
        return False
    path.write_text(normalized, encoding="utf-8")
    return True
