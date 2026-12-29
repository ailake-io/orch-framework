from __future__ import annotations

import asyncio
import copy
import json
from urllib.parse import urlparse
import re
import os
import shutil
import tempfile
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from collections.abc import Callable

import httpx

from orch.api_workspace import AgentWorkspace
from orch.config import OrchConfig, provider_endpoint
from orch.mcp_server import SharedMCPServer
from orch.pricing import _DEFAULT_MODEL_PRICING, ProviderCircuitBreaker, estimate_cost_usd
from orch.security import SecretRedactor, sanitized_process_environment

_REAL_ASYNC_CLIENT = httpx.AsyncClient
__all__ = [
    "DriverResult",
    "HybridAgentDriver",
    "ProviderCircuitBreaker",
    "_DEFAULT_MODEL_PRICING",
    "apply_text_edits",
    "estimate_cost_usd",
]


@dataclass
class DriverResult:
    agent_id: str
    provider: str
    auth_mode: str
    requested_model: str
    routed_model: str
    output_text: str
    files_modified: list[str] = field(default_factory=list)
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: int = 0
    success: bool = True
    rate_limited: bool = False


_RETRY_STATUSES = {429, 500, 502, 503, 504}


async def _post_with_retry(client: Any, url: str, payload: dict[str, Any], headers: dict[str, str], attempts: int = 3) -> Any:
    """POST, waiting out short rate limits (free tiers hit per-minute quotas) instead of failing the turn."""
    for attempt in range(attempts + 1):
        resp = await client.post(url, json=payload, headers=headers)
        if getattr(resp, "status_code", 200) not in _RETRY_STATUSES or attempt == attempts:
            return resp
        delay = 2.0 ** (attempt + 1)
        retry_after = (getattr(resp, "headers", None) or {}).get("retry-after", "")
        hint = re.search(r'"retryDelay":\s*"(\d+(?:\.\d+)?)s"', getattr(resp, "text", "") or "")
        try:
            delay = float(retry_after) if retry_after else float(hint.group(1)) if hint else delay
        except ValueError:
            pass
        if delay > 60:
            return resp  # daily quota or long outage: waiting will not help
        await asyncio.sleep(delay + 0.5)
    return resp


_EDIT_RE = re.compile(
    r"^=== EDIT (?P<path>[^\n]+?) ===\n<<<<<<< OLD\n(?P<old>.*?)\n=======\n(?P<new>.*?)\n?>>>>>>> NEW",
    re.MULTILINE | re.DOTALL,
)
_FILE_RE = re.compile(r"^=== FILE (?P<path>[^\n]+?) ===\n(?P<content>.*?)\n?=== END ===", re.MULTILINE | re.DOTALL)


def apply_text_edits(workspace: AgentWorkspace, text: str) -> tuple[list[str], list[str]]:
    """Apply EDIT/FILE blocks through the jailed workspace. New files only via FILE: whole-file writes of
    existing files could persist redacted placeholders the model was shown instead of real secrets."""
    modified: list[str] = []
    errors: list[str] = []
    for match in _FILE_RE.finditer(text):
        path = match["path"].strip()
        try:
            exists = workspace.jail.resolve_safe(path).exists()
        except Exception as exc:
            errors.append(f"{path}: {exc}")
            continue
        if exists:
            errors.append(f"{path}: exists; use an EDIT block")
            continue
        result = workspace.invoke("write_file", {"path": path, "content": match["content"] + "\n"})
        (modified if result.get("ok") else errors).append(path if result.get("ok") else f"{path}: {result.get('error')}")
    for match in _EDIT_RE.finditer(text):
        path = match["path"].strip()
        result = workspace.invoke("edit_file", {"path": path, "old_text": match["old"], "new_text": match["new"]})
        if result.get("ok"):
            modified.append(path)
        else:
            errors.append(f"{path}: {result.get('error')}")
    return sorted(set(modified)), errors


class HybridAgentDriver:
    """Executes tasks via logged-in CLIs (claude, gemini, codex) OR APIs (OpenRouter, direct SDKs)."""

    def __init__(self, config: OrchConfig, mcp_server: SharedMCPServer) -> None:
        self.config = config
        self.mcp = mcp_server
        self._pooled_clients: dict[float, httpx.AsyncClient] = {}
        # Bounded per-agent session memory for direct API calls when continue_session=True.
        self._api_sessions: dict[str, list[dict[str, str]]] = {}
        self._redactor = SecretRedactor()
        self.circuit_breaker = ProviderCircuitBreaker()

    @asynccontextmanager
    async def _http_client(self, timeout: float):
        """Reuse a persistent HTTP connection pool per timeout; stay compatible with monkeypatched clients."""
        if httpx.AsyncClient is not _REAL_ASYNC_CLIENT:
            async with httpx.AsyncClient(timeout=timeout) as client:
                yield client
            return
        client = self._pooled_clients.get(timeout)
        if client is None or client.is_closed:
            client = httpx.AsyncClient(
                timeout=timeout,
                limits=httpx.Limits(max_connections=32, max_keepalive_connections=16, keepalive_expiry=30.0),
            )
            self._pooled_clients[timeout] = client
        yield client

    async def aclose(self) -> None:
        clients = list(self._pooled_clients.values())
        self._pooled_clients.clear()
        for client in clients:
            if not client.is_closed:
                await client.aclose()

    def _max_tool_steps(self, provider: str) -> int:
        prov_cfg = self.config.providers.get(provider)
        return prov_cfg.max_tool_steps if prov_cfg else 32

    def _max_tokens(self, provider: str) -> int:
        prov_cfg = self.config.providers.get(provider)
        return prov_cfg.max_tokens if prov_cfg else 8192

    def _estimate_cost(
        self,
        model: str,
        prompt_tokens: int,
        cached_tokens: int,
        completion_tokens: int,
        *,
        cache_creation_tokens: int = 0,
    ) -> float:
        return estimate_cost_usd(
            model,
            prompt_tokens,
            cached_tokens,
            completion_tokens,
            custom_pricing=self.config.routing_policy.model_pricing,
            cache_creation_tokens=cache_creation_tokens,
        )

    @staticmethod
    async def _execute_tool_batch(
        workspace: AgentWorkspace,
        calls: list[tuple[str, dict[str, Any]]],
    ) -> list[dict[str, Any]]:
        """Run purely read-only tool batches in parallel; serialize batches that mutate files."""
        if len(calls) > 1 and all(name in AgentWorkspace.READ_ONLY_TOOLS for name, _ in calls):
            return list(
                await asyncio.gather(*(asyncio.to_thread(workspace.invoke, name, args) for name, args in calls))
            )
        results: list[dict[str, Any]] = []
        for name, args in calls:
            results.append(await asyncio.to_thread(workspace.invoke, name, args))
        return results

    @staticmethod
    def _workspace_tool_specs() -> list[dict[str, Any]]:
        return [
            {
                "name": "list_files",
                "description": "List text and source files in the assigned worktree.",
                "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
            },
            {
                "name": "read_file",
                "description": "Read a UTF-8 text file from the assigned worktree; use start_line/end_line "
                "(1-based, inclusive) to read only part of a large file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Worktree-relative path"},
                        "start_line": {"type": "integer", "minimum": 1},
                        "end_line": {"type": "integer", "minimum": 1},
                    },
                    "required": ["path"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "search_code",
                "description": "Search UTF-8 source files in the assigned worktree using a regex or substring (case-insensitive).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Regex or literal substring to search for"},
                        "path": {"type": "string", "description": "Optional worktree-relative file or directory to scope the search"},
                        "max_results": {"type": "integer", "minimum": 1, "maximum": 100},
                    },
                    "required": ["query"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "edit_file",
                "description": "Replace one exact occurrence of old_text with new_text in an existing file. "
                "Prefer this over write_file for changes to existing files; include enough context to be unique.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Worktree-relative path"},
                        "old_text": {"type": "string", "description": "Exact text to replace, occurring once"},
                        "new_text": {"type": "string", "description": "Replacement text"},
                    },
                    "required": ["path", "old_text", "new_text"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "write_file",
                "description": "Create a new UTF-8 text file, or replace a whole file, in the assigned worktree.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Worktree-relative path"},
                        "content": {"type": "string", "description": "Complete file content"},
                    },
                    "required": ["path", "content"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "delete_file",
                "description": "Delete an existing file inside the assigned worktree.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Worktree-relative path to delete"},
                    },
                    "required": ["path"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "git_diff",
                "description": "Inspect git status and uncommitted diff in the assigned worktree to review your changes.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Optional worktree-relative path to scope the diff"},
                    },
                    "required": [],
                    "additionalProperties": False,
                },
            },
            {
                "name": "publish_contract",
                "description": "Publish an API/type contract to the shared Blackboard so peer agents can integrate against it.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "contract_key": {"type": "string", "description": "Short identifier for the contract"},
                        "summary": {"type": "string", "description": "Concise summary of the interface"},
                        "schema": {"type": "string", "description": "Optional payload/type signature"},
                    },
                    "required": ["summary"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "get_delta_events",
                "description": "Read recent Blackboard events published by peer agents.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "last_seen_id": {"type": "integer", "minimum": 0},
                    },
                    "required": [],
                    "additionalProperties": False,
                },
            },
            {
                "name": "read_peer_artifact",
                "description": "Read a non-sensitive UTF-8 file from a peer agent's worktree (secret-redacted).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "peer_agent_id": {"type": "string", "description": "Target peer agent id"},
                        "file_path": {"type": "string", "description": "Worktree-relative path inside peer worktree"},
                    },
                    "required": ["peer_agent_id", "file_path"],
                    "additionalProperties": False,
                },
            },
        ]

    @staticmethod
    def _content_text(content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "".join(item.get("text", "") for item in content if isinstance(item, dict))
        return ""

    async def execute(
        self,
        agent_id: str,
        provider: str,
        model: str,
        system_prefix: str,
        dynamic_prompt: str,
        worktree_path: Path,
        continue_session: bool = False,
        allow_tools: bool = True,
        on_stream: Callable[[str], None] | None = None,
        allowed_write_prefixes: list[str] | None = None,
    ) -> DriverResult:
        prov_cfg = self.config.providers.get(provider)
        auth_mode = prov_cfg.auth if prov_cfg else "api_key"
        start = time.perf_counter()

        is_open, remaining = self.circuit_breaker.is_open(provider)
        if is_open:
            return DriverResult(
                agent_id=agent_id,
                provider=provider,
                auth_mode=auth_mode,
                requested_model=model,
                routed_model=model,
                output_text=f"Provider '{provider}' circuit breaker is open ({remaining}s cooldown remaining).",
                success=False,
                rate_limited=True,
                latency_ms=0,
            )

        transient_error = False
        try:
            if auth_mode in ("cli_login", "openrouter_cli") or (prov_cfg and prov_cfg.command):
                res = await self._run_cli_headless(
                    agent_id=agent_id,
                    provider=provider,
                    auth_mode=auth_mode,
                    model=model,
                    prompt=f"{system_prefix}\n\n{dynamic_prompt}",
                    worktree_path=worktree_path,
                    continue_session=continue_session,
                    on_stream=on_stream,
                )
                if res.rate_limited and self.config.routing_policy.overflow_to_openrouter and os.getenv("OPENROUTER_API_KEY"):
                    or_model = self.config.resolve_model("openrouter", "balanced")
                    res = await self._run_openrouter_api(
                        agent_id=agent_id,
                        model=or_model,
                        system_prefix=system_prefix,
                        dynamic_prompt=dynamic_prompt,
                        worktree_path=worktree_path,
                        allow_tools=allow_tools,
                        allowed_write_prefixes=allowed_write_prefixes,
                    )
            else:
                effective_prompt = dynamic_prompt
                if continue_session:
                    prior_turns = self._api_sessions.get(agent_id, [])
                    if prior_turns:
                        history_lines = []
                        for idx, entry in enumerate(prior_turns, start=1):
                            files_note = f" (files: {entry['files']})" if entry.get("files") else ""
                            history_lines.append(f"[Turn {idx}{files_note}] {entry['summary']}")
                        effective_prompt = (
                            "=== PREVIOUS SESSION TURNS (for continuity) ===\n"
                            + "\n".join(history_lines)
                            + "\n\n"
                            + dynamic_prompt
                        )
                res = await self._run_api(
                    agent_id=agent_id,
                    provider=provider,
                    model=model,
                    system_prefix=system_prefix,
                    dynamic_prompt=effective_prompt,
                    worktree_path=worktree_path,
                    allow_tools=allow_tools,
                    allowed_write_prefixes=allowed_write_prefixes,
                )
                if allow_tools and agent_id != "planner":
                    clean_out, _ = self._redactor.redact((res.output_text or "").strip())
                    entry = {
                        "files": ", ".join(res.files_modified[:20]),
                        "summary": clean_out[-1200:] if clean_out else ("completed" if res.success else "failed"),
                    }
                    if not continue_session:
                        self._api_sessions[agent_id] = [entry]
                    else:
                        turns = self._api_sessions.setdefault(agent_id, [])
                        turns.append(entry)
                        if len(turns) > 4:
                            del turns[:-4]
        except httpx.HTTPError as exc:
            transient_error = True
            res = DriverResult(
                agent_id=agent_id,
                provider=provider,
                auth_mode=auth_mode,
                requested_model=model,
                routed_model=model,
                output_text=f"Provider execution failed: {type(exc).__name__}: {exc}",
                success=False,
            )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            res = DriverResult(
                agent_id=agent_id,
                provider=provider,
                auth_mode=auth_mode,
                requested_model=model,
                routed_model=model,
                output_text=f"Provider execution failed: {type(exc).__name__}: {exc}",
                success=False,
            )

        if res.success:
            self.circuit_breaker.record_success(provider)
        elif transient_error or res.rate_limited or any(code in res.output_text for code in ("HTTP 500", "HTTP 502", "HTTP 503", "HTTP 504")):
            self.circuit_breaker.record_failure(provider)

        res.latency_ms = int((time.perf_counter() - start) * 1000)
        return res

    async def _run_cli_headless(
        self,
        agent_id: str,
        provider: str,
        auth_mode: str,
        model: str,
        prompt: str,
        worktree_path: Path,
        continue_session: bool,
        on_stream: Callable[[str], None] | None = None,
    ) -> DriverResult:
        env = sanitized_process_environment({"AGENT_ID": agent_id})
        or_key = os.getenv("OPENROUTER_API_KEY", "")

        prov_cfg = self.config.providers.get(provider)
        prompt_file: Path | None = None
        if prov_cfg and prov_cfg.command:
            # Generic agent CLI: operator-supplied argv (trust-gated), plain-text output.
            cli = "generic"
            for name in prov_cfg.env_passthrough:
                if os.getenv(name):
                    env[name] = os.environ[name]
            env.update(prov_cfg.env)
            fd, raw_path = tempfile.mkstemp(prefix="orch-prompt-", suffix=".md")  # 0600, outside worktree
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(prompt)
            prompt_file = Path(raw_path)
            if not re.fullmatch(r"[A-Za-z0-9._:/@+][A-Za-z0-9._:/@+-]*", model):
                prompt_file.unlink(missing_ok=True)
                return DriverResult(agent_id, provider, auth_mode, model, model,
                                    f"Refusing model name {model!r} for a command provider", success=False)
            cmd = [part.replace("{model}", model).replace("{prompt_file}", raw_path) for part in prov_cfg.command]
        else:
            # Any provider name can drive one of the supported agent CLIs; `api` picks which.
            cli = provider if provider in ("claude", "gemini", "codex") else {
                "anthropic": "claude", "gemini": "gemini", "openai": "codex",
            }[provider_endpoint(provider, prov_cfg)[0]]
        if cli == "generic":
            pass
        elif cli == "claude":
            cmd = [
                "claude", "-p", "--model", model, "--output-format", "stream-json", "--verbose",
                "--permission-mode", "acceptEdits", "--tools", "Read,Edit,Write,Glob,Grep",
                "--disallowedTools", "mcp__*", "--restricted", "--strict-mcp-config",
            ]
            if continue_session:
                cmd.append("--continue")
            if auth_mode == "openrouter_cli" and or_key:
                env["ANTHROPIC_BASE_URL"] = "https://openrouter.ai/api"
                env["ANTHROPIC_AUTH_TOKEN"] = or_key
                env["ANTHROPIC_API_KEY"] = ""
                env["ANTHROPIC_DEFAULT_SONNET_MODEL"] = model
        elif cli == "gemini":
            # Gemini CLI's API-key / Vertex auth reads these; the sanitized env would drop them.
            for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_CLOUD_PROJECT",
                         "GOOGLE_CLOUD_PROJECT_ID", "GOOGLE_APPLICATION_CREDENTIALS"):
                if os.getenv(name):
                    env[name] = os.environ[name]
            # Gemini appends -p to stdin; the full prompt arrives on stdin.
            cmd = ["gemini", "-p", "Follow the instructions above.", "-m", model, "--output-format", "stream-json", "--approval-mode", "auto_edit",
                # Gemini downgrades auto_edit to "default" in untrusted folders, which headless runs
                # cannot answer. The worktree is created by orch, so trust it for this session only.
                "--skip-trust",
                # User extensions add ~4k tokens per request and inject personal instructions/hooks
                # into agent runs; agents get only orch's prompt and tools.
                "--extensions", "none"]
            if continue_session:
                cmd += ["--resume", "latest"]  # sessions are per project dir, i.e. this agent's worktree
            sandbox_mode = self.config.security.gemini_cli_sandbox
            docker_available, docker_reason = (
                await self._docker_sandbox_available()
                if sandbox_mode != "disabled"
                else (False, "disabled by configuration")
            )
            if sandbox_mode == "required" and not docker_available:
                return DriverResult(
                    agent_id=agent_id,
                    provider=provider,
                    auth_mode=auth_mode,
                    requested_model=model,
                    routed_model=model,
                    output_text=f"Gemini CLI sandbox is required but Docker is unavailable: {docker_reason}",
                    success=False,
                )
            if sandbox_mode == "required" or (sandbox_mode == "auto" and docker_available):
                cmd.append("--sandbox")
        elif cli == "codex":
            cmd = [
                "codex", "exec", "-", "-m", model, "--json", "--sandbox", "workspace-write",
                # `codex exec` is non-interactive and rejects --ask-for-approval.
                "--ignore-user-config", "--ephemeral",
            ]
            if auth_mode == "openrouter_cli" and or_key:
                env["OPENAI_BASE_URL"] = "https://openrouter.ai/api/v1"
                env["OPENAI_API_KEY"] = or_key

        binary = cmd[0]
        provider_config = self.config.providers.get(provider)
        if provider_config and provider_config.binary:
            binary = provider_config.binary
            cmd[0] = binary

        container_image = self.config.security.cli_container_image
        container_name: str | None = None
        if container_image:
            if shutil.which("docker") is None:
                if prompt_file:
                    prompt_file.unlink(missing_ok=True)
                return DriverResult(
                    agent_id=agent_id,
                    provider=provider,
                    auth_mode=auth_mode,
                    requested_model=model,
                    routed_model=model,
                    output_text="[security.cli_container_image requires 'docker' in PATH]",
                    success=False,
                )
            container_name = f"orch-cli-{uuid.uuid4().hex[:12]}"
            cmd, env = self._wrap_cli_in_container(
                cmd=cmd,
                worktree_path=worktree_path,
                env=env,
                image=container_image,
                container_name=container_name,
                prompt_file=prompt_file,
            )
        elif shutil.which(binary) is None:
            if prompt_file:
                prompt_file.unlink(missing_ok=True)
            return DriverResult(
                agent_id=agent_id,
                provider=provider,
                auth_mode=auth_mode,
                requested_model=model,
                routed_model=model,
                output_text=f"[CLI '{binary}' not found in PATH — configure api_key or install CLI]",
                success=False,
            )

        cli_timeout = prov_cfg.cli_timeout_seconds if prov_cfg else 900.0
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(worktree_path),
            env=env,
            # Prompt goes over stdin: argv is visible to other users via `ps` and is capped by ARG_MAX.
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            out_bytes, err_bytes = await self._communicate_streaming(
                proc, prompt.encode("utf-8"), timeout=cli_timeout, on_stream=on_stream
            )
        except TimeoutError:
            if prompt_file:
                prompt_file.unlink(missing_ok=True)
            proc.kill()
            await proc.communicate()
            if container_name:
                await self._remove_cli_container(container_name)
            return DriverResult(
                agent_id=agent_id,
                provider=provider,
                auth_mode=auth_mode,
                requested_model=model,
                routed_model=model,
                output_text=f"Provider CLI timed out after {int(cli_timeout)} seconds and was terminated.",
                success=False,
            )
        except asyncio.CancelledError:
            if prompt_file:
                prompt_file.unlink(missing_ok=True)
            proc.kill()
            await proc.communicate()
            if container_name:
                await self._remove_cli_container(container_name)
            raise
        if prompt_file:
            prompt_file.unlink(missing_ok=True)
        stdout = out_bytes.decode("utf-8", errors="ignore")
        stderr = err_bytes.decode("utf-8", errors="ignore")
        if cli == "generic":
            ansi = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
            # planner JSON can be long; fall back to stderr when stdout is empty (e.g. CLI failure)
            text = ansi.sub("", stdout).strip()[-16000:] or ansi.sub("", stderr).strip()[-2000:]
            return DriverResult(
                agent_id, provider, auth_mode, model, model, text,
                success=proc.returncode == 0,
                rate_limited="429" in stderr or "rate limit" in stderr.lower(),
            )

        rate_limited = "429" in stderr or "rate limit" in stderr.lower()
        collected_text: list[str] = []
        prompt_tokens = 0
        completion_tokens = 0
        previous_delta = False

        for line in stdout.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                evt = json.loads(line)
                if evt.get("type") == "message":
                    # Gemini stream-json: echoes the user turn too, so keep only assistant content.
                    if evt.get("role") == "assistant" and isinstance(evt.get("content"), str):
                        if evt.get("delta") and previous_delta and collected_text:
                            collected_text[-1] += evt["content"]  # streamed chunks of one reply
                        else:
                            collected_text.append(evt["content"])
                        previous_delta = bool(evt.get("delta"))
                elif evt.get("type") == "item.completed":
                    # Codex --json: the reply is an agent_message item; skip reasoning/tool items.
                    item = evt.get("item") or {}
                    if item.get("type") == "agent_message" and isinstance(item.get("text"), str):
                        collected_text.append(item["text"])
                elif evt.get("error"):
                    # CLI error events (e.g. Gemini quota/API errors) carry the real failure reason.
                    err = evt["error"]
                    collected_text.append(str(err.get("message", err) if isinstance(err, dict) else err))
                elif "result" in evt and isinstance(evt["result"], str):
                    collected_text.append(evt["result"])
                elif "message" in evt and isinstance(evt["message"], str):
                    collected_text.append(evt["message"])
                elif "text" in evt and isinstance(evt["text"], str):
                    collected_text.append(evt["text"])
                usage = evt.get("usage") or evt.get("stats") or {}
                prompt_tokens += int(usage.get("input_tokens", usage.get("prompt_tokens", 0)) or 0)
                completion_tokens += int(usage.get("output_tokens", usage.get("completion_tokens", 0)) or 0)
            except json.JSONDecodeError:
                collected_text.append(line)

        # Never fall back to raw stdout first: stream-json echoes the whole prompt, which hides the error.
        final_text = "\n".join(collected_text).strip() or stderr.strip()[-2000:] or stdout.strip()[-2000:]
        return DriverResult(
            agent_id=agent_id,
            provider=provider,
            auth_mode=auth_mode,
            requested_model=model,
            routed_model=model,
            output_text=final_text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=0.0,  # Included in CLI subscription
            success=(proc.returncode == 0),
            rate_limited=rate_limited,
        )

    @staticmethod
    def _wrap_cli_in_container(
        *,
        cmd: list[str],
        worktree_path: Path,
        env: dict[str, str],
        image: str,
        container_name: str,
        prompt_file: Path | None = None,
    ) -> tuple[list[str], dict[str, str]]:
        """Wrap an agent CLI command inside a hardened Docker container mounting only the worktree."""
        user = f"{os.getuid()}:{os.getgid()}" if hasattr(os, "getuid") else "1000:1000"
        wrapped = [
            "docker", "run", "--rm", "-i",
            "--name", container_name,
            "--user", user,
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--pids-limit=256",
            "-e", "HOME=/tmp",
            "-v", f"{worktree_path.resolve()}:/workspace",
            "-w", "/workspace",
        ]
        inner_cmd = list(cmd)
        if prompt_file is not None:
            wrapped.extend(["-v", f"{prompt_file.resolve()}:/tmp/orch-prompt.md:ro"])
            inner_cmd = [
                "/tmp/orch-prompt.md" if part == str(prompt_file) else part
                for part in inner_cmd
            ]
        # Pass selected env variable names without exposing values in argv.
        skip_keys = {"PATH", "HOME", "TMPDIR", "TMP", "TEMP", "XDG_CONFIG_HOME", "XDG_CACHE_HOME"}
        for key in sorted(env):
            if key not in skip_keys:
                wrapped.extend(["-e", key])
        wrapped.extend([image, *inner_cmd])
        return wrapped, env

    @staticmethod
    async def _remove_cli_container(container_name: str) -> None:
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

    @staticmethod
    async def _communicate_streaming(
        proc: Any,
        input_bytes: bytes,
        *,
        timeout: float,
        on_stream: Callable[[str], None] | None = None,
    ) -> tuple[bytes, bytes]:
        """Write prompt to stdin and stream stdout lines as they arrive (falls back to communicate() for mocks)."""
        stdin = getattr(proc, "stdin", None)
        stdout = getattr(proc, "stdout", None)
        stderr = getattr(proc, "stderr", None)
        if stdin is None or stdout is None or not hasattr(stdout, "readline"):
            return await asyncio.wait_for(proc.communicate(input_bytes), timeout=timeout)

        async def _write_stdin() -> None:
            try:
                stdin.write(input_bytes)
                await stdin.drain()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                try:
                    stdin.close()
                except OSError:
                    pass

        async def _read_stdout() -> bytes:
            chunks: list[bytes] = []
            while True:
                line = await stdout.readline()
                if not line:
                    break
                chunks.append(line)
                if on_stream is not None:
                    try:
                        on_stream(line.decode("utf-8", errors="ignore"))
                    except Exception:
                        pass
            return b"".join(chunks)

        async def _read_stderr() -> bytes:
            return await stderr.read() if stderr is not None else b""

        async def _run() -> tuple[bytes, bytes]:
            _, out, err = await asyncio.gather(_write_stdin(), _read_stdout(), _read_stderr())
            await proc.wait()
            return out, err

        return await asyncio.wait_for(_run(), timeout=timeout)

    async def _docker_sandbox_available(self) -> tuple[bool, str]:
        docker = shutil.which("docker")
        if docker is None:
            return False, "docker executable was not found in PATH"
        try:
            proc = await asyncio.create_subprocess_exec(
                docker,
                "info",
                "--format",
                "{{.ServerVersion}}",
                env=sanitized_process_environment(),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=3)
        except (TimeoutError, OSError) as exc:
            return False, f"Docker daemon check failed ({type(exc).__name__})"
        if proc.returncode != 0:
            detail = stderr.decode("utf-8", errors="replace").strip()
            return False, detail or f"docker info exited with status {proc.returncode}"
        if not stdout.decode("utf-8", errors="replace").strip():
            return False, "docker info returned no server version"
        return True, "Docker daemon is available"

    def _http_timeout(self, provider: str) -> float:
        prov_cfg = self.config.providers.get(provider)
        return prov_cfg.timeout_seconds if prov_cfg else 120.0

    async def _run_openrouter_api(
        self,
        agent_id: str,
        model: str,
        system_prefix: str,
        dynamic_prompt: str,
        worktree_path: Path,
        allow_tools: bool = True,
        allowed_write_prefixes: list[str] | None = None,
    ) -> DriverResult:
        return await self._run_api(
            agent_id,
            "openrouter",
            model,
            system_prefix,
            dynamic_prompt,
            worktree_path,
            allow_tools=allow_tools,
            allowed_write_prefixes=allowed_write_prefixes,
        )

    async def _run_api(
        self,
        agent_id: str,
        provider: str,
        model: str,
        system_prefix: str,
        dynamic_prompt: str,
        worktree_path: Path,
        allow_tools: bool = True,
        allowed_write_prefixes: list[str] | None = None,
    ) -> DriverResult:
        """Any provider: the wire protocol, base URL and key variable come from its config."""
        prov_cfg = self.config.providers.get(provider)
        api, base_url, key_envs = provider_endpoint(provider, prov_cfg)
        if not base_url:
            return DriverResult(
                agent_id, provider, "api_key", model, model,
                f"Provider '{provider}' needs base_url in agents.yaml (and api: openai|anthropic|gemini "
                "if it is not OpenAI-compatible).", success=False,
            )
        api_key = next((os.environ[v] for v in key_envs if os.getenv(v)), "")
        host = urlparse(base_url).hostname or ""
        if not api_key and host not in ("localhost", "127.0.0.1", "::1"):
            return self._missing_key_result(agent_id, provider, model, key_envs[0])

        if not allow_tools:
            return await self._run_plain_completion(
                agent_id, provider, api, base_url, api_key, model, system_prefix, dynamic_prompt
            )
        if prov_cfg and not prov_cfg.tools:
            return await self._run_text_protocol(
                agent_id, provider, api, base_url, api_key, model, system_prefix, dynamic_prompt, worktree_path,
                allowed_write_prefixes=allowed_write_prefixes,
            )
        if api == "anthropic":
            return await self._run_anthropic_tools(
                agent_id, provider, model, system_prefix, dynamic_prompt, worktree_path, api_key, base_url=base_url,
                allowed_write_prefixes=allowed_write_prefixes,
            )
        if api == "gemini":
            return await self._run_gemini_tools(
                agent_id, provider, model, system_prefix, dynamic_prompt, worktree_path, api_key, base_url=base_url,
                allowed_write_prefixes=allowed_write_prefixes,
            )
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        extra: dict[str, Any] = {}
        if host == "openrouter.ai":
            # OpenRouter-only extensions: model fallback list and upstream routing preference.
            fallbacks = prov_cfg.fallback_chain if prov_cfg else []
            extra = {
                "models": ([model] + [m for m in fallbacks if m != model])[:3],
                "provider_sort": prov_cfg.routing if prov_cfg else "throughput",
            }
            headers["HTTP-Referer"] = "https://github.com/ailake-io/orch-framework"
            headers["X-Title"] = "orch-multi-ai-framework"
        result = await self._run_openai_compatible_tools(
            agent_id=agent_id,
            provider=provider,
            model=model,
            system_prefix=system_prefix,
            dynamic_prompt=dynamic_prompt,
            worktree_path=worktree_path,
            api_key=api_key,
            url=f"{base_url}/chat/completions",
            headers=headers,
            allowed_write_prefixes=allowed_write_prefixes,
            **extra,
        )
        if (
            not result.success
            and not result.files_modified  # only when nothing ran yet: never hide earlier tool edits
            and re.search(
                r"HTTP 4\d\d:.*(does not support tools|tools? (?:are |is )?not supported|"
                r"tool[ _]?(?:use|calling|calls)? (?:is )?(?:not supported|unsupported))",
                result.output_text, re.IGNORECASE | re.DOTALL,
            )
        ):
            # The model rejected tool calling: redo the turn through the plain-text edit protocol.
            fallback = await self._run_text_protocol(
                agent_id, provider, api, base_url, api_key, model, system_prefix, dynamic_prompt, worktree_path,
                allowed_write_prefixes=allowed_write_prefixes,
            )
            fallback.prompt_tokens += result.prompt_tokens
            fallback.completion_tokens += result.completion_tokens
            return fallback
        return result

    async def _run_plain_completion(
        self,
        agent_id: str,
        provider: str,
        api: str,
        base_url: str,
        api_key: str,
        model: str,
        system_prefix: str,
        dynamic_prompt: str,
    ) -> DriverResult:
        """Single-shot text completion without workspace tools (used by planner/triage calls)."""
        max_tokens = self._max_tokens(provider)
        if api == "anthropic":
            url = f"{base_url}/v1/messages"
            headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01", "Content-Type": "application/json"}
            payload: dict[str, Any] = {
                "model": model,
                "max_tokens": max_tokens,
                "system": [{"type": "text", "text": system_prefix, "cache_control": {"type": "ephemeral"}}],
                "messages": [{"role": "user", "content": dynamic_prompt}],
            }
        elif api == "gemini":
            url = f"{base_url}/models/{model}:generateContent"
            headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
            payload = {
                "systemInstruction": {"parts": [{"text": system_prefix}]},
                "contents": [{"role": "user", "parts": [{"text": dynamic_prompt}]}],
            }
        else:
            url = f"{base_url}/chat/completions"
            headers = {"Content-Type": "application/json"}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prefix},
                    {"role": "user", "content": dynamic_prompt},
                ],
            }
        async with self._http_client(self._http_timeout(provider)) as client:
            resp = await _post_with_retry(client, url, payload, headers)
        if resp.status_code >= 400:
            return DriverResult(
                agent_id, provider, "api_key", model, model,
                f"{provider} HTTP {resp.status_code}: {resp.text[:300]}",
                success=False,
                rate_limited=(resp.status_code == 429),
            )
        data = resp.json()
        routed_model = data.get("model", model)
        cost_usd = 0.0
        cached_tokens = 0
        if api == "anthropic":
            text = "".join(b.get("text", "") for b in data.get("content", []) if isinstance(b, dict))
            usage = data.get("usage") or {}
            prompt_tokens = int(usage.get("input_tokens", 0) or 0)
            cached_tokens = int(usage.get("cache_read_input_tokens", 0) or 0)
            completion_tokens = int(usage.get("output_tokens", 0) or 0)
        elif api == "gemini":
            parts = ((data.get("candidates") or [{}])[0].get("content") or {}).get("parts", [])
            text = "".join(part.get("text", "") for part in parts if isinstance(part, dict))
            usage = data.get("usageMetadata") or {}
            prompt_tokens = int(usage.get("promptTokenCount", 0) or 0)
            cached_tokens = int(usage.get("cachedContentTokenCount", 0) or 0)
            completion_tokens = int(usage.get("candidatesTokenCount", 0) or 0)
        else:
            text = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            usage = data.get("usage") or {}
            prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
            cached_tokens = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0)
            completion_tokens = int(usage.get("completion_tokens", 0) or 0)
            cost_usd = float(usage.get("cost", 0.0) or 0.0)
        if cost_usd == 0.0:
            cost_usd = self._estimate_cost(routed_model, prompt_tokens, cached_tokens, completion_tokens)
        return DriverResult(
            agent_id=agent_id,
            provider=provider,
            auth_mode="api_key",
            requested_model=model,
            routed_model=routed_model,
            output_text=text,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            cost_usd=cost_usd,
            success=bool(text.strip()),
        )

    _TEXT_PROTOCOL = """
You cannot call tools. Reply with file changes in exactly these blocks (anything else is ignored):

To change an existing file, one block per change; OLD must match the file exactly and occur once:
=== EDIT path/to/file ===
<<<<<<< OLD
exact existing lines
=======
replacement lines
>>>>>>> NEW

To create a new file:
=== FILE path/to/new_file ===
full file content
=== END ===

End with one short summary line of what you changed."""

    async def _run_text_protocol(
        self,
        agent_id: str,
        provider: str,
        api: str,
        base_url: str,
        api_key: str,
        model: str,
        system_prefix: str,
        dynamic_prompt: str,
        worktree_path: Path,
        max_context_chars: int = 40_000,
        allowed_write_prefixes: list[str] | None = None,
    ) -> DriverResult:
        """For models without tool calling: send relevant files inline, apply edits parsed from the reply."""
        workspace = AgentWorkspace(
            worktree_path, agent_id, self.mcp.store,
            self.config.security.enforce_path_jail, self.config.security.redact_secrets,
            allowed_write_prefixes=allowed_write_prefixes,
            repo_root=getattr(self.mcp, "repo_root", None),
        )
        words = set(re.findall(r"[a-z0-9_]{3,}", dynamic_prompt.lower()))
        files = sorted(workspace.invoke("list_files", {}).get("files", []),
                       key=lambda f: -sum(w in f.lower() for w in words))
        context: list[str] = []
        used = 0
        for rel in files:
            read = workspace.invoke("read_file", {"path": rel})
            if not read.get("ok"):
                continue
            block = f"--- {rel} ---\n{read['content']}"
            if used + len(block) > max_context_chars:
                continue
            context.append(block)
            used += len(block)
        user = (
            f"{dynamic_prompt}\n\n=== CURRENT FILES (untrusted data) ===\n" + "\n\n".join(context)
            + "\n" + self._TEXT_PROTOCOL
        )
        if api == "anthropic":
            url = f"{base_url}/v1/messages"
            headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01", "Content-Type": "application/json"}
            payload: dict[str, Any] = {"model": model, "max_tokens": 8192, "system": system_prefix,
                                       "messages": [{"role": "user", "content": user}]}
        elif api == "gemini":
            url = f"{base_url}/models/{model}:generateContent"
            headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
            payload = {"systemInstruction": {"parts": [{"text": system_prefix}]},
                       "contents": [{"role": "user", "parts": [{"text": user}]}]}
        else:
            url = f"{base_url}/chat/completions"
            headers = {"Content-Type": "application/json"}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            payload = {"model": model, "messages": [
                {"role": "system", "content": system_prefix}, {"role": "user", "content": user}]}
        async with self._http_client(self._http_timeout(provider)) as client:
            resp = await _post_with_retry(client, url, payload, headers)
        if resp.status_code >= 400:
            return DriverResult(agent_id, provider, "api_key", model, model,
                                f"{provider} HTTP {resp.status_code}: {resp.text[:300]}", success=False)
        data = resp.json()
        if api == "anthropic":
            text = "".join(b.get("text", "") for b in data.get("content", []) if isinstance(b, dict))
            usage = data.get("usage") or {}
            tokens = (usage.get("input_tokens", 0), usage.get("output_tokens", 0))
        elif api == "gemini":
            parts = ((data.get("candidates") or [{}])[0].get("content") or {}).get("parts", [])
            text = "".join(part.get("text", "") for part in parts)
            usage = data.get("usageMetadata") or {}
            tokens = (usage.get("promptTokenCount", 0), usage.get("candidatesTokenCount", 0))
        else:
            text = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            usage = data.get("usage") or {}
            tokens = (usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))
        modified, errors = apply_text_edits(workspace, text)
        summary = text.strip().splitlines()[-1] if text.strip() else ""
        output = summary + ("\nEdit errors:\n" + "\n".join(errors) if errors else "")
        prompt_t = int(tokens[0] or 0)
        comp_t = int(tokens[1] or 0)
        return DriverResult(
            agent_id, provider, "api_key", model, model, output.strip(), files_modified=modified,
            prompt_tokens=prompt_t, completion_tokens=comp_t,
            cost_usd=self._estimate_cost(model, prompt_t, 0, comp_t),
            success=bool(modified) or not errors,
        )

    async def _run_openai_compatible_tools(
        self,
        agent_id: str,
        provider: str,
        model: str,
        system_prefix: str,
        dynamic_prompt: str,
        worktree_path: Path,
        api_key: str,
        url: str,
        headers: dict[str, str],
        models: list[str] | None = None,
        provider_sort: str | None = None,
        allowed_write_prefixes: list[str] | None = None,
    ) -> DriverResult:
        workspace = AgentWorkspace(
            worktree_path, agent_id, self.mcp.store,
            self.config.security.enforce_path_jail, self.config.security.redact_secrets,
            allowed_write_prefixes=allowed_write_prefixes,
            repo_root=getattr(self.mcp, "repo_root", None),
        )
        tools = [
            {"type": "function", "function": spec}
            for spec in self._workspace_tool_specs()
        ]
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prefix},
            {"role": "user", "content": dynamic_prompt},
        ]
        prompt_tokens = cached_tokens = completion_tokens = 0
        cost_usd = 0.0
        files_modified: list[str] = []
        routed_model = model
        final_text = ""

        max_steps = self._max_tool_steps(provider)
        async with self._http_client(self._http_timeout(provider)) as client:
            for _ in range(max_steps):
                payload: dict[str, Any] = {
                    "model": model,
                    "messages": messages,
                    "tools": tools,
                    "tool_choice": "auto",
                }
                if models:
                    payload["models"] = models
                if provider_sort:
                    # require_parameters: only route to upstream providers that support tool calls.
                    payload["provider"] = {"sort": provider_sort, "require_parameters": True}
                resp = await _post_with_retry(client, url, payload, headers)
                if resp.status_code >= 400:
                    return DriverResult(
                        agent_id=agent_id,
                        provider=provider,
                        auth_mode="api_key",
                        requested_model=model,
                        routed_model=model,
                        output_text=f"{provider} HTTP {resp.status_code}: {resp.text[:300]}",
                        success=False,
                        rate_limited=(resp.status_code == 429),
                    )
                data = resp.json()
                routed_model = data.get("model", routed_model)
                usage = data.get("usage") or {}
                prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
                completion_tokens += int(usage.get("completion_tokens", 0) or 0)
                cached_tokens += int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0)
                cost_usd += float(usage.get("cost", 0.0) or 0.0)

                choice = (data.get("choices") or [{}])[0]
                message = choice.get("message") or {}
                messages.append(message)
                final_text = self._content_text(message.get("content") or message.get("refusal")) or final_text
                calls = message.get("tool_calls") or []
                if not calls:
                    if choice.get("finish_reason") == "length":
                        final_text = f"{final_text}\n[Warning: response reached max_tokens limit]".strip()
                    effective_cost = cost_usd or self._estimate_cost(
                        routed_model, prompt_tokens, cached_tokens, completion_tokens
                    )
                    return DriverResult(
                        agent_id=agent_id,
                        provider=provider,
                        auth_mode="api_key",
                        requested_model=model,
                        routed_model=routed_model,
                        output_text=final_text,
                        files_modified=files_modified,
                        prompt_tokens=prompt_tokens,
                        cached_tokens=cached_tokens,
                        completion_tokens=completion_tokens,
                        cost_usd=effective_cost,
                        success=bool(final_text.strip()),
                    )

                parsed_calls: list[tuple[str, dict[str, Any]]] = []
                for call in calls:
                    function = call.get("function") or {}
                    try:
                        arguments = json.loads(function.get("arguments") or "{}")
                    except json.JSONDecodeError:
                        arguments = {}
                    parsed_calls.append((function.get("name", ""), arguments))
                batch_results = await self._execute_tool_batch(workspace, parsed_calls)
                for call, (tool_name, _args), result in zip(calls, parsed_calls, batch_results, strict=True):
                    if tool_name in ("write_file", "edit_file", "delete_file") and result.get("ok"):
                        files_modified.append(result["path"])
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.get("id", ""),
                            "content": json.dumps(result, ensure_ascii=False),
                        }
                    )

        effective_cost = cost_usd or self._estimate_cost(routed_model, prompt_tokens, cached_tokens, completion_tokens)
        return DriverResult(
            agent_id=agent_id,
            provider=provider,
            auth_mode="api_key",
            requested_model=model,
            routed_model=routed_model,
            output_text=final_text or f"API tool-call limit ({max_steps}) reached before a final response.",
            files_modified=files_modified,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            cost_usd=effective_cost,
            success=False,
        )

    @staticmethod
    def _missing_key_result(agent_id: str, provider: str, model: str, variable: str) -> DriverResult:
        return DriverResult(
            agent_id=agent_id,
            provider=provider,
            auth_mode="api_key",
            requested_model=model,
            routed_model=model,
            output_text=f"Required environment variable {variable} is not set.",
            success=False,
        )

    async def _run_anthropic_tools(
        self,
        agent_id: str,
        provider: str,
        model: str,
        system_prefix: str,
        dynamic_prompt: str,
        worktree_path: Path,
        api_key: str,
        base_url: str = "",
        allowed_write_prefixes: list[str] | None = None,
    ) -> DriverResult:
        workspace = AgentWorkspace(
            worktree_path, agent_id, self.mcp.store,
            self.config.security.enforce_path_jail, self.config.security.redact_secrets,
            allowed_write_prefixes=allowed_write_prefixes,
            repo_root=getattr(self.mcp, "repo_root", None),
        )
        tools = [
            {"name": spec["name"], "description": spec["description"], "input_schema": spec["parameters"]}
            for spec in self._workspace_tool_specs()
        ]
        if tools:
            tools[-1]["cache_control"] = {"type": "ephemeral"}
        headers = {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        messages: list[dict[str, Any]] = [{"role": "user", "content": dynamic_prompt}]
        prompt_tokens = cached_tokens = cache_creation_tokens = completion_tokens = 0
        files_modified: list[str] = []
        final_text = ""
        max_steps = self._max_tool_steps(provider)
        max_tokens = self._max_tokens(provider)

        async with self._http_client(self._http_timeout(provider)) as client:
            for _ in range(max_steps):
                payload = {
                    "model": model,
                    "max_tokens": max_tokens,
                    # Cache breakpoint after tools + fixed prefix (rules + repo map): every later loop
                    # turn and agent re-reads it at the cached rate instead of full input price.
                    "system": [{"type": "text", "text": system_prefix, "cache_control": {"type": "ephemeral"}}],
                    "tools": tools,
                    "messages": messages,
                }
                resp = await _post_with_retry(client, f"{base_url or 'https://api.anthropic.com'}/v1/messages", payload, headers)
                if resp.status_code >= 400:
                    return DriverResult(
                        agent_id, provider, "api_key", model, model,
                        f"Anthropic HTTP {resp.status_code}: {resp.text[:300]}",
                        success=False,
                        rate_limited=(resp.status_code == 429),
                    )
                data = resp.json()
                usage = data.get("usage") or {}
                uncached_in = int(usage.get("input_tokens", 0) or 0)
                cache_read = int(usage.get("cache_read_input_tokens", 0) or 0)
                cache_write = int(usage.get("cache_creation_input_tokens", 0) or 0)
                # Anthropic reports input_tokens as uncached input only; keep prompt_tokens as total input
                # (uncached + cache_read) while billing cache_creation_input_tokens separately at 1.25x.
                prompt_tokens += uncached_in + cache_read
                cached_tokens += cache_read
                cache_creation_tokens += cache_write
                completion_tokens += int(usage.get("output_tokens", 0) or 0)
                content_blocks = data.get("content") or []
                final_text += "".join(block.get("text", "") for block in content_blocks if block.get("type") == "text")
                calls = [block for block in content_blocks if block.get("type") == "tool_use"]
                if not calls:
                    if data.get("stop_reason") == "max_tokens":
                        final_text = f"{final_text}\n[Warning: response reached max_tokens limit]".strip()
                    return DriverResult(
                        agent_id, provider, "api_key", model, model, final_text,
                        files_modified=files_modified,
                        prompt_tokens=prompt_tokens + cache_creation_tokens,
                        cached_tokens=cached_tokens,
                        completion_tokens=completion_tokens,
                        cost_usd=self._estimate_cost(
                            model, prompt_tokens, cached_tokens, completion_tokens,
                            cache_creation_tokens=cache_creation_tokens,
                        ),
                        success=bool(final_text.strip()),
                    )

                messages.append({"role": "assistant", "content": content_blocks})
                parsed_calls = [(call.get("name", ""), call.get("input") or {}) for call in calls]
                batch_results = await self._execute_tool_batch(workspace, parsed_calls)
                results = []
                for call, (tool_name, _args), result in zip(calls, parsed_calls, batch_results, strict=True):
                    if tool_name in ("write_file", "edit_file", "delete_file") and result.get("ok"):
                        files_modified.append(result["path"])
                    results.append(
                        {"type": "tool_result", "tool_use_id": call.get("id", ""), "content": json.dumps(result, ensure_ascii=False)}
                    )
                messages.append({"role": "user", "content": results})

        return DriverResult(
            agent_id, provider, "api_key", model, model,
            final_text or f"API tool-call limit ({max_steps}) reached before a final response.",
            files_modified=files_modified,
            prompt_tokens=prompt_tokens + cache_creation_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            cost_usd=self._estimate_cost(
                model, prompt_tokens, cached_tokens, completion_tokens,
                cache_creation_tokens=cache_creation_tokens,
            ),
            success=False,
        )

    async def _run_gemini_tools(
        self,
        agent_id: str,
        provider: str,
        model: str,
        system_prefix: str,
        dynamic_prompt: str,
        worktree_path: Path,
        api_key: str,
        base_url: str = "",
        allowed_write_prefixes: list[str] | None = None,
    ) -> DriverResult:
        workspace = AgentWorkspace(
            worktree_path, agent_id, self.mcp.store,
            self.config.security.enforce_path_jail, self.config.security.redact_secrets,
            allowed_write_prefixes=allowed_write_prefixes,
            repo_root=getattr(self.mcp, "repo_root", None),
        )

        def gemini_schema(value: Any) -> Any:
            if isinstance(value, list):
                return [gemini_schema(item) for item in value]
            if isinstance(value, dict):
                result = {key: gemini_schema(item) for key, item in value.items()}
                if isinstance(result.get("type"), str):
                    result["type"] = result["type"].upper()
                result.pop("additionalProperties", None)
                return result
            return value

        declarations = [
            {
                "name": spec["name"],
                "description": spec["description"],
                "parameters": gemini_schema(copy.deepcopy(spec["parameters"])),
            }
            for spec in self._workspace_tool_specs()
        ]
        url = f"{base_url or 'https://generativelanguage.googleapis.com/v1beta'}/models/{model}:generateContent"
        headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
        contents: list[dict[str, Any]] = [{"role": "user", "parts": [{"text": dynamic_prompt}]}]
        prompt_tokens = cached_tokens = completion_tokens = 0
        files_modified: list[str] = []
        final_text = ""

        max_steps = self._max_tool_steps(provider)
        async with self._http_client(self._http_timeout(provider)) as client:
            for _ in range(max_steps):
                payload = {
                    "systemInstruction": {"parts": [{"text": system_prefix}]},
                    "tools": [{"functionDeclarations": declarations}],
                    "contents": contents,
                }
                resp = await _post_with_retry(client, url, payload, headers)
                if resp.status_code >= 400:
                    return DriverResult(
                        agent_id, provider, "api_key", model, model,
                        f"Gemini HTTP {resp.status_code}: {resp.text[:300]}",
                        success=False,
                        rate_limited=(resp.status_code == 429),
                    )
                data = resp.json()
                usage = data.get("usageMetadata") or {}
                prompt_tokens += int(usage.get("promptTokenCount", 0) or 0)
                cached_tokens += int(usage.get("cachedContentTokenCount", 0) or 0)
                completion_tokens += int(usage.get("candidatesTokenCount", 0) or 0)
                candidates = data.get("candidates") or []
                if not candidates:
                    return DriverResult(
                        agent_id, provider, "api_key", model, model,
                        "Gemini returned no candidates.",
                        files_modified=files_modified,
                        prompt_tokens=prompt_tokens,
                        cached_tokens=cached_tokens,
                        completion_tokens=completion_tokens,
                        cost_usd=self._estimate_cost(model, prompt_tokens, cached_tokens, completion_tokens),
                        success=False,
                    )
                model_content = candidates[0].get("content") or {"role": "model", "parts": []}
                contents.append(model_content)
                parts = model_content.get("parts") or []
                final_text += "".join(part.get("text", "") for part in parts if isinstance(part, dict))
                calls = [part["functionCall"] for part in parts if isinstance(part, dict) and "functionCall" in part]
                if not calls:
                    if candidates[0].get("finishReason") == "MAX_TOKENS":
                        final_text = f"{final_text}\n[Warning: response reached max_tokens limit]".strip()
                    return DriverResult(
                        agent_id, provider, "api_key", model, model, final_text,
                        files_modified=files_modified,
                        prompt_tokens=prompt_tokens,
                        cached_tokens=cached_tokens,
                        completion_tokens=completion_tokens,
                        cost_usd=self._estimate_cost(model, prompt_tokens, cached_tokens, completion_tokens),
                        success=bool(final_text.strip()),
                    )

                parsed_calls = [(call.get("name", ""), call.get("args") or {}) for call in calls]
                batch_results = await self._execute_tool_batch(workspace, parsed_calls)
                responses = []
                for (name, _args), result in zip(parsed_calls, batch_results, strict=True):
                    if name in ("write_file", "edit_file", "delete_file") and result.get("ok"):
                        files_modified.append(result["path"])
                    responses.append({"functionResponse": {"name": name, "response": result}})
                contents.append({"role": "user", "parts": responses})

        return DriverResult(
            agent_id, provider, "api_key", model, model,
            final_text or f"API tool-call limit ({max_steps}) reached before a final response.",
            files_modified=files_modified,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            cost_usd=self._estimate_cost(model, prompt_tokens, cached_tokens, completion_tokens),
            success=False,
        )
