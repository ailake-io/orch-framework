from __future__ import annotations

import asyncio
import json
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from orch.config import OrchConfig
from orch.mcp_server import SharedMCPServer
from orch.security import ShellFirewall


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


class HybridAgentDriver:
    """Executes tasks via logged-in CLIs (claude, gemini, codex) OR APIs (OpenRouter, direct SDKs)."""

    def __init__(self, config: OrchConfig, mcp_server: SharedMCPServer) -> None:
        self.config = config
        self.mcp = mcp_server
        self.firewall = ShellFirewall(config.security.blocked_commands)

    async def execute(
        self,
        agent_id: str,
        provider: str,
        model: str,
        system_prefix: str,
        dynamic_prompt: str,
        worktree_path: Path,
        continue_session: bool = False,
    ) -> DriverResult:
        prov_cfg = self.config.providers.get(provider)
        auth_mode = prov_cfg.auth if prov_cfg else "api_key"
        start = time.perf_counter()

        if auth_mode in ("cli_login", "openrouter_cli"):
            res = await self._run_cli_headless(
                agent_id=agent_id,
                provider=provider,
                auth_mode=auth_mode,
                model=model,
                prompt=f"{system_prefix}\n\n{dynamic_prompt}",
                worktree_path=worktree_path,
                continue_session=continue_session,
            )
            if res.rate_limited and self.config.routing_policy.overflow_to_openrouter and os.getenv("OPENROUTER_API_KEY"):
                or_model = self.config.resolve_model("openrouter", "balanced")
                res = await self._run_openrouter_api(
                    agent_id=agent_id,
                    model=or_model,
                    system_prefix=system_prefix,
                    dynamic_prompt=dynamic_prompt,
                    worktree_path=worktree_path,
                )
        elif provider == "openrouter":
            res = await self._run_openrouter_api(
                agent_id=agent_id,
                model=model,
                system_prefix=system_prefix,
                dynamic_prompt=dynamic_prompt,
                worktree_path=worktree_path,
            )
        else:
            res = await self._run_direct_api(
                agent_id=agent_id,
                provider=provider,
                model=model,
                system_prefix=system_prefix,
                dynamic_prompt=dynamic_prompt,
                worktree_path=worktree_path,
            )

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
    ) -> DriverResult:
        env = {**os.environ, "AGENT_ID": agent_id}
        or_key = os.getenv("OPENROUTER_API_KEY", "")

        if provider == "claude":
            cmd = ["claude", "-p", prompt, "--model", model, "--output-format", "stream-json", "--permission-mode", "acceptEdits"]
            if continue_session:
                cmd.append("--continue")
            if auth_mode == "openrouter_cli" and or_key:
                env["ANTHROPIC_BASE_URL"] = "https://openrouter.ai/api"
                env["ANTHROPIC_AUTH_TOKEN"] = or_key
                env["ANTHROPIC_API_KEY"] = ""
                env["ANTHROPIC_DEFAULT_SONNET_MODEL"] = model
        elif provider == "gemini":
            cmd = ["gemini", "-p", prompt, "-m", model, "--output-format", "stream-json"]
        elif provider == "codex":
            cmd = ["codex", "exec", prompt, "-m", model, "--json", "--sandbox", "workspace-write", "--trust"]
            if auth_mode == "openrouter_cli" and or_key:
                env["OPENAI_BASE_URL"] = "https://openrouter.ai/api/v1"
                env["OPENAI_API_KEY"] = or_key
        else:
            return await self._run_openrouter_api(agent_id, model, "", prompt, worktree_path)

        binary = cmd[0]
        if shutil.which(binary) is None:
            return DriverResult(
                agent_id=agent_id,
                provider=provider,
                auth_mode=auth_mode,
                requested_model=model,
                routed_model=model,
                output_text=f"[CLI '{binary}' not found in PATH — configure api_key or install CLI]",
                success=False,
            )

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(worktree_path),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        out_bytes, err_bytes = await proc.communicate()
        stdout = out_bytes.decode("utf-8", errors="ignore")
        stderr = err_bytes.decode("utf-8", errors="ignore")

        rate_limited = "429" in stderr or "rate limit" in stderr.lower()
        collected_text: list[str] = []
        prompt_tokens = 0
        completion_tokens = 0

        for line in stdout.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                evt = json.loads(line)
                if "result" in evt and isinstance(evt["result"], str):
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

        final_text = "\n".join(collected_text).strip() or stdout.strip() or stderr.strip()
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

    async def _run_openrouter_api(
        self,
        agent_id: str,
        model: str,
        system_prefix: str,
        dynamic_prompt: str,
        worktree_path: Path,
    ) -> DriverResult:
        api_key = os.getenv("OPENROUTER_API_KEY", "")
        if not api_key:
            return DriverResult(
                agent_id=agent_id,
                provider="openrouter",
                auth_mode="api_key",
                requested_model=model,
                routed_model=model,
                output_text="[OPENROUTER_API_KEY not set]",
                success=False,
            )

        prov_cfg = self.config.providers.get("openrouter")
        fallbacks = prov_cfg.fallback_chain if prov_cfg else []
        models_list = [model] + [m for m in fallbacks if m != model]

        payload: dict[str, Any] = {
            "model": model,
            "models": models_list[:3],
            "provider": {"sort": prov_cfg.routing if prov_cfg else "throughput"},
            "messages": [
                {"role": "system", "content": system_prefix},
                {"role": "user", "content": dynamic_prompt},
            ],
        }

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/orch-ai/orch",
            "X-Title": "orch-multi-ai-framework",
        }

        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post("https://openrouter.ai/api/v1/chat/completions", json=payload, headers=headers)
            if resp.status_code >= 400:
                return DriverResult(
                    agent_id=agent_id,
                    provider="openrouter",
                    auth_mode="api_key",
                    requested_model=model,
                    routed_model=model,
                    output_text=f"OpenRouter HTTP {resp.status_code}: {resp.text[:300]}",
                    success=False,
                    rate_limited=(resp.status_code == 429),
                )
            data = resp.json()

        choice = (data.get("choices") or [{}])[0]
        content = (choice.get("message") or {}).get("content", "")
        usage = data.get("usage") or {}
        routed = data.get("model", model)

        return DriverResult(
            agent_id=agent_id,
            provider="openrouter",
            auth_mode="api_key",
            requested_model=model,
            routed_model=routed,
            output_text=content,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            cached_tokens=int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            cost_usd=float(usage.get("cost", 0.0) or 0.0),
            success=True,
        )

    async def _run_direct_api(
        self,
        agent_id: str,
        provider: str,
        model: str,
        system_prefix: str,
        dynamic_prompt: str,
        worktree_path: Path,
    ) -> DriverResult:
        # Routes direct API calls cleanly through provider endpoints
        if provider == "openai" or provider == "codex":
            key = os.getenv("OPENAI_API_KEY", "")
            url = "https://api.openai.com/v1/chat/completions"
            headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
            body = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prefix},
                    {"role": "user", "content": dynamic_prompt},
                ],
            }
            async with httpx.AsyncClient(timeout=120.0) as client:
                r = await client.post(url, json=body, headers=headers)
                if r.status_code >= 400:
                    return DriverResult(agent_id, provider, "api_key", model, model, r.text[:300], success=False)
                d = r.json()
            text = d["choices"][0]["message"]["content"]
            u = d.get("usage", {})
            return DriverResult(
                agent_id=agent_id,
                provider=provider,
                auth_mode="api_key",
                requested_model=model,
                routed_model=model,
                output_text=text,
                prompt_tokens=u.get("prompt_tokens", 0),
                completion_tokens=u.get("completion_tokens", 0),
                success=True,
            )

        if provider == "anthropic" or provider == "claude":
            key = os.getenv("ANTHROPIC_API_KEY", "")
            url = "https://api.anthropic.com/v1/messages"
            headers = {
                "x-api-key": key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            }
            body = {
                "model": model,
                "max_tokens": 4096,
                "system": [
                    {"type": "text", "text": system_prefix, "cache_control": {"type": "ephemeral"}}
                ],
                "messages": [{"role": "user", "content": dynamic_prompt}],
            }
            async with httpx.AsyncClient(timeout=120.0) as client:
                r = await client.post(url, json=body, headers=headers)
                if r.status_code >= 400:
                    return DriverResult(agent_id, provider, "api_key", model, model, r.text[:300], success=False)
                d = r.json()
            text = "".join(blk.get("text", "") for blk in d.get("content", []))
            u = d.get("usage", {})
            return DriverResult(
                agent_id=agent_id,
                provider=provider,
                auth_mode="api_key",
                requested_model=model,
                routed_model=model,
                output_text=text,
                prompt_tokens=u.get("input_tokens", 0),
                cached_tokens=u.get("cache_read_input_tokens", 0),
                completion_tokens=u.get("output_tokens", 0),
                success=True,
            )

        if provider == "gemini":
            key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY", "")
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
            body = {
                "systemInstruction": {"parts": [{"text": system_prefix}]},
                "contents": [{"role": "user", "parts": [{"text": dynamic_prompt}]}],
            }
            async with httpx.AsyncClient(timeout=120.0) as client:
                r = await client.post(url, json=body)
                if r.status_code >= 400:
                    return DriverResult(agent_id, provider, "api_key", model, model, r.text[:300], success=False)
                d = r.json()
            cands = d.get("candidates") or [{}]
            parts = ((cands[0].get("content") or {}).get("parts")) or [{}]
            text = "".join(p.get("text", "") for p in parts)
            u = d.get("usageMetadata", {})
            return DriverResult(
                agent_id=agent_id,
                provider=provider,
                auth_mode="api_key",
                requested_model=model,
                routed_model=model,
                output_text=text,
                prompt_tokens=u.get("promptTokenCount", 0),
                cached_tokens=u.get("cachedContentTokenCount", 0),
                completion_tokens=u.get("candidatesTokenCount", 0),
                success=True,
            )

        return DriverResult(agent_id, provider, "api_key", model, model, f"Unsupported provider: {provider}", success=False)
