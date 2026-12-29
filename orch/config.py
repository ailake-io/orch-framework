from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field


AuthMode = Literal["cli_login", "api_key", "openrouter_cli"]
TierName = Literal["fast", "balanced", "reasoning", "long_context"]


class DeploymentConfig(BaseModel):
    mode: Literal["local", "server", "cloud"] = "local"
    worktree_pool_size: int = 4
    mcp_transport: Literal["http", "stdio"] = "http"
    mcp_host: str = "127.0.0.1"
    mcp_port: int = 8765
    db_path: str = ".orch/state.db"
    database_url_env: str = "ORCH_DATABASE_URL"
    webhook_url: str | None = None
    webhook_secret_env: str = "ORCH_WEBHOOK_SECRET"
    prewarm_worktrees: bool = False
    shared_cache_paths: list[str] = Field(default_factory=list)


class ProviderConfig(BaseModel):
    auth: AuthMode = "cli_login"
    binary: str | None = None
    base_url: str | None = None
    # Wire protocol for any provider name: "openai" (Chat Completions, also OpenRouter/Ollama/vLLM/
    # Groq/Together/DeepSeek/Mistral/Azure-compatible gateways...), "anthropic" or "gemini".
    # Inferred from the well-known names; unknown names default to "openai".
    api: Literal["openai", "anthropic", "gemini"] | None = None
    # Environment variable holding the key; defaults to <NAME>_API_KEY (or the vendor's usual name).
    api_key_env: str | None = None
    # Any other agent CLI (aider, opencode, goose, ...): argv run in the worktree. The prompt is sent
    # on stdin and written to a private file; placeholders {model} and {prompt_file} are substituted.
    command: list[str] | None = None
    # Extra environment variables passed to that CLI (e.g. its API key); others are stripped.
    env_passthrough: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)  # fixed vars for command providers (e.g. tool permissions)
    # Set false for models without tool calling: agents then edit through a plain-text protocol.
    tools: bool = True
    routing: str = "throughput"
    timeout_seconds: float = Field(default=120.0, gt=0)  # per HTTP request; raise for slow local models
    cli_timeout_seconds: float = Field(default=900.0, gt=0)  # per CLI subprocess invocation
    max_tool_steps: int = Field(default=32, ge=1, le=200)  # API tool-calling loop iterations
    max_tokens: int = Field(default=8192, ge=256, le=131072)  # max output tokens for direct API calls
    models: dict[str, str] = Field(default_factory=dict)
    fallback_chain: list[str] = Field(default_factory=list)


class RoleTarget(BaseModel):
    provider: str
    tier: str = "balanced"
    model_override: str | None = None
    escalate_to: RoleTarget | None = None
    scope: list[str] = Field(default_factory=list)  # optional relative paths allowed for writes (monorepo support)


class RoutingPolicy(BaseModel):
    triage_router: RoleTarget = Field(
        default_factory=lambda: RoleTarget(provider="gemini", tier="fast")
    )
    # Opt-in: on a CLI 429 the task (prompt + repo map) is sent to a third party, OpenRouter.
    overflow_to_openrouter: bool = False
    roles: dict[str, RoleTarget] = Field(default_factory=dict)
    # With more than two agents, one cheap triage_router call picks which agents the goal needs
    # so idle roles do not spend a full turn each. `orch run --roles` skips the call.
    auto_triage: bool = True
    max_agent_retries: int = Field(default=1, ge=0)  # recovery runs for a failed agent before the pipeline stops
    planner: bool = True  # triage_router writes each agent's task and the acceptance criteria QA checks
    max_review_rounds: int = Field(default=1, ge=0)  # QA rejection -> developer fixes -> QA re-checks
    parallel: bool = False  # run independent agents concurrently in a DAG during `orch run`
    speculative_contracts: bool = True  # planner publishes shared API/type contracts up front in parallel runs
    max_cost_usd: float | None = Field(default=None, gt=0)  # optional per-session spend cap
    model_pricing: dict[str, dict[str, float]] = Field(default_factory=dict)  # optional USD/1M token overrides


class SecurityConfig(BaseModel):
    enforce_path_jail: bool = True
    redact_secrets: bool = True
    require_merge_gate: bool = True
    gemini_cli_sandbox: Literal["auto", "required", "disabled"] = "required"
    # Optional hardened container image for running CLI agents (`docker run --rm --cap-drop=ALL ...`).
    cli_container_image: str | None = None
    blocked_commands: list[str] = Field(
        default_factory=lambda: [
            "rm -rf /",
            "rm -rf ~",
            "git push --force",
            "git push -f",
            "sudo ",
            "chmod 777",
        ]
    )


class HistoryConfig(BaseModel):
    enabled: bool = True
    track_diffs: bool = True
    retention_days: int = Field(default=90, ge=1, le=36500)


class MergeGateConfig(BaseModel):
    """Commands run from the agent worktree before a branch can be merged."""

    commands: list[list[str]] = Field(default_factory=list)
    timeout_seconds: int = Field(default=600, ge=1, le=7200)
    # On failure the agent gets the gate output and this many extra turns to fix its branch.
    max_fix_attempts: int = Field(default=2, ge=0, le=10)
    # Agent-written code (conftest.py, package scripts) runs during the gate. A throwaway HOME keeps
    # ~/.ssh, ~/.aws and CLI login tokens out of reach of $HOME-relative lookups.
    isolate_home: bool = True
    # Strongest option: run each command in this image with no network and only the worktree mounted.
    container_image: str | None = None


class OrchConfig(BaseModel):
    deployment: DeploymentConfig = Field(default_factory=DeploymentConfig)
    providers: dict[str, ProviderConfig] = Field(default_factory=dict)
    routing_policy: RoutingPolicy = Field(default_factory=RoutingPolicy)
    security: SecurityConfig = Field(default_factory=SecurityConfig)
    history: HistoryConfig = Field(default_factory=HistoryConfig)
    merge_gate: MergeGateConfig = Field(default_factory=MergeGateConfig)
    pinned_provider: str | None = None
    pinned_model: str | None = None

    def resolve_model(self, provider: str, tier: str = "balanced", override: str | None = None) -> str:
        if self.pinned_model:
            return self.pinned_model
        if override:
            return override
        prov = self.providers.get(provider)
        if not prov:
            return tier
        return prov.models.get(tier) or next(iter(prov.models.values()), "default")

    def resolve_provider(self, requested_provider: str) -> str:
        if self.pinned_provider:
            return self.pinned_provider
        return requested_provider

    def hot_swap_role(self, role: str, provider: str | None = None, model: str | None = None) -> RoleTarget:
        target = self.routing_policy.roles.get(role)
        if not target:
            target = RoleTarget(provider=provider or "openrouter", tier="balanced")
            self.routing_policy.roles[role] = target
        if provider:
            target.provider = provider
        if model:
            target.model_override = model
        return target

    def pin_all(self, provider: str, model: str) -> None:
        self.pinned_provider = provider
        self.pinned_model = model


def detect_environment() -> dict[str, dict[str, Any]]:
    """Auto-detects authenticated CLIs and environment API keys."""
    home = Path.home()
    status: dict[str, dict[str, Any]] = {
        "claude": {
            "cli_installed": shutil.which("claude") is not None,
            "cli_logged_in": (home / ".claude.json").exists() or (home / ".claude").exists(),
            "api_key_set": bool(os.getenv("ANTHROPIC_API_KEY")),
        },
        "gemini": {
            "cli_installed": shutil.which("gemini") is not None,
            "cli_logged_in": (home / ".gemini").exists(),
            "api_key_set": bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")),
        },
        "codex": {
            "cli_installed": shutil.which("codex") is not None,
            "cli_logged_in": (home / ".codex").exists(),
            "api_key_set": bool(os.getenv("OPENAI_API_KEY")),
        },
        "openrouter": {
            "cli_installed": False,
            "cli_logged_in": False,
            "api_key_set": bool(os.getenv("OPENROUTER_API_KEY")),
        },
    }
    return status


class UntrustedConfigError(ValueError):
    """Repository agents.yaml requests command execution settings that the user has not approved."""


def _trust_store_path() -> Path:
    return Path.home() / ".orch" / "trusted.json"


def _config_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sensitive_config_keys(raw: dict[str, Any]) -> list[str]:
    """Settings in a repository config that execute commands or relax the sandbox."""
    found = [key for key in ("merge_gate", "security") if raw.get(key)]
    deployment = raw.get("deployment") or {}
    if isinstance(deployment, dict):
        for key in ("database_url_env", "webhook_url", "webhook_secret_env", "shared_cache_paths"):
            if deployment.get(key):
                found.append(f"deployment.{key}")
    providers = raw.get("providers") or {}
    if isinstance(providers, dict):
        found += [
            f"providers.{name}.{key}"
            for name, value in providers.items()
            if isinstance(value, dict)
            for key in ("binary", "base_url", "api_key_env", "api", "command", "env_passthrough", "env")
            if value.get(key)
        ]
    return found


def is_config_trusted(path: Path) -> bool:
    if os.getenv("ORCH_TRUST_LOCAL_CONFIG", "").strip() == "1":
        return True
    try:
        trusted = json.loads(_trust_store_path().read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(trusted, dict) and trusted.get(str(path.resolve())) == _config_digest(path)


def trust_config(path: Path) -> None:
    """Record the current content hash of a repository config as approved by the user."""
    store = _trust_store_path()
    store.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    try:
        trusted = json.loads(store.read_text(encoding="utf-8"))
        if not isinstance(trusted, dict):
            trusted = {}
    except (OSError, json.JSONDecodeError):
        trusted = {}
    trusted[str(path.resolve())] = _config_digest(path)
    temporary = store.with_suffix(".tmp")
    temporary.write_text(json.dumps(trusted, indent=2) + "\n", encoding="utf-8")
    temporary.chmod(0o600)
    temporary.replace(store)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def load_config(repo_root: Path) -> OrchConfig:
    local_cfg = repo_root / "agents.yaml"
    global_cfg = Path.home() / ".orch" / "config.yaml"
    raw: dict[str, Any] = {}

    if global_cfg.exists():
        _deep_merge(raw, yaml.safe_load(global_cfg.read_text(encoding="utf-8")) or {})
    if local_cfg.exists():
        local_raw = yaml.safe_load(local_cfg.read_text(encoding="utf-8")) or {}
        sensitive = sensitive_config_keys(local_raw) if isinstance(local_raw, dict) else []
        if sensitive and not is_config_trusted(local_cfg):
            # A cloned repository must not be able to run commands just because orch was started in it.
            raise UntrustedConfigError(
                f"{local_cfg} sets {', '.join(sensitive)}, which can execute commands on this machine. "
                f"Review the file, then run 'orch trust' in {repo_root} (re-run after every change)."
            )
        # Deep merge: a local `security:` block overrides single keys, not the whole global block.
        _deep_merge(raw, local_raw)

    config = build_default_config() if not raw else OrchConfig.model_validate(raw)
    forced_auth = os.getenv("ORCH_FORCE_API_AUTH", "").strip()
    if forced_auth:
        if forced_auth != "api_key":
            raise ValueError("ORCH_FORCE_API_AUTH currently supports only 'api_key'")
        for provider in config.providers.values():
            provider.auth = "api_key"
    pinned_provider = os.getenv("ORCH_PINNED_PROVIDER", "").strip()
    if pinned_provider and pinned_provider.lower() != "multi":
        if pinned_provider not in config.providers:
            raise ValueError(f"ORCH_PINNED_PROVIDER '{pinned_provider}' is not configured in agents.yaml")
        config.pinned_provider = pinned_provider
    return config


def build_default_config() -> OrchConfig:
    env = detect_environment()
    claude_auth: AuthMode = "cli_login" if env["claude"]["cli_logged_in"] else "api_key"
    gemini_auth: AuthMode = "cli_login" if env["gemini"]["cli_logged_in"] else "api_key"
    codex_auth: AuthMode = "cli_login" if env["codex"]["cli_logged_in"] else "api_key"

    return OrchConfig(
        providers={
            "claude": ProviderConfig(
                auth=claude_auth,
                binary="claude",
                models={
                    "fast": "claude-haiku-4-5",
                    "balanced": "claude-sonnet-4-6",
                    "reasoning": "claude-opus-4-6",
                },
            ),
            "gemini": ProviderConfig(
                auth=gemini_auth,
                binary="gemini",
                models={
                    "fast": "gemini-3.5-flash-lite",
                    "balanced": "gemini-3.5-flash",
                    "long_context": "gemini-2.5-pro",
                },
            ),
            "codex": ProviderConfig(
                auth=codex_auth,
                binary="codex",
                models={
                    "fast": "gpt-5-mini",
                    "balanced": "gpt-5.2-codex",
                    "reasoning": "o3",
                },
            ),
            "openrouter": ProviderConfig(
                auth="api_key",
                base_url="https://openrouter.ai/api/v1",
                routing="throughput",
                models={
                    "fast": "qwen/qwen3-coder-30b-a3b-instruct",
                    "balanced": "deepseek/deepseek-v4-flash",
                    "reasoning": "deepseek/deepseek-v4-pro",
                },
                fallback_chain=[
                    "qwen/qwen3-coder-30b-a3b-instruct",
                    "deepseek/deepseek-v4-flash",
                    "google/gemini-3.5-flash-lite",
                ],
            ),
        },
        routing_policy=RoutingPolicy(
            triage_router=RoleTarget(provider="gemini", tier="fast"),
            overflow_to_openrouter=False,
            roles={
                "architect_and_backend": RoleTarget(
                    provider="claude",
                    tier="balanced",
                    escalate_to=RoleTarget(provider="claude", tier="reasoning"),
                ),
                "frontend_and_codebase_scan": RoleTarget(
                    provider="gemini",
                    tier="long_context",
                ),
                "boilerplate_and_migrations": RoleTarget(
                    provider="openrouter",
                    tier="fast",
                ),
                "qa_and_tests": RoleTarget(
                    provider="codex",
                    tier="balanced",
                ),
            },
        ),
    )


_KNOWN_APIS = {
    "openrouter": "openai", "openai": "openai", "codex": "openai",
    "claude": "anthropic", "anthropic": "anthropic", "gemini": "gemini",
}
_DEFAULT_BASE_URLS = {
    "openrouter": "https://openrouter.ai/api/v1",
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
}
_DEFAULT_KEY_ENVS = {
    "openrouter": ("OPENROUTER_API_KEY",), "openai": ("OPENAI_API_KEY",), "codex": ("OPENAI_API_KEY",),
    "claude": ("ANTHROPIC_API_KEY",), "anthropic": ("ANTHROPIC_API_KEY",),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
}


def provider_endpoint(name: str, cfg: ProviderConfig | None) -> tuple[str, str, tuple[str, ...]]:
    """(api protocol, base URL, candidate key env vars) for any provider name."""
    api = (cfg.api if cfg else None) or _KNOWN_APIS.get(name, "openai")
    # Unknown names need an explicit base_url: never send their key to some vendor's default endpoint.
    # A vendor default applies only when the protocol is that name's own; otherwise (unknown name or
    # e.g. claude with api: openai) an explicit base_url is required so no key reaches another vendor.
    default_url = (_DEFAULT_BASE_URLS.get(name) or _DEFAULT_BASE_URLS[api]) if _KNOWN_APIS.get(name) == api else ""
    base_url = (cfg.base_url if cfg else None) or default_url
    if cfg and cfg.api_key_env:
        key_envs: tuple[str, ...] = (cfg.api_key_env,)
    else:
        key_envs = _DEFAULT_KEY_ENVS.get(name, (f"{name.upper().replace('-', '_')}_API_KEY",))
    return api, base_url.rstrip("/"), key_envs
