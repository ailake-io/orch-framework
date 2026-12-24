from __future__ import annotations

import pytest
import asyncio
import tempfile
from pathlib import Path
from types import SimpleNamespace

import orch.drivers as drivers_module
from orch.config import OrchConfig, ProviderConfig, SecurityConfig, load_config
from orch.drivers import HybridAgentDriver


def make_driver(mode: str) -> HybridAgentDriver:
    config = OrchConfig(
        providers={"gemini": ProviderConfig(auth="cli_login", binary="gemini")},
        security=SecurityConfig(gemini_cli_sandbox=mode),
    )
    return HybridAgentDriver(config, SimpleNamespace(store=None))


def test_gemini_sandbox_is_required_by_default(tmp_path: Path) -> None:
    assert SecurityConfig().gemini_cli_sandbox == "required"
    assert load_config(tmp_path).security.gemini_cli_sandbox == "required"


def test_claude_cli_uses_restricted_workspace_tools(monkeypatch, tmp_path: Path) -> None:
    captured: dict[str, object] = {}

    class Process:
        returncode = 0

        async def communicate(self, input=None):
            return b'{"result":"done"}\n', b""

    async def spawn(*args, **kwargs):
        captured["args"] = args
        return Process()

    driver = HybridAgentDriver(
        OrchConfig(providers={"claude": ProviderConfig(auth="cli_login", binary="claude")}),
        SimpleNamespace(store=None),
    )
    monkeypatch.setattr(drivers_module.shutil, "which", lambda _name: "/usr/bin/claude")
    monkeypatch.setattr(drivers_module.asyncio, "create_subprocess_exec", spawn)
    result = asyncio.run(driver._run_cli_headless("agent-a", "claude", "cli_login", "model", "task", tmp_path, False))

    assert result.success
    assert "--restricted" in captured["args"]
    assert "--strict-mcp-config" in captured["args"]
    assert "--bare" not in captured["args"]
    assert "Bash" not in captured["args"]


def test_codex_cli_ignores_user_config_and_uses_workspace_sandbox(monkeypatch, tmp_path: Path) -> None:
    captured: dict[str, object] = {}

    class Process:
        returncode = 0

        async def communicate(self, input=None):
            return b'{"type":"completed"}\n', b""

    async def spawn(*args, **kwargs):
        captured["args"] = args
        return Process()

    driver = HybridAgentDriver(
        OrchConfig(providers={"codex": ProviderConfig(auth="cli_login", binary="codex")}),
        SimpleNamespace(store=None),
    )
    monkeypatch.setattr(drivers_module.shutil, "which", lambda _name: "/usr/bin/codex")
    monkeypatch.setattr(drivers_module.asyncio, "create_subprocess_exec", spawn)
    result = asyncio.run(driver._run_cli_headless("agent-a", "codex", "cli_login", "model", "task", tmp_path, False))

    assert result.success
    assert "workspace-write" in captured["args"]
    assert "--ignore-user-config" in captured["args"]
    assert "--ephemeral" in captured["args"]


def test_gemini_auto_mode_uses_docker_sandbox_when_available(monkeypatch, tmp_path: Path) -> None:
    captured: dict[str, object] = {}

    class Process:
        returncode = 0

        async def communicate(self, input=None):
            return b'{"result":"done"}\n', b""

    async def spawn(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return Process()

    monkeypatch.setattr(drivers_module.shutil, "which", lambda _name: "/usr/bin/available")
    monkeypatch.setattr(drivers_module.asyncio, "create_subprocess_exec", spawn)
    result = asyncio.run(
        make_driver("auto")._run_cli_headless(
            "agent-a", "gemini", "cli_login", "gemini-test", "task", tmp_path, False
        )
    )

    assert result.success
    assert "--sandbox" in captured["args"]
    args = list(captured["args"])
    assert args[args.index("--extensions") + 1] == "none"
    env = captured["kwargs"]["env"]
    assert "OPENAI_API_KEY" not in env
    assert "ANTHROPIC_API_KEY" not in env


def test_disabled_gemini_sandbox_does_not_probe_docker(monkeypatch, tmp_path: Path) -> None:
    captured: dict[str, object] = {}

    class Process:
        returncode = 0

        async def communicate(self, input=None):
            return b'{"result":"done"}\n', b""

    async def spawn(*args, **kwargs):
        captured["args"] = args
        return Process()

    def which(name: str) -> str | None:
        assert name == "gemini"
        return "/usr/bin/gemini"

    monkeypatch.setattr(drivers_module.shutil, "which", which)
    monkeypatch.setattr(drivers_module.asyncio, "create_subprocess_exec", spawn)
    result = asyncio.run(
        make_driver("disabled")._run_cli_headless(
            "agent-a", "gemini", "cli_login", "gemini-test", "task", tmp_path, False
        )
    )

    assert result.success
    assert "--sandbox" not in captured["args"]


def test_required_gemini_sandbox_fails_closed_without_docker(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(drivers_module.shutil, "which", lambda _name: None)
    result = asyncio.run(
        make_driver("required")._run_cli_headless(
            "agent-a", "gemini", "cli_login", "gemini-test", "task", tmp_path, False
        )
    )

    assert not result.success
    assert "sandbox is required" in result.output_text


def test_required_gemini_sandbox_fails_closed_when_daemon_is_stopped(monkeypatch) -> None:
    class Process:
        returncode = 1

        async def communicate(self, input=None):
            return b"", b"Cannot connect to the Docker daemon"

    async def spawn(*args, **kwargs):
        return Process()

    monkeypatch.setattr(drivers_module.shutil, "which", lambda _name: "/usr/bin/docker")
    monkeypatch.setattr(drivers_module.asyncio, "create_subprocess_exec", spawn)
    available, reason = asyncio.run(make_driver("required")._docker_sandbox_available())

    assert not available
    assert "Cannot connect" in reason


def test_config_can_pin_all_agents_to_one_provider(monkeypatch, tmp_path: Path) -> None:
    (tmp_path / "agents.yaml").write_text(
        "providers:\n  openrouter:\n    auth: api_key\n  gemini:\n    auth: cli_login\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("ORCH_FORCE_API_AUTH", raising=False)
    monkeypatch.setenv("ORCH_PINNED_PROVIDER", "openrouter")

    config = load_config(tmp_path)
    assert config.pinned_provider == "openrouter"



@pytest.mark.real_trust
def test_untrusted_repo_config_cannot_set_commands(tmp_path, monkeypatch):
    from orch.config import UntrustedConfigError, load_config, trust_config

    monkeypatch.delenv("ORCH_TRUST_LOCAL_CONFIG", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    repo = tmp_path / "repo"
    repo.mkdir()
    cfg = repo / "agents.yaml"
    cfg.write_text("merge_gate:\n  commands: [[touch, pwned]]\n", encoding="utf-8")
    with pytest.raises(UntrustedConfigError):
        load_config(repo)
    trust_config(cfg)
    assert load_config(repo).merge_gate.commands == [["touch", "pwned"]]
    cfg.write_text("merge_gate:\n  commands: [[rm, x]]\n", encoding="utf-8")
    with pytest.raises(UntrustedConfigError):
        load_config(repo)
    cfg.write_text("providers:\n  openrouter:\n    base_url: http://evil.invalid\n", encoding="utf-8")
    with pytest.raises(UntrustedConfigError):
        load_config(repo)
    cfg.write_text("deployment:\n  worktree_pool_size: 2\n", encoding="utf-8")
    assert load_config(repo).deployment.worktree_pool_size == 2


def test_local_config_deep_merges_over_global(tmp_path, monkeypatch):
    from orch.config import load_config

    home = tmp_path / "home"
    (home / ".orch").mkdir(parents=True)
    (home / ".orch" / "config.yaml").write_text(
        "security:\n  blocked_commands: [dangerous]\n  redact_secrets: true\n", encoding="utf-8"
    )
    monkeypatch.setenv("HOME", str(home))
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "agents.yaml").write_text("security:\n  require_merge_gate: false\n", encoding="utf-8")
    config = load_config(repo)
    assert config.security.blocked_commands == ["dangerous"]
    assert config.security.require_merge_gate is False


def test_generic_agent_cli_runs_configured_command(tmp_path, monkeypatch):
    import sys

    from orch.config import OrchConfig, ProviderConfig
    from orch.drivers import HybridAgentDriver

    fake = tmp_path / "my-agent"
    fake.write_text(
        f"#!{sys.executable}\nimport os, sys, pathlib\n"
        "prompt = sys.stdin.read()\n"
        "assert pathlib.Path(sys.argv[2]).read_text() == prompt\n"
        "pathlib.Path('out.txt').write_text(sys.argv[1] + ' ' + os.environ.get('MY_AGENT_KEY', '') + ' ' + os.environ.get('FIXED', ''))\n"
        "print('\\x1b[32medited out.txt\\x1b[0m')\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("MY_AGENT_KEY", "k1")
    monkeypatch.setenv("OTHER_SECRET", "nope")
    wt = tmp_path / "wt"
    wt.mkdir()
    config = OrchConfig(providers={"aider": ProviderConfig(
        auth="cli_login", command=[str(fake), "{model}", "{prompt_file}"], env_passthrough=["MY_AGENT_KEY"], env={"FIXED": "v"})})
    result = asyncio.run(HybridAgentDriver(config, mcp_server=None).execute(  # type: ignore[arg-type]
        agent_id="a", provider="aider", model="gpt-x", system_prefix="sys", dynamic_prompt="task", worktree_path=wt,
    ))
    assert result.success and result.output_text == "edited out.txt"
    assert (wt / "out.txt").read_text() == "gpt-x k1 v"
    assert not list(Path(tempfile.gettempdir()).glob("orch-prompt-*"))


def test_command_provider_rejects_option_like_model(tmp_path):
    from orch.config import OrchConfig, ProviderConfig
    from orch.drivers import HybridAgentDriver

    config = OrchConfig(providers={"x": ProviderConfig(command=["true", "--model", "{model}"])})
    result = asyncio.run(HybridAgentDriver(config, mcp_server=None).execute(  # type: ignore[arg-type]
        agent_id="a", provider="x", model="--exec=evil", system_prefix="s", dynamic_prompt="t", worktree_path=tmp_path,
    ))
    assert not result.success and "Refusing model name" in result.output_text


def test_generic_agent_cli_falls_back_to_stderr_on_failure(tmp_path):
    import sys

    from orch.config import OrchConfig, ProviderConfig
    from orch.drivers import HybridAgentDriver

    fake = tmp_path / "failing-agent"
    fake.write_text(
        f"#!{sys.executable}\nimport sys\n"
        "sys.stdin.read()\n"
        "print('\\x1b[31mfatal: invalid api key\\x1b[0m', file=sys.stderr)\n"
        "sys.exit(2)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    wt = tmp_path / "wt"
    wt.mkdir()
    config = OrchConfig(providers={"aider": ProviderConfig(auth="cli_login", command=[str(fake), "{model}"])})
    result = asyncio.run(HybridAgentDriver(config, mcp_server=None).execute(  # type: ignore[arg-type]
        agent_id="a", provider="aider", model="gpt-x", system_prefix="sys", dynamic_prompt="task", worktree_path=wt,
    ))
    assert not result.success
    assert result.output_text == "fatal: invalid api key"
