from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import orch.drivers as drivers_module
from orch.config import OrchConfig, ProviderConfig
from orch.drivers import HybridAgentDriver
from orch.storage import BlackboardStore


class FakeResponse:
    status_code = 200

    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    def json(self) -> dict[str, Any]:
        return self.payload


class FakeClient:
    def __init__(self, _timeout: float, responses: list[dict[str, Any]]) -> None:
        self.responses = responses
        self.calls: list[dict[str, Any]] = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return None

    async def post(self, _url: str, *, json: dict[str, Any], headers: dict[str, str]):
        self.calls.append({"payload": json, "headers": headers})
        return FakeResponse(self.responses.pop(0))


def install_fake_client(monkeypatch, responses: list[dict[str, Any]]) -> list[FakeClient]:
    instances: list[FakeClient] = []

    def factory(timeout: float):
        client = FakeClient(timeout, list(responses))
        instances.append(client)
        return client

    monkeypatch.setattr(drivers_module.httpx, "AsyncClient", factory)
    return instances


def make_driver(root: Path, provider: str) -> tuple[HybridAgentDriver, Path]:
    worktree = root / "worktree"
    worktree.mkdir()
    store = BlackboardStore(root / ".orch" / "state.db")
    config = OrchConfig(providers={provider: ProviderConfig(auth="api_key")})
    return HybridAgentDriver(config, SimpleNamespace(store=store)), worktree


@pytest.mark.parametrize("provider", ["openai", "openrouter"])
def test_openai_compatible_api_tool_loop_writes_to_worktree(monkeypatch, tmp_path: Path, provider: str) -> None:
    responses = [
        {
            "model": "resolved-model",
            "choices": [{
                "message": {
                    "tool_calls": [{
                        "id": "call-1",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps({"path": "src/generated.py", "content": "VALUE = 1\n"}),
                        },
                    }]
                }
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2},
        },
        {"model": "resolved-model", "choices": [{"message": {"content": "Done"}}]},
    ]
    clients = install_fake_client(monkeypatch, responses)
    driver, worktree = make_driver(tmp_path, provider)
    method = driver._run_openrouter_api if provider == "openrouter" else driver._run_openai_compatible_tools

    if provider == "openrouter":
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
        result = asyncio.run(method("agent-a", "model-a", "system", "task", worktree))
    else:
        result = asyncio.run(
            method(
                agent_id="agent-a", provider=provider, model="model-a", system_prefix="system",
                dynamic_prompt="task", worktree_path=worktree, api_key="test-key",
                url="https://api.example.invalid/chat", headers={"Authorization": "Bearer test-key"},
            )
        )

    assert result.success
    assert result.output_text == "Done"
    assert result.files_modified == ["src/generated.py"]
    assert (worktree / "src/generated.py").read_text(encoding="utf-8") == "VALUE = 1\n"
    assert len(clients[0].calls) == 2


def test_anthropic_api_tool_loop_writes_to_worktree(monkeypatch, tmp_path: Path) -> None:
    responses = [
        {"content": [{"type": "tool_use", "id": "call-1", "name": "write_file", "input": {
            "path": "src/generated.py", "content": "VALUE = 2\n"
        }}], "usage": {"input_tokens": 8, "output_tokens": 3}},
        {"content": [{"type": "text", "text": "Done"}], "usage": {"input_tokens": 1, "output_tokens": 2}},
    ]
    clients = install_fake_client(monkeypatch, responses)
    driver, worktree = make_driver(tmp_path, "claude")
    result = asyncio.run(
        driver._run_anthropic_tools("agent-a", "claude", "model-a", "system", "task", worktree, "test-key")
    )

    assert result.success
    assert result.files_modified == ["src/generated.py"]
    assert (worktree / "src/generated.py").read_text(encoding="utf-8") == "VALUE = 2\n"
    assert clients[0].calls[0]["headers"]["x-api-key"] == "test-key"
    assert clients[0].calls[0]["payload"]["system"][0]["cache_control"] == {"type": "ephemeral"}


def test_gemini_api_tool_loop_writes_to_worktree(monkeypatch, tmp_path: Path) -> None:
    responses = [
        {"candidates": [{"content": {"role": "model", "parts": [{"functionCall": {
            "name": "write_file", "args": {"path": "src/generated.py", "content": "VALUE = 3\n"}
        }}]}}]},
        {"candidates": [{"content": {"role": "model", "parts": [{"text": "Done"}]}}]},
    ]
    clients = install_fake_client(monkeypatch, responses)
    driver, worktree = make_driver(tmp_path, "gemini")
    result = asyncio.run(
        driver._run_gemini_tools("agent-a", "gemini", "model-a", "system", "task", worktree, "test-key")
    )

    assert result.success
    assert result.files_modified == ["src/generated.py"]
    assert (worktree / "src/generated.py").read_text(encoding="utf-8") == "VALUE = 3\n"
    assert clients[0].calls[0]["headers"]["x-goog-api-key"] == "test-key"



def test_cli_prompt_is_sent_on_stdin_not_argv(tmp_path, monkeypatch):
    import asyncio as _asyncio
    import sys

    from orch.config import OrchConfig, ProviderConfig
    from orch.drivers import HybridAgentDriver

    fake = tmp_path / "claude"
    fake.write_text(
        f"#!{sys.executable}\nimport json, sys\n"
        "print(json.dumps({'result': 'argv=' + repr(sys.argv[1:]) + ' stdin=' + sys.stdin.read()}))\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    config = OrchConfig(providers={"claude": ProviderConfig(auth="cli_login", binary=str(fake))})
    driver = HybridAgentDriver(config, mcp_server=None)  # type: ignore[arg-type]
    result = _asyncio.run(driver._run_cli_headless(
        "a1", "claude", "cli_login", "m", "SECRET-PROMPT-TEXT", tmp_path, False,
    ))
    assert result.success
    argv_part, stdin_part = result.output_text.split(" stdin=", 1)
    assert "SECRET-PROMPT-TEXT" not in argv_part
    assert stdin_part == "SECRET-PROMPT-TEXT"


def test_gemini_stream_json_keeps_only_assistant_content(tmp_path):
    import asyncio as _asyncio
    import json as _json
    import sys

    from orch.config import OrchConfig, ProviderConfig
    from orch.drivers import HybridAgentDriver

    events = [
        {"type": "init", "model": "m"},
        {"type": "message", "role": "user", "content": "the prompt"},
        {"type": "message", "role": "assistant", "content": "PINE", "delta": True},
        {"type": "message", "role": "assistant", "content": "APPLE", "delta": True},
        {"type": "result", "status": "success", "stats": {"input_tokens": 3, "output_tokens": 2}},
    ]
    fake = tmp_path / "gemini"
    fake.write_text(
        f"#!{sys.executable}\nimport sys\nsys.stdin.read()\n"
        + "".join(f"print({_json.dumps(_json.dumps(e))})\n" for e in events),
        encoding="utf-8",
    )
    fake.chmod(0o755)
    config = OrchConfig(
        providers={"gemini": ProviderConfig(auth="cli_login", binary=str(fake))},
        security={"gemini_cli_sandbox": "disabled"},
    )
    result = _asyncio.run(HybridAgentDriver(config, mcp_server=None)._run_cli_headless(  # type: ignore[arg-type]
        "a1", "gemini", "cli_login", "m", "the prompt", tmp_path, False,
    ))
    assert result.output_text == "PINEAPPLE"
    assert (result.prompt_tokens, result.completion_tokens) == (3, 2)


def test_codex_json_keeps_only_agent_messages(tmp_path):
    import asyncio as _asyncio
    import json as _json
    import sys

    from orch.config import OrchConfig, ProviderConfig
    from orch.drivers import HybridAgentDriver

    events = [
        {"type": "thread.started", "thread_id": "t"},
        {"type": "item.completed", "item": {"id": "0", "type": "reasoning", "text": "thinking"}},
        {"type": "item.completed", "item": {"id": "1", "type": "agent_message", "text": "PINEAPPLE-42"}},
        {"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 4}},
    ]
    fake = tmp_path / "codex"
    fake.write_text(
        f"#!{sys.executable}\nimport sys\nsys.stdin.read()\n"
        + "".join(f"print({_json.dumps(_json.dumps(e))})\n" for e in events),
        encoding="utf-8",
    )
    fake.chmod(0o755)
    config = OrchConfig(providers={"codex": ProviderConfig(auth="cli_login", binary=str(fake))})
    result = _asyncio.run(HybridAgentDriver(config, mcp_server=None)._run_cli_headless(  # type: ignore[arg-type]
        "a1", "codex", "cli_login", "m", "p", tmp_path, False,
    ))
    assert result.output_text == "PINEAPPLE-42"
    assert (result.prompt_tokens, result.completion_tokens) == (10, 4)


def test_openrouter_honors_base_url_and_timeout(monkeypatch, tmp_path: Path) -> None:
    seen: dict[str, Any] = {}

    class Client(FakeClient):
        async def post(self, url: str, *, json: dict[str, Any], headers: dict[str, str]):
            seen["url"] = url
            return FakeResponse({"choices": [{"message": {"content": "ok"}}]})

    def factory(timeout: float):
        seen["timeout"] = timeout
        return Client(timeout, [])

    monkeypatch.setattr(drivers_module.httpx, "AsyncClient", factory)
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    (tmp_path / "wt").mkdir()
    config = OrchConfig(providers={"openrouter": ProviderConfig(
        auth="api_key", base_url="http://localhost:11434/v1/", timeout_seconds=900)})
    driver = HybridAgentDriver(config, SimpleNamespace(store=BlackboardStore(tmp_path / "s.db")))
    assert asyncio.run(driver._run_openrouter_api("a", "m", "s", "t", tmp_path / "wt")).success
    assert seen == {"url": "http://localhost:11434/v1/chat/completions", "timeout": 900}


def test_cli_failure_reports_error_not_prompt_echo(tmp_path):
    import asyncio as _asyncio
    import json as _json
    import sys

    events = [
        {"type": "init", "model": "m"},
        {"type": "message", "role": "user", "content": "SECRET PROMPT ECHO"},
        {"type": "result", "status": "error", "error": {"message": "Quota exceeded"}},
    ]
    fake = tmp_path / "gemini"
    fake.write_text(
        f"#!{sys.executable}\nimport sys\nsys.stdin.read()\n"
        + "".join(f"print({_json.dumps(_json.dumps(e))})\n" for e in events)
        + "sys.exit(1)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    config = OrchConfig(
        providers={"gemini": ProviderConfig(auth="cli_login", binary=str(fake))},
        security={"gemini_cli_sandbox": "disabled"},
    )
    result = _asyncio.run(HybridAgentDriver(config, mcp_server=None)._run_cli_headless(  # type: ignore[arg-type]
        "a1", "gemini", "cli_login", "m", "p", tmp_path, False,
    ))
    assert not result.success
    assert result.output_text == "Quota exceeded"


def test_post_with_retry_waits_out_short_rate_limits(monkeypatch) -> None:
    from orch.drivers import _post_with_retry

    sleeps: list[float] = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(drivers_module.asyncio, "sleep", fake_sleep)

    class Resp:
        def __init__(self, status, text=""):
            self.status_code, self.text, self.headers = status, text, {}

    class Client:
        def __init__(self, responses):
            self.responses = responses

        async def post(self, *_a, **_k):
            return self.responses.pop(0)

    ok = asyncio.run(_post_with_retry(Client([Resp(429, '"retryDelay": "3s"'), Resp(200)]), "u", {}, {}))
    assert ok.status_code == 200 and sleeps == [3.5]
    daily = asyncio.run(_post_with_retry(Client([Resp(429, '"retryDelay": "3600s"')]), "u", {}, {}))
    assert daily.status_code == 429 and sleeps == [3.5]


@pytest.mark.parametrize(
    ("name", "cfg", "env", "expected_url", "auth_header"),
    [
        ("groq", {"base_url": "https://api.groq.com/openai/v1", "api_key_env": "MY_GROQ"}, {"MY_GROQ": "g"},
         "https://api.groq.com/openai/v1/chat/completions", "Bearer g"),
        ("ollama", {"base_url": "http://localhost:11434/v1"}, {}, "http://localhost:11434/v1/chat/completions", None),
        ("mistral", {"base_url": "https://api.mistral.ai/v1"}, {"MISTRAL_API_KEY": "m"},
         "https://api.mistral.ai/v1/chat/completions", "Bearer m"),
    ],
)
def test_any_named_openai_compatible_provider(monkeypatch, tmp_path, name, cfg, env, expected_url, auth_header):
    seen: dict[str, Any] = {}

    class Client(FakeClient):
        async def post(self, url, *, json, headers):
            seen.update(url=url, headers=headers, payload=json)
            return FakeResponse({"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr(drivers_module.httpx, "AsyncClient", lambda timeout: Client(timeout, []))
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    (tmp_path / "wt").mkdir()
    config = OrchConfig(providers={name: ProviderConfig(auth="api_key", **cfg)})
    driver = HybridAgentDriver(config, SimpleNamespace(store=BlackboardStore(tmp_path / "s.db")))
    result = asyncio.run(driver.execute(
        agent_id="a", provider=name, model="m", system_prefix="s", dynamic_prompt="t", worktree_path=tmp_path / "wt",
    ))
    assert result.success, result.output_text
    assert seen["url"] == expected_url
    assert seen["headers"].get("Authorization") == auth_header
    assert "models" not in seen["payload"]  # OpenRouter-only extension stays off other hosts


def test_named_provider_can_speak_anthropic_protocol(monkeypatch, tmp_path):
    seen: dict[str, Any] = {}

    class Client(FakeClient):
        async def post(self, url, *, json, headers):
            seen.update(url=url, headers=headers)
            return FakeResponse({"content": [{"type": "text", "text": "ok"}], "usage": {}})

    monkeypatch.setattr(drivers_module.httpx, "AsyncClient", lambda timeout: Client(timeout, []))
    monkeypatch.setenv("GATEWAY_KEY", "k")
    (tmp_path / "wt").mkdir()
    config = OrchConfig(providers={"corp-claude": ProviderConfig(
        auth="api_key", api="anthropic", base_url="https://llm.corp.example", api_key_env="GATEWAY_KEY")})
    driver = HybridAgentDriver(config, SimpleNamespace(store=BlackboardStore(tmp_path / "s.db")))
    result = asyncio.run(driver.execute(
        agent_id="a", provider="corp-claude", model="m", system_prefix="s", dynamic_prompt="t",
        worktree_path=tmp_path / "wt",
    ))
    assert result.success
    assert seen["url"] == "https://llm.corp.example/v1/messages" and seen["headers"]["x-api-key"] == "k"


def test_missing_key_names_the_env_var(tmp_path):
    (tmp_path / "wt").mkdir()
    config = OrchConfig(providers={"together": ProviderConfig(auth="api_key", base_url="https://api.together.xyz/v1")})
    driver = HybridAgentDriver(config, SimpleNamespace(store=BlackboardStore(tmp_path / "s.db")))
    result = asyncio.run(driver.execute(
        agent_id="a", provider="together", model="m", system_prefix="s", dynamic_prompt="t",
        worktree_path=tmp_path / "wt",
    ))
    assert not result.success and "TOGETHER_API_KEY" in result.output_text
    nourl = OrchConfig(providers={"acme": ProviderConfig(auth="api_key")})
    result = asyncio.run(HybridAgentDriver(nourl, SimpleNamespace(store=BlackboardStore(tmp_path / "t.db"))).execute(
        agent_id="a", provider="acme", model="m", system_prefix="s", dynamic_prompt="t",
        worktree_path=tmp_path / "wt",
    ))
    assert not result.success and "needs base_url" in result.output_text


def test_protocol_override_never_falls_back_to_another_vendor_url():
    from orch.config import provider_endpoint

    assert provider_endpoint("claude", ProviderConfig(api="openai"))[1] == ""
    assert provider_endpoint("claude", None)[1] == "https://api.anthropic.com"
    assert provider_endpoint("openrouter", None)[1] == "https://openrouter.ai/api/v1"
    assert provider_endpoint("codex", None)[1] == "https://api.openai.com/v1"


def _text_reply(text: str) -> dict[str, Any]:
    return {"choices": [{"message": {"content": text}}], "usage": {"prompt_tokens": 5, "completion_tokens": 3}}


REPLY = """Sure.
=== EDIT calc.py ===
<<<<<<< OLD
def add(a, b):
    return a + b
=======
def add(a, b):
    return a + b


def multiply(a, b):
    return a * b
>>>>>>> NEW
=== FILE test_mul.py ===
from calc import multiply
=== END ===
=== FILE calc.py ===
overwrite attempt
=== END ===
Added multiply and a test."""


def _text_driver(tmp_path, tools: bool):
    wt = tmp_path / "wt"
    wt.mkdir()
    (wt / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    config = OrchConfig(providers={"local": ProviderConfig(
        auth="api_key", base_url="http://localhost:9/v1", tools=tools)})
    return HybridAgentDriver(config, SimpleNamespace(store=BlackboardStore(tmp_path / "s.db"))), wt


def test_text_protocol_applies_edits_for_models_without_tools(monkeypatch, tmp_path):
    clients = install_fake_client(monkeypatch, [_text_reply(REPLY)])
    driver, wt = _text_driver(tmp_path, tools=False)
    result = asyncio.run(driver.execute(
        agent_id="a", provider="local", model="m", system_prefix="s", dynamic_prompt="add multiply", worktree_path=wt,
    ))
    assert result.success
    assert "def multiply(a, b):" in (wt / "calc.py").read_text(encoding="utf-8")
    assert (wt / "test_mul.py").read_text(encoding="utf-8") == "from calc import multiply\n"
    assert result.files_modified == ["calc.py", "test_mul.py"]
    assert "calc.py: exists; use an EDIT block" in result.output_text
    sent = clients[0].calls[0]["payload"]
    assert "tools" not in sent and "def add(a, b)" in sent["messages"][1]["content"]


def test_tool_rejection_falls_back_to_text_protocol(monkeypatch, tmp_path):
    class Rejecting(FakeResponse):
        status_code = 400
        text = '{"error": "model does not support tools"}'

    replies = [Rejecting({}), FakeResponse(_text_reply(REPLY))]

    class Client(FakeClient):
        async def post(self, _url, *, json, headers):
            return replies.pop(0)

    monkeypatch.setattr(drivers_module.httpx, "AsyncClient", lambda timeout: Client(timeout, []))
    driver, wt = _text_driver(tmp_path, tools=True)
    result = asyncio.run(driver.execute(
        agent_id="a", provider="local", model="m", system_prefix="s", dynamic_prompt="add multiply", worktree_path=wt,
    ))
    assert result.success and "def multiply" in (wt / "calc.py").read_text(encoding="utf-8")


def test_file_block_never_overwrites_unreadable_existing_file(tmp_path):
    from orch.api_workspace import AgentWorkspace
    from orch.drivers import apply_text_edits

    wt = tmp_path / "wt"
    wt.mkdir()
    (wt / "big.bin").write_bytes(b"\xff\xfe" * 10)  # not UTF-8: read_file fails
    ws = AgentWorkspace(wt, "a", BlackboardStore(tmp_path / "s.db"))
    modified, errors = apply_text_edits(ws, "=== FILE big.bin ===\nx\n=== END ===")
    assert modified == [] and "exists" in errors[0]
    assert (wt / "big.bin").read_bytes() == b"\xff\xfe" * 10


def test_estimate_cost_usd_defaults_and_custom_pricing() -> None:
    from orch.drivers import estimate_cost_usd

    # 1M uncached input + 1M output on claude-sonnet = $3 + $15 = $18
    assert estimate_cost_usd("claude-sonnet-4-6", 1_000_000, 0, 1_000_000) == pytest.approx(18.0)
    # Half cached: 500k * $3 + 500k * $0.30 = $1.65
    assert estimate_cost_usd("claude-sonnet-4-6", 1_000_000, 500_000, 0) == pytest.approx(1.65)
    # Custom override takes precedence
    custom = {"my-local-model": {"input_per_1m": 1.0, "cached_per_1m": 0.1, "output_per_1m": 2.0}}
    assert estimate_cost_usd("my-local-model", 500_000, 0, 500_000, custom_pricing=custom) == pytest.approx(1.5)


def test_api_driver_respects_max_tool_steps_parallel_reads_and_plain_completion(monkeypatch, tmp_path: Path) -> None:
    wt = tmp_path / "wt"
    wt.mkdir()
    (wt / "a.py").write_text("A = 1\n", encoding="utf-8")
    (wt / "b.py").write_text("B = 2\n", encoding="utf-8")

    responses = [
        {
            "model": "gpt-5-mini",
            "choices": [{
                "message": {
                    "tool_calls": [
                        {"id": "c1", "function": {"name": "read_file", "arguments": json.dumps({"path": "a.py"})}},
                        {"id": "c2", "function": {"name": "read_file", "arguments": json.dumps({"path": "b.py"})}},
                    ]
                }
            }],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 100},
        },
        {
            "model": "gpt-5-mini",
            "choices": [{"message": {"content": "Both files read"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 500, "completion_tokens": 50},
        },
    ]
    install_fake_client(monkeypatch, responses)
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    config = OrchConfig(providers={"openai": ProviderConfig(auth="api_key", max_tool_steps=5)})
    driver = HybridAgentDriver(config, SimpleNamespace(store=BlackboardStore(tmp_path / "s.db")))
    result = asyncio.run(driver.execute("a", "openai", "gpt-5-mini", "sys", "read both", wt))
    assert result.success and result.output_text == "Both files read"
    assert result.cost_usd > 0

    # allow_tools=False omits tools completely for single-shot planning calls.
    plain_clients = install_fake_client(
        monkeypatch,
        [{"model": "gpt-5-mini", "choices": [{"message": {"content": '{"agents": ["backend"]}'}}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}],
    )
    plan_res = asyncio.run(driver.execute("planner", "openai", "gpt-5-mini", "sys", "plan", wt, allow_tools=False))
    assert plan_res.success and '"agents"' in plan_res.output_text
    assert "tools" not in plain_clients[0].calls[0]["payload"]


def test_anthropic_driver_caches_tools_and_uses_configured_max_tokens(monkeypatch, tmp_path: Path) -> None:
    responses = [
        {"content": [{"type": "text", "text": "Done"}], "stop_reason": "end_turn", "usage": {"input_tokens": 1000, "output_tokens": 200}},
    ]
    clients = install_fake_client(monkeypatch, responses)
    wt = tmp_path / "wt"
    wt.mkdir()
    config = OrchConfig(providers={"claude": ProviderConfig(auth="api_key", max_tokens=16384)})
    driver = HybridAgentDriver(config, SimpleNamespace(store=BlackboardStore(tmp_path / "s.db")))
    result = asyncio.run(driver._run_anthropic_tools("a", "claude", "claude-sonnet-4-6", "sys", "task", wt, "k"))
    assert result.success and result.cost_usd > 0
    sent = clients[0].calls[0]["payload"]
    assert sent["max_tokens"] == 16384
    assert sent["tools"][-1]["cache_control"] == {"type": "ephemeral"}


def test_cli_streaming_invokes_callback_per_line(tmp_path: Path) -> None:
    import sys

    fake = tmp_path / "stream-cli"
    fake.write_text(
        f"#!{sys.executable}\nimport sys\nsys.stdin.read()\nprint('line1', flush=True)\nprint('line2', flush=True)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    wt = tmp_path / "wt"
    wt.mkdir()
    streamed: list[str] = []
    config = OrchConfig(providers={"custom": ProviderConfig(auth="cli_login", command=[str(fake)])})
    driver = HybridAgentDriver(config, mcp_server=None)  # type: ignore[arg-type]
    result = asyncio.run(
        driver.execute("a", "custom", "m", "s", "t", wt, on_stream=lambda line: streamed.append(line.strip()))
    )
    assert result.success
    assert streamed == ["line1", "line2"]
