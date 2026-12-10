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
