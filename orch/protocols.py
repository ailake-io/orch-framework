"""Public structural protocols defining the extension boundaries of orch."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class LeaseCoordinatorProtocol(Protocol):
    async def acquire(self, key: str, owner: str, intent: str, ttl_seconds: int) -> tuple[bool, str]: ...
    async def renew(self, key: str, owner: str, ttl_seconds: int) -> bool: ...
    async def release(self, key: str, owner: str) -> None: ...


@runtime_checkable
class EventStoreProtocol(Protocol):
    def publish_event(
        self,
        agent_id: str,
        provider: str,
        model: str,
        event_type: str,
        payload: dict[str, Any],
        contract_key: str | None = None,
    ) -> int: ...

    def get_delta_events(self, last_seen_id: int, exclude_agent: str | None = None) -> list[dict[str, Any]]: ...
    def acquire_lock(self, file_path: str, agent_id: str, intent: str, ttl_seconds: int = 120) -> tuple[bool, str]: ...
    def release_lock(self, file_path: str, agent_id: str) -> None: ...


@runtime_checkable
class WorkspaceToolHandler(Protocol):
    def invoke(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]: ...


@runtime_checkable
class AgentDriverProtocol(Protocol):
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
    ) -> Any: ...
