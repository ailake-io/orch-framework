"""Demonstrate a local lease, or use the configured remote service if enabled."""

import asyncio
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from orch.coordination import LocalLeaseCoordinator, RemoteLeaseCoordinator, lease_coordinator
from orch.storage import BlackboardStore


async def show_leases(coordinator: LocalLeaseCoordinator | RemoteLeaseCoordinator, label: str) -> None:
    key = "repo:example:worktree:backend"
    acquired, message = await coordinator.acquire(key, "process-a", "example-task", ttl_seconds=120)
    blocked, blocked_message = await coordinator.acquire(key, "process-b", "example-task", ttl_seconds=120)
    renewed = await coordinator.renew(key, "process-a", ttl_seconds=120)
    print(f"Coordinator: {label}")
    print(f"First client acquired={acquired}: {message}")
    print(f"Second client acquired={blocked}: {blocked_message}")
    print(f"Lease renewed={renewed}")
    await coordinator.release(key, "process-a")
    reacquired, reacquired_message = await coordinator.acquire(
        key, "process-b", "example-task", ttl_seconds=120
    )
    print(f"Second client acquired after release={reacquired}: {reacquired_message}")
    await coordinator.release(key, "process-b")


async def main() -> None:
    if os.getenv("ORCH_COORDINATION_URL"):
        await show_leases(lease_coordinator(Path.cwd()), "configured HTTP service")
        return

    with TemporaryDirectory(prefix="orch-coordination-example-") as temporary:
        store = BlackboardStore(Path(temporary) / "leases.db")
        await show_leases(LocalLeaseCoordinator(store), "temporary local SQLite")


if __name__ == "__main__":
    asyncio.run(main())
