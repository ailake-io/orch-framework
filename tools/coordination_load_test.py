#!/usr/bin/env python3
"""Send write traffic to a coordination namespace; run against staging only."""

from __future__ import annotations

import argparse
import asyncio
import os
import re
import statistics
import time
import uuid

import httpx


async def run(url: str, token: str, namespace: str, count: int, concurrency: int) -> int:
    semaphore = asyncio.Semaphore(concurrency)
    latencies: list[float] = []
    statuses: dict[int, int] = {}
    headers = {"Authorization": f"Bearer {token}"}
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    start = time.perf_counter()

    async with httpx.AsyncClient(timeout=15, limits=limits) as client:
        async def publish(index: int) -> None:
            async with semaphore:
                request_start = time.perf_counter()
                try:
                    response = await client.post(
                        f"{url.rstrip('/')}/v1/blackboard/publish",
                        headers=headers,
                        json={
                            "namespace": namespace,
                            "agent_id": "load-test",
                            "provider": "benchmark",
                            "model": "synthetic",
                            "event_type": "coordination_load_test",
                            "payload": {"run": run_id, "index": index},
                        },
                    )
                    statuses[response.status_code] = statuses.get(response.status_code, 0) + 1
                except httpx.HTTPError:
                    statuses[0] = statuses.get(0, 0) + 1
                latencies.append(time.perf_counter() - request_start)

        run_id = uuid.uuid4().hex
        await asyncio.gather(*(publish(index) for index in range(count)))

    elapsed = time.perf_counter() - start
    ordered = sorted(latencies)
    p50 = ordered[int((len(ordered) - 1) * 0.50)]
    p95 = ordered[int((len(ordered) - 1) * 0.95)]
    print(f"Requests: {count}; concurrency: {concurrency}; elapsed: {elapsed:.2f}s; throughput: {count / elapsed:.1f} req/s")
    print(f"Latency: p50={p50 * 1000:.1f}ms; p95={p95 * 1000:.1f}ms; mean={statistics.mean(latencies) * 1000:.1f}ms")
    print("Responses: " + ", ".join(f"{status or 'network-error'}={amount}" for status, amount in sorted(statuses.items())))
    return 0 if statuses.get(200, 0) == count else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--concurrency", type=int, default=32)
    args = parser.parse_args()
    if not 1 <= args.count <= 10000 or not 1 <= args.concurrency <= 512:
        parser.error("--count must be 1–10000 and --concurrency 1–512")
    url = os.getenv("ORCH_COORDINATION_URL", "")
    token = os.getenv("ORCH_COORDINATION_TOKEN", "")
    namespace = os.getenv("ORCH_COORDINATION_NAMESPACE", "")
    if not url or len(token) < 32 or not namespace:
        parser.error("set ORCH_COORDINATION_URL, ORCH_COORDINATION_TOKEN, and ORCH_COORDINATION_NAMESPACE")
    if not re.fullmatch(r"(?:repo|workspace):[a-f0-9]{24}", namespace):
        parser.error("namespace must be repo:<24 lowercase hex> or workspace:<24 lowercase hex>")
    return asyncio.run(run(url, token, namespace, args.count, args.concurrency))


if __name__ == "__main__":
    raise SystemExit(main())
