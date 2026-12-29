"""Model token pricing estimation and lightweight per-provider circuit breaker."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

# Conservative default USD-per-1M-tokens table used when an API does not return `usage.cost`.
# Operators can override or extend via `routing_policy.model_pricing` in agents.yaml.
_DEFAULT_MODEL_PRICING: list[tuple[str, tuple[float, float, float]]] = [
    # (substring match, (input_per_1m, cached_input_per_1m, output_per_1m))
    ("claude-opus", (15.0, 1.5, 75.0)),
    ("claude-sonnet", (3.0, 0.3, 15.0)),
    ("claude-haiku", (0.8, 0.08, 4.0)),
    ("gemini-2.5-pro", (1.25, 0.31, 10.0)),
    ("gemini-3.5-flash-lite", (0.075, 0.02, 0.30)),
    ("gemini-2.5-flash", (0.15, 0.0375, 0.60)),
    ("gemini-3.5-flash", (0.15, 0.0375, 0.60)),
    ("gpt-5-mini", (0.25, 0.025, 2.0)),
    ("gpt-5", (1.25, 0.125, 10.0)),
    ("gpt-4o-mini", (0.15, 0.075, 0.60)),
    ("gpt-4o", (2.5, 1.25, 10.0)),
    ("o3", (2.0, 0.5, 8.0)),
]


def estimate_cost_usd(
    model: str,
    prompt_tokens: int,
    cached_tokens: int,
    completion_tokens: int,
    custom_pricing: dict[str, dict[str, float]] | None = None,
    *,
    cache_creation_tokens: int = 0,
) -> float:
    """Estimate request cost in USD from token counts when the provider does not report cost."""
    if prompt_tokens <= 0 and completion_tokens <= 0 and cache_creation_tokens <= 0:
        return 0.0
    lowered = model.lower()
    rates: tuple[float, float, float] | None = None
    if custom_pricing:
        for key, entry in custom_pricing.items():
            if key.lower() == lowered or key.lower() in lowered:
                inp = float(entry.get("input_per_1m", 0.0))
                cached = float(entry.get("cached_per_1m", inp * 0.25))
                out = float(entry.get("output_per_1m", 0.0))
                rates = (inp, cached, out)
                break
    if rates is None:
        for prefix, default_rates in _DEFAULT_MODEL_PRICING:
            if prefix in lowered:
                rates = default_rates
                break
    if rates is None:
        return 0.0
    inp_rate, cached_rate, out_rate = rates
    billable_cached = max(0, min(cached_tokens, prompt_tokens))
    billable_cache_write = max(0, cache_creation_tokens)
    uncached_prompt = max(0, prompt_tokens - billable_cached)
    return (
        (uncached_prompt * inp_rate)
        + (billable_cached * cached_rate)
        + (billable_cache_write * (inp_rate * 1.25))
        + (max(0, completion_tokens) * out_rate)
    ) / 1_000_000.0


@dataclass
class _BreakerState:
    consecutive_failures: int = 0
    open_until: float = 0.0


class ProviderCircuitBreaker:
    """Lightweight per-provider circuit breaker preventing repeated waits on outages/quotas."""

    def __init__(self, *, threshold: int = 3, cooldown_seconds: float = 60.0) -> None:
        self.threshold = max(1, threshold)
        self.cooldown_seconds = max(1.0, cooldown_seconds)
        self._states: dict[str, _BreakerState] = {}
        self._lock = threading.Lock()

    def is_open(self, provider: str, *, now: float | None = None) -> tuple[bool, float]:
        current = time.monotonic() if now is None else now
        with self._lock:
            state = self._states.get(provider)
            if state is None or state.open_until <= current:
                return False, 0.0
            return True, round(state.open_until - current, 1)

    def record_success(self, provider: str) -> None:
        with self._lock:
            self._states.pop(provider, None)

    def record_failure(self, provider: str, *, now: float | None = None) -> bool:
        """Record a transient provider failure; returns True if the circuit is now open."""
        current = time.monotonic() if now is None else now
        with self._lock:
            state = self._states.setdefault(provider, _BreakerState())
            state.consecutive_failures += 1
            if state.consecutive_failures >= self.threshold:
                state.open_until = current + self.cooldown_seconds
                return True
            return False

    def reset(self, provider: str | None = None) -> None:
        with self._lock:
            if provider is None:
                self._states.clear()
            else:
                self._states.pop(provider, None)
