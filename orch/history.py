from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime
from typing import Any

from orch.storage import BlackboardStore


class HistoryReporter:
    """Queries and formats per-model development history and audit logs."""

    def __init__(self, store: BlackboardStore, *, namespace: str | None = None) -> None:
        self.store = store
        self.namespace = namespace

    def summarize_by_model(self) -> list[dict[str, Any]]:
        rows = self.store.query_history(limit=2000, namespace=self.namespace)
        agg: dict[tuple[str, str], dict[str, Any]] = defaultdict(
            lambda: {
                "provider": "",
                "model": "",
                "turns": 0,
                "prompt_tokens": 0,
                "cached_tokens": 0,
                "completion_tokens": 0,
                "cost_usd": 0.0,
                "actions": [],
            }
        )
        for r in rows:
            key = (r["provider"], r["routed_model"])
            entry = agg[key]
            entry["provider"] = r["provider"]
            entry["model"] = r["routed_model"]
            entry["turns"] += 1
            entry["prompt_tokens"] += r["prompt_tokens"]
            entry["cached_tokens"] += r["cached_tokens"]
            entry["completion_tokens"] += r["completion_tokens"]
            entry["cost_usd"] += r["cost_usd"]
            entry["actions"].append(f"[{r['agent_id']}] {r['summary']}")
        return list(agg.values())

    def export_changelog(self, fmt: str = "md") -> str:
        rows = list(reversed(self.store.query_history(limit=2000, namespace=self.namespace)))
        if fmt == "json":
            return json.dumps(rows, indent=2, ensure_ascii=False)

        lines = ["# AI Development Audit & Model History Changelog", ""]
        by_model = self.summarize_by_model()
        lines.append("## Summary by Provider & Model")
        lines.append("| Provider | Model | Turns | Prompt Tokens | Cached Tokens | Completion Tokens | Cost (USD) |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
        for m in by_model:
            lines.append(
                f"| {m['provider']} | `{m['model']}` | {m['turns']} | {m['prompt_tokens']} | "
                f"{m['cached_tokens']} | {m['completion_tokens']} | ${m['cost_usd']:.4f} |"
            )

        lines.extend(["", "## Chronological Execution Log", ""])
        for r in rows:
            ts = datetime.fromtimestamp(r["ts"]).strftime("%Y-%m-%d %H:%M:%S")
            lines.append(
                f"- **{ts}** | `{r['provider']}/{r['routed_model']}` (`{r['agent_id']}`, auth: `{r['auth_mode']}`) "
                f"— {r['summary']} _(diff: {r['diff_stat'] or 'n/a'})_"
            )
        return "\n".join(lines)
