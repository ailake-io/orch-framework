from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import yaml

from orch.config import build_default_config, detect_environment, load_config
from orch.history import HistoryReporter
from orch.router import OrchestratorEngine
from orch.storage import BlackboardStore
from orch.tui import OrchTUI


def cmd_init(repo_root: Path) -> None:
    orch_dir = repo_root / ".orch"
    orch_dir.mkdir(parents=True, exist_ok=True)

    gitignore = repo_root / ".gitignore"
    ignore_entry = ".orch/\n"
    if gitignore.exists():
        content = gitignore.read_text(encoding="utf-8")
        if ".orch/" not in content:
            gitignore.write_text(content.rstrip() + "\n" + ignore_entry, encoding="utf-8")
    else:
        gitignore.write_text(ignore_entry, encoding="utf-8")

    cfg_path = repo_root / "agents.yaml"
    if not cfg_path.exists():
        default_cfg = build_default_config()
        cfg_path.write_text(
            yaml.safe_dump(default_cfg.model_dump(exclude_none=True), sort_keys=False),
            encoding="utf-8",
        )
        print(f"Created {cfg_path}")
    else:
        print(f"Existing {cfg_path} preserved")

    env = detect_environment()
    print("\nDetected AI Providers & Auth Modes:")
    for prov, info in env.items():
        print(f"  - {prov:10s} | cli_login={info['cli_logged_in']} | api_key={info['api_key_set']}")


def cmd_history(repo_root: Path, by_model: bool, export_fmt: str | None) -> None:
    cfg = load_config(repo_root)
    store = BlackboardStore(repo_root / cfg.deployment.db_path)
    reporter = HistoryReporter(store)

    if export_fmt:
        print(reporter.export_changelog(fmt=export_fmt))
        return

    if by_model:
        summary = reporter.summarize_by_model()
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return

    for item in store.query_history(limit=50):
        print(
            f"#{item['event_id']} | {item['provider']}/{item['routed_model']} "
            f"({item['agent_id']}, {item['auth_mode']}) -> {item['summary']} "
            f"[tokens={item['prompt_tokens']}+{item['completion_tokens']}, cost=${item['cost_usd']:.4f}]"
        )


def main() -> None:
    parser = argparse.ArgumentParser(prog="orch", description="Multi-provider AI development orchestrator")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("init", help="Initialize .orch/ and auto-detect CLI logins & API keys")
    sub.add_parser("doctor", help="Check CLI logins, API keys, and environment readiness")

    run_p = sub.add_parser("run", help="Run multi-agent orchestration (TUI or --headless)")
    run_p.add_argument("prompt", nargs="?", default=None, help="Development task prompt")
    run_p.add_argument("--headless", action="store_true", help="Run without TUI (for servers/CI/cloud)")

    hist_p = sub.add_parser("history", help="Inspect per-model execution history")
    hist_p.add_argument("--by-model", action="store_true", help="Aggregate tokens, cost, and actions per model")
    hist_p.add_argument("--export", choices=["md", "json"], default=None, help="Export full audit changelog")

    args, unknown = parser.parse_known_args()
    repo_root = Path.cwd()

    if args.command == "init":
        cmd_init(repo_root)
        return

    if args.command == "doctor":
        print(json.dumps(detect_environment(), indent=2))
        return

    if args.command == "history":
        cmd_history(repo_root, by_model=args.by_model, export_fmt=args.export)
        return

    prompt = getattr(args, "prompt", None) or (" ".join(unknown) if unknown else None)
    headless = getattr(args, "headless", False)

    cfg = load_config(repo_root)
    engine = OrchestratorEngine(repo_root=repo_root, config=cfg)

    if headless:
        engine.start_services()
        try:
            if prompt:
                asyncio.run(engine.dispatch_prompt(prompt))
            print(HistoryReporter(engine.store).export_changelog(fmt="md"))
        finally:
            engine.stop_services()
    else:
        app = OrchTUI(engine=engine, initial_prompt=prompt)
        app.run()


if __name__ == "__main__":
    main()
