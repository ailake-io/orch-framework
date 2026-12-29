from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path


def _suggest_merge_checks(repo_root: Path) -> list[list[str]]:
    checks: list[list[str]] = []
    if (repo_root / "pyproject.toml").exists():
        if (repo_root / "tests").is_dir() or any(repo_root.glob("test_*.py")):
            checks.append(["python", "-m", "pytest", "-q"])
        else:
            python_roots = [
                path.name
                for path in repo_root.iterdir()
                if path.is_dir()
                and path.name not in {".git", ".orch", ".venv", "venv", "node_modules", "dist", "build"}
                and any(path.rglob("*.py"))
            ]
            source_paths = python_roots or ["."]
            checks.append(["python", "-m", "compileall", "-q", *source_paths])

    package_json = repo_root / "package.json"
    if package_json.exists():
        try:
            package = json.loads(package_json.read_text(encoding="utf-8"))
            if (package.get("scripts") or {}).get("test"):
                runner = "pnpm" if (repo_root / "pnpm-lock.yaml").exists() else "yarn" if (repo_root / "yarn.lock").exists() else "npm"
                checks.append([runner, "test"])
        except (OSError, json.JSONDecodeError):
            pass
    if (repo_root / "go.mod").exists():
        checks.append(["go", "test", "./..."])
    if (repo_root / "Cargo.toml").exists():
        checks.append(["cargo", "test"])
    return checks


def cmd_init(repo_root: Path) -> None:
    import yaml

    from orch.config import build_default_config, detect_environment, trust_config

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
        default_cfg.merge_gate.commands = _suggest_merge_checks(repo_root)
        cfg_path.write_text(
            yaml.safe_dump(default_cfg.model_dump(exclude_none=True), sort_keys=False),
            encoding="utf-8",
        )
        trust_config(cfg_path)
        print(f"Created {cfg_path} (trusted for this user; re-run 'orch trust' after editing merge_gate/security)")
        if not default_cfg.merge_gate.commands:
            print("No project test command detected; configure merge_gate.commands before merging agent work.")
    else:
        print(f"Existing {cfg_path} preserved")

    env = detect_environment()
    print("\nDetected AI Providers & Auth Modes:")
    for prov, info in env.items():
        print(f"  - {prov:10s} | cli_login={info['cli_logged_in']} | api_key={info['api_key_set']}")


def cmd_trust(repo_root: Path) -> None:
    import yaml

    from orch.config import sensitive_config_keys, trust_config

    cfg_path = repo_root / "agents.yaml"
    if not cfg_path.is_file():
        raise SystemExit(f"No {cfg_path} to trust")
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    sensitive = sensitive_config_keys(raw) if isinstance(raw, dict) else []
    print(f"Trusting {cfg_path}. Settings that can run commands on this machine:")
    for key in sensitive or ["(none)"]:
        print(f"  - {key}")
    if isinstance(raw, dict) and raw.get("merge_gate"):
        print(yaml.safe_dump({"merge_gate": raw["merge_gate"]}, sort_keys=False).rstrip())
    trust_config(cfg_path)
    print("Recorded. Any later change to agents.yaml requires running 'orch trust' again.")


def cmd_history(
    repo_root: Path,
    by_model: bool,
    export_fmt: str | None,
    *,
    agent_id: str | None = None,
    provider: str | None = None,
    model: str | None = None,
    session_id: str | None = None,
    status: str | None = None,
    file_path: str | None = None,
    limit: int | None = None,
) -> None:
    from orch.config import load_config
    from orch.coordination import repository_namespace
    from orch.history import HistoryReporter
    from orch.storage import PostgresBlackboardStore, create_store

    cfg = load_config(repo_root)
    store = create_store(
        repo_root,
        db_path=cfg.deployment.db_path,
        deployment_mode=cfg.deployment.mode,
        database_url_env=cfg.deployment.database_url_env,
    )
    namespace = repository_namespace(repo_root) if isinstance(store, PostgresBlackboardStore) else None
    reporter = HistoryReporter(store, namespace=namespace)
    filters = {
        "agent_id": agent_id,
        "provider": provider,
        "model": model,
        "session_id": session_id,
        "status": status,
        "file_path": file_path,
    }
    try:
        if export_fmt:
            print(reporter.export_changelog(fmt=export_fmt, limit=limit or 2000, **filters))
            return

        if by_model:
            summary = reporter.summarize_by_model(limit=limit or 2000, **filters)
            print(json.dumps(summary, indent=2, ensure_ascii=False))
            return

        for item in store.query_history(limit=limit or 50, namespace=namespace, **filters):
            parent = f", parent=#{item['parent_event_id']}" if item.get("parent_event_id") is not None else ""
            print(
                f"#{item['event_id']} | {item['provider']}/{item['routed_model']} "
                f"({item['agent_id']}, {item['auth_mode']}{parent}) -> {item['summary']} "
                f"[tokens={item['prompt_tokens']}+{item['completion_tokens']}, cost=${item['cost_usd']:.4f}]"
            )
    finally:
        store.close()


def cmd_clean(repo_root: Path, apply: bool) -> None:
    from orch.config import load_config
    from orch.coordination import RemoteLeaseCoordinator, lease_coordinator, repository_namespace
    from orch.worktree_manager import WorktreeManager

    cfg = load_config(repo_root)
    coordinator = lease_coordinator(repo_root)
    namespace = repository_namespace(repo_root)
    manager = WorktreeManager(
        repo_root,
        pool_size=cfg.deployment.worktree_pool_size,
        merge_gate=cfg.merge_gate,
        require_merge_gate=cfg.security.require_merge_gate,
        blocked_commands=cfg.security.blocked_commands,
        shared_cache_paths=cfg.deployment.shared_cache_paths,
    )
    try:
        results = asyncio.run(
            manager.cleanup_worktrees(apply=apply, lock_namespace=namespace, coordinator=coordinator)
        )
    finally:
        if isinstance(coordinator, RemoteLeaseCoordinator):
            coordinator.close()
    for result in results:
        print(result)


def main() -> None:
    from orch import __version__

    parser = argparse.ArgumentParser(prog="orch", description="Multi-provider AI development orchestrator")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("init", help="Initialize .orch/ and auto-detect CLI logins & API keys")
    sub.add_parser("trust", help="Approve this repository's agents.yaml (merge-gate commands, binaries, security)")
    sub.add_parser("doctor", help="Check CLI logins, API keys, and environment readiness")

    clean_p = sub.add_parser("clean", help="Inspect stale managed worktrees; use --apply to remove safe candidates")
    clean_p.add_argument("--apply", action="store_true", help="Remove only clean, merged, unlocked worktrees and branches")

    prewarm_p = sub.add_parser("prewarm", help="Pre-create clean agent worktrees and link configured shared caches")
    prewarm_p.add_argument("--roles", default=None, help="Optional comma-separated agent ids to prewarm")

    coordination_p = sub.add_parser("coordination", help="Run the shared worktree lease service")
    coordination_sub = coordination_p.add_subparsers(dest="coordination_command", required=True)
    serve_p = coordination_sub.add_parser("serve", help="Serve cross-machine leases over HTTP behind a trusted HTTPS proxy")
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=8766)
    serve_p.add_argument("--certfile")
    serve_p.add_argument("--keyfile")
    serve_p.add_argument("--ca-file", default=None, help="CA certificate bundle to require client certs (mTLS)")
    serve_p.add_argument(
        "--trusted-proxy", action="store_true",
        help="Allow HTTP on a private interface when a trusted reverse proxy provides HTTPS",
    )

    daemon_p = sub.add_parser("daemon", help="Manage the attachable multi-session orch daemon (Unix socket)")
    daemon_sub = daemon_p.add_subparsers(dest="daemon_command", required=True)
    d_start = daemon_sub.add_parser("start", help="Run the multi-session daemon in the foreground")
    d_start.add_argument("--socket", default=None, help="Unix socket path")
    d_status = daemon_sub.add_parser("status", help="List active daemon sessions")
    d_status.add_argument("--socket", default=None, help="Unix socket path")
    d_create = daemon_sub.add_parser("create", help="Create a session for a Git repository")
    d_create.add_argument("--repo", default=None, help="Repository path (defaults to cwd)")
    d_create.add_argument("--socket", default=None, help="Unix socket path")
    d_dispatch = daemon_sub.add_parser("dispatch", help="Dispatch a task asynchronously to an existing session")
    d_dispatch.add_argument("--session", required=True, help="Target session id")
    d_dispatch.add_argument("--prompt", required=True, help="Development task prompt")
    d_dispatch.add_argument("--roles", default=None, help="Optional comma-separated agent ids")
    d_dispatch.add_argument("--parallel", action="store_true", help="Run independent agents concurrently in a DAG")
    d_dispatch.add_argument("--socket", default=None, help="Unix socket path")
    d_close = daemon_sub.add_parser("close", help="Close and clean up a daemon session")
    d_close.add_argument("--session", required=True, help="Target session id")
    d_close.add_argument("--socket", default=None, help="Unix socket path")

    mcp_p = sub.add_parser("mcp", help="Run the MCP Blackboard bridge")
    mcp_sub = mcp_p.add_subparsers(dest="mcp_command", required=True)
    mcp_stdio = mcp_sub.add_parser("stdio", help="Serve JSON-RPC 2.0 MCP tools over stdio for one agent")
    mcp_stdio.add_argument("--agent", required=True, help="Agent id bound to this stdio MCP session")
    mcp_stdio.add_argument("--repo", default=None, help="Repository root path (defaults to cwd)")

    run_p = sub.add_parser("run", help="Run a development task (TUI or one-shot --headless)")
    run_p.add_argument("prompt", nargs="?", default=None, help="Development task prompt")
    run_p.add_argument("--headless", action="store_true", help="Run one task without the TUI")
    run_p.add_argument(
        "--roles", default=None,
        help="Comma-separated agent ids to run (e.g. backend,qa); skips automatic agent triage",
    )
    run_p.add_argument(
        "--parallel", action="store_true",
        help="Run independent agents concurrently in a DAG instead of strictly sequentially",
    )
    run_p.add_argument(
        "--merge", action="store_true",
        help="With --headless: if every agent passes, merge the final branch (it holds all agents' work)",
    )

    web_p = sub.add_parser("web", help="Start the local/authenticated Web UI & REST API control plane")
    web_p.add_argument("--host", default="127.0.0.1", help="Bind address (default 127.0.0.1)")
    web_p.add_argument("--port", type=int, default=8768, help="Port (use 0 for a free port)")
    web_p.add_argument("--token", default=None, help="Bearer token (required >=32 chars for non-loopback)")
    web_p.add_argument("--certfile", default=None, help="TLS certificate path for HTTPS")
    web_p.add_argument("--keyfile", default=None, help="TLS private key path for HTTPS")
    web_p.add_argument("--ca-file", default=None, help="CA certificate bundle to require client certs (mTLS)")
    web_p.add_argument("--trusted-proxy", action="store_true", help="Allow HTTP behind a trusted HTTPS reverse proxy")
    web_p.add_argument("--no-browser", action="store_true", help="Print URL without opening a browser")

    workspace_p = sub.add_parser("workspace", help="Coordinate a dependency graph across Git repositories")
    workspace_sub = workspace_p.add_subparsers(dest="workspace_command", required=True)
    workspace_run = workspace_sub.add_parser("run", help="Run workspace tasks from a YAML manifest")
    workspace_run.add_argument("--manifest", default="orch-workspace.yaml", help="Workspace manifest path")
    run_identity = workspace_run.add_mutually_exclusive_group()
    run_identity.add_argument("--run-id", metavar="RUN_ID", help="Use a chosen 12-character id so other workers can join this run")
    run_identity.add_argument("--resume", metavar="RUN_ID", help="Join or resume a shared workspace run")
    workspace_run.add_argument("--worker-slots", type=int, default=1, help="Maximum tasks this worker claims at once (distributed mode)")
    workspace_plan = workspace_sub.add_parser("plan", help="Generate a reviewable task DAG with the configured triage model")
    workspace_plan.add_argument("--manifest", default="orch-workspace.yaml", help="Workspace manifest path with repository paths")
    workspace_plan.add_argument("--goal", required=True, help="Goal to decompose across repositories")
    workspace_plan.add_argument("--repository", help="Repository whose triage_router plans the DAG")
    workspace_plan.add_argument("--output", help="Output plan path; defaults to orch-workspace.generated.yaml")
    workspace_status = workspace_sub.add_parser("status", help="Show results and branches for a workspace run")
    workspace_status.add_argument("--manifest", default="orch-workspace.yaml", help="Workspace manifest path")
    workspace_status.add_argument("--run-id", required=True, help="12-character workspace run id")
    workspace_merge = workspace_sub.add_parser("merge", help="Merge selected run branches after re-running each Merge Gate")
    workspace_merge.add_argument("--manifest", default="orch-workspace.yaml", help="Workspace manifest path")
    workspace_merge.add_argument("--run-id", required=True, help="12-character workspace run id")
    workspace_merge.add_argument("tasks", nargs="+", help="Task ids to merge in dependency order")
    workspace_ui = workspace_sub.add_parser("ui", help="Review task status and branch diffs in the workspace TUI")
    workspace_ui.add_argument("--manifest", default="orch-workspace.yaml", help="Workspace manifest path")
    workspace_ui.add_argument("--run-id", required=True, help="12-character workspace run id")
    workspace_web = workspace_sub.add_parser("web", help="Open a read-only local web dashboard for a workspace run")
    workspace_web.add_argument("--manifest", default="orch-workspace.yaml", help="Workspace manifest path")
    workspace_web.add_argument("--run-id", required=True, help="12-character workspace run id")
    workspace_web.add_argument("--host", default="127.0.0.1", choices=["127.0.0.1", "localhost", "::1"])
    workspace_web.add_argument("--port", type=int, default=8767, help="Local dashboard port (use 0 to choose a free port)")
    workspace_web.add_argument("--no-browser", action="store_true", help="Print the URL without opening a browser")
    workspace_recover = workspace_sub.add_parser("recover", help="Reconcile merges interrupted by a process exit")
    workspace_recover.add_argument("--manifest", default="orch-workspace.yaml", help="Workspace manifest path")
    workspace_recover.add_argument("--run-id", required=True, help="12-character workspace run id")
    workspace_recover.add_argument("--rollback", action="store_true", help="Roll back a verified local merge commit when HEAD is still exactly that commit")

    hist_p = sub.add_parser("history", help="Inspect per-model execution history")
    hist_p.add_argument("--by-model", action="store_true", help="Aggregate tokens, cost, and actions per model")
    hist_p.add_argument("--export", choices=["md", "json"], default=None, help="Export full audit changelog")
    hist_p.add_argument("--agent", default=None, help="Filter history by agent id")
    hist_p.add_argument("--provider", default=None, help="Filter history by provider name")
    hist_p.add_argument("--model", default=None, help="Filter history by requested or routed model name")
    hist_p.add_argument("--session", default=None, help="Filter history by session id")
    hist_p.add_argument("--status", default=None, help="Filter history by status (e.g. completed, failed)")
    hist_p.add_argument("--file", dest="file_path", default=None, help="Filter history by touched file path or substring")
    hist_p.add_argument("--limit", type=int, default=None, help="Maximum number of history records to include")

    args, unknown = parser.parse_known_args()
    repo_root = Path.cwd()

    if args.command == "init":
        cmd_init(repo_root)
        return

    if args.command == "trust":
        cmd_trust(repo_root)
        return

    if args.command == "doctor":
        from orch.config import detect_environment, load_config
        from orch.storage import is_production_mode, resolve_postgres_url

        report = detect_environment()
        try:
            cfg = load_config(repo_root)
        except Exception as exc:  # untrusted or invalid config: still report the environment
            report["config_error"] = {"detail": str(exc)}
        else:
            from orch.config import provider_endpoint

            for name, prov in cfg.providers.items():
                api, base_url, key_envs = provider_endpoint(name, prov)
                entry = report.setdefault(name, {})
                entry.update({
                    "auth": prov.auth, "api": api, "base_url": base_url, "api_key_env": key_envs[0],
                    "api_key_set": any(os.getenv(v) for v in key_envs), "models": prov.models,
                })
            import importlib.util

            pg_url_set = False
            try:
                pg_url_set = bool(resolve_postgres_url(cfg.deployment.database_url_env))
            except ValueError:
                pg_url_set = False
            from orch.ast_compressor import RepoMapExtractor
            from orch.telemetry import TelemetryTracer

            report["storage"] = {
                "deployment_mode": cfg.deployment.mode,
                "production_enforced": is_production_mode(cfg.deployment.mode),
                "backend": "postgresql" if pg_url_set else "sqlite",
                "database_url_env": cfg.deployment.database_url_env,
                "postgres_driver_installed": importlib.util.find_spec("psycopg") is not None,
                "tree_sitter_installed": RepoMapExtractor.tree_sitter_available(),
                "otel_installed": TelemetryTracer.otel_available(),
            }
        print(json.dumps(report, indent=2))
        return

    if args.command == "clean":
        cmd_clean(repo_root, apply=args.apply)
        return

    if args.command == "prewarm":
        from orch.config import load_config
        from orch.router import OrchestratorEngine

        cfg = load_config(repo_root)
        engine = OrchestratorEngine(repo_root=repo_root, config=cfg)
        try:
            agent_ids = (
                [r.strip() for r in args.roles.split(",") if r.strip()]
                if args.roles
                else list(engine.agents.keys())
            )
            results = asyncio.run(
                engine.wt_manager.prewarm_pool(
                    agent_ids,
                    mcp_url=engine.mcp.url,
                    mcp_transport=cfg.deployment.mcp_transport,
                )
            )
            print(json.dumps(results, indent=2, ensure_ascii=False))
        finally:
            engine.stop_services()
        return

    if args.command == "coordination" and args.coordination_command == "serve":
        from orch.coordination import serve_coordination

        serve_coordination(
            host=args.host, port=args.port, certfile=args.certfile, keyfile=args.keyfile,
            ca_file=args.ca_file, trusted_proxy=args.trusted_proxy,
        )
        return

    if args.command == "daemon":
        from orch.daemon import daemon_request, run_daemon_foreground

        sock_path = Path(args.socket).expanduser() if args.socket else None
        try:
            if args.daemon_command == "start":
                run_daemon_foreground(socket_path=sock_path)
            elif args.daemon_command == "status":
                print(json.dumps(daemon_request("list_sessions", socket_path=sock_path), indent=2, ensure_ascii=False))
            elif args.daemon_command == "create":
                target_repo = str((Path(args.repo).expanduser() if args.repo else repo_root).resolve())
                print(json.dumps(daemon_request("create_session", {"repo_root": target_repo}, socket_path=sock_path), indent=2, ensure_ascii=False))
            elif args.daemon_command == "dispatch":
                roles = [r.strip() for r in args.roles.split(",") if r.strip()] if args.roles else None
                res = daemon_request(
                    "dispatch_task",
                    {"session_id": args.session, "prompt": args.prompt, "roles": roles, "parallel": args.parallel},
                    socket_path=sock_path,
                )
                print(json.dumps(res, indent=2, ensure_ascii=False))
            elif args.daemon_command == "close":
                print(json.dumps(daemon_request("close_session", {"session_id": args.session}, socket_path=sock_path), indent=2, ensure_ascii=False))
        except (OSError, ValueError, RuntimeError) as exc:
            parser.error(str(exc))
        return

    if args.command == "mcp" and args.mcp_command == "stdio":
        from orch.config import load_config
        from orch.coordination import CoordinatedBlackboard, RemoteLeaseCoordinator, lease_coordinator, repository_namespace
        from orch.mcp_server import SharedMCPServer
        from orch.storage import create_store

        target_root = Path(args.repo).expanduser().resolve() if args.repo else repo_root.resolve()
        cfg = load_config(target_root)
        store = create_store(
            target_root,
            db_path=cfg.deployment.db_path,
            deployment_mode=cfg.deployment.mode,
            database_url_env=cfg.deployment.database_url_env,
        )
        coordinator = lease_coordinator(target_root)
        blackboard = CoordinatedBlackboard(store, coordinator, repository_namespace(target_root))
        server = SharedMCPServer(store=blackboard, repo_root=target_root, transport="stdio")
        try:
            server.serve_stdio(args.agent)
        except ValueError as exc:
            parser.error(str(exc))
        finally:
            if isinstance(coordinator, RemoteLeaseCoordinator):
                coordinator.close()
            store.close()
        return

    if args.command == "history":
        if args.limit is not None and args.limit < 1:
            parser.error("--limit must be a positive integer")
        cmd_history(
            repo_root,
            by_model=args.by_model,
            export_fmt=args.export,
            agent_id=args.agent,
            provider=args.provider,
            model=args.model,
            session_id=args.session,
            status=args.status,
            file_path=args.file_path,
            limit=args.limit,
        )
        return

    if args.command == "web":
        from orch.web_api import serve_web_control_plane

        try:
            serve_web_control_plane(
                repo_root,
                host=args.host,
                port=args.port,
                token=args.token,
                certfile=args.certfile,
                keyfile=args.keyfile,
                ca_file=args.ca_file,
                trusted_proxy=args.trusted_proxy,
                open_browser=not args.no_browser,
            )
        except (OSError, ValueError, RuntimeError) as exc:
            parser.error(str(exc))
        return

    if args.command == "workspace":
        from orch.workspace import (
            WorkspaceRunner,
            generate_workspace_plan,
            load_run_state,
            merge_workspace_tasks,
            recover_workspace_merge,
            render_workspace_status,
        )

        manifest_path = Path(args.manifest).expanduser()
        try:
            if args.workspace_command == "run":
                state = asyncio.run(
                    WorkspaceRunner(
                        manifest_path,
                        run_id=args.run_id or args.resume,
                        resume=bool(args.resume),
                        worker_slots=args.worker_slots,
                    ).run()
                )
                print(render_workspace_status(state))
                print(f"Run details: {manifest_path.resolve().parent / '.orch' / 'workspace-runs' / state['run_id'] / 'run.json'}")
                if state["status"] == "completed_with_failures":
                    raise SystemExit(1)
            elif args.workspace_command == "plan":
                output_path, info = asyncio.run(
                    generate_workspace_plan(
                        manifest_path,
                        args.goal,
                        planner_repository=args.repository,
                        output_path=Path(args.output).expanduser() if args.output else None,
                    )
                )
                print(
                    f"Plan written to {output_path} using {info['provider']}/{info['model']} "
                    f"({info['task_count']} tasks, ${info['cost_usd']:.4f}). Review it before running."
                )
            elif args.workspace_command == "status":
                _, _, state = load_run_state(manifest_path, args.run_id)
                print(render_workspace_status(state))
            elif args.workspace_command == "merge":
                for message in merge_workspace_tasks(manifest_path, args.run_id, args.tasks):
                    print(message)
                _, _, state = load_run_state(manifest_path, args.run_id)
                print(render_workspace_status(state))
                if any(item["status"] == "merge_failed" for item in state["tasks"].values()):
                    raise SystemExit(1)
            elif args.workspace_command == "ui":
                try:
                    from orch.workspace_tui import WorkspaceTUI
                except ImportError as exc:
                    raise ValueError("workspace UI requires the optional dependency: python -m pip install 'orch-ai[tui]'") from exc
                WorkspaceTUI(manifest_path, args.run_id).run()
            elif args.workspace_command == "web":
                from orch.workspace_web import serve_workspace_dashboard

                serve_workspace_dashboard(
                    manifest_path,
                    args.run_id,
                    host=args.host,
                    port=args.port,
                    open_browser=not args.no_browser,
                )
            elif args.workspace_command == "recover":
                for message in recover_workspace_merge(manifest_path, args.run_id, rollback=args.rollback):
                    print(message)
        except (OSError, ValueError, RuntimeError) as exc:
            parser.error(str(exc))
        return

    prompt = getattr(args, "prompt", None) or (" ".join(unknown) if unknown else None)
    headless = getattr(args, "headless", False)

    if headless and not prompt:
        parser.error("run --headless requires a task prompt")

    from orch.config import load_config
    from orch.history import HistoryReporter
    from orch.router import OrchestratorEngine

    cfg = load_config(repo_root)

    if headless:
        engine = OrchestratorEngine(repo_root=repo_root, config=cfg)
        engine.start_services()
        exit_code = 0
        try:
            roles = [r.strip() for r in args.roles.split(",") if r.strip()] if args.roles else None
            parallel = bool(getattr(args, "parallel", False)) or cfg.routing_policy.parallel
            failures = asyncio.run(engine.dispatch_prompt(prompt, roles=roles, parallel=parallel))
            if failures:
                exit_code = 1
                print("Task failed for one or more agents:")
                for failure in failures:
                    print(f"  - {failure}")
            elif args.merge and engine.final_branch:
                final_agent = next(
                    (aid for aid, node in engine.agents.items() if node.branch == engine.final_branch),
                    None,
                )
                if final_agent is not None:
                    merged, message = asyncio.run(engine.merge_agent_branch(final_agent))
                else:
                    merged, message = asyncio.run(engine.wt_manager.merge_branch(engine.final_branch))
                print(message)
                if not merged:
                    exit_code = 1
            print(HistoryReporter(engine.store).export_changelog(fmt="md"))
        finally:
            engine.stop_services()
        if exit_code:
            raise SystemExit(exit_code)
    else:
        try:
            from orch.tui import OrchTUI
        except ImportError as exc:
            parser.error(f"TUI dependency missing; install with 'pip install orch-ai[tui]': {exc}")
        engine = OrchestratorEngine(repo_root=repo_root, config=cfg)
        initial_parallel = bool(getattr(args, "parallel", False)) or cfg.routing_policy.parallel
        app = OrchTUI(engine=engine, initial_prompt=prompt, initial_parallel=initial_parallel)
        app.run()


if __name__ == "__main__":
    main()
