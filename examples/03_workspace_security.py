"""Use the jailed workspace API and inspect security helper behavior."""

from pathlib import Path
from tempfile import TemporaryDirectory

from orch.api_workspace import AgentWorkspace
from orch.security import PathJail, SecretRedactor, ShellFirewall
from orch.storage import BlackboardStore


def main() -> None:
    with TemporaryDirectory(prefix="orch-workspace-example-") as temporary:
        base = Path(temporary)
        workspace_root = base / "worktree"
        workspace_root.mkdir()
        (workspace_root / "README.md").write_text("Example workspace\n", encoding="utf-8")
        (workspace_root / ".env").write_text("DEMO=not-a-real-credential\n", encoding="utf-8")
        store = BlackboardStore(base / "state.db")
        workspace = AgentWorkspace(workspace_root, "example-agent", store)

        print("List files:", workspace.invoke("list_files", {}))
        print("Read README:", workspace.invoke("read_file", {"path": "README.md"}))
        print(
            "Write file:",
            workspace.invoke("write_file", {"path": "src/example.py", "content": "print('hello')\n"}),
        )
        print("Traversal attempt:", workspace.invoke("read_file", {"path": "../outside.txt"}))
        print("Credential path attempt:", workspace.invoke("read_file", {"path": ".env"}))

        redacted, count = SecretRedactor().redact('api_key="sample-value-that-is-not-a-real-secret"')
        print(f"Redactor: {redacted} (redactions={count})")

        jail = PathJail(workspace_root)
        print("Resolved safe path:", jail.resolve_safe("README.md"))

        firewall = ShellFirewall(["git push --force", "sudo "])
        firewall.validate("python -m pytest -q")
        try:
            firewall.validate("git push --force origin main")
        except PermissionError as exc:
            print("Blocked command:", exc)


if __name__ == "__main__":
    main()
