"""Run the worktree, commit, Merge Gate, merge, and cleanup flow in a temp Git repo."""

import asyncio
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from orch.config import MergeGateConfig
from orch.worktree_manager import WorktreeManager


def git(root: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True)


async def run_example(root: Path) -> None:
    manager = WorktreeManager(
        root,
        pool_size=1,
        merge_gate=MergeGateConfig(commands=[["python", "-m", "py_compile", "app.py"]]),
    )
    slot = await manager.provision_slot(
        agent_id="example-agent",
        provider="demo",
        requested_model="example-model",
        routed_model="example-model",
        task_id="example-task",
        mcp_url="http://127.0.0.1:8765/mcp",
    )

    (slot.path / "app.py").write_text("def greet(name):\n    return f'Hello, {name}'\n", encoding="utf-8")
    stat = await manager.commit_agent_changes(
        slot,
        message="Add example greeting function",
        provider="demo",
        requested_model="example-model",
        routed_model="example-model",
        task_id="example-task",
    )
    print("Agent commit:", stat)
    print("Branch diff:\n", await manager.get_branch_diff(slot.branch))

    passed, gate_output = await manager.run_quality_checks(slot.branch)
    print(f"Merge Gate passed={passed}:\n{gate_output}")
    if not passed:
        raise RuntimeError("The example branch did not pass its Merge Gate")

    merged, merge_output = await manager.merge_branch(slot.branch)
    print(f"Merge completed={merged}: {merge_output}")
    if not merged:
        raise RuntimeError("The example branch could not be merged")

    print("Cleanup:", await manager.cleanup_worktrees(apply=True))


def main() -> None:
    with TemporaryDirectory(prefix="orch-worktree-example-") as temporary:
        root = Path(temporary)
        subprocess.run(["git", "init", "-b", "main"], cwd=root, check=True, capture_output=True, text=True)
        git(root, "config", "user.name", "orch-example")
        git(root, "config", "user.email", "orch-example@localhost")
        (root / ".gitignore").write_text(".orch/\n__pycache__/\n", encoding="utf-8")
        (root / "app.py").write_text("# Example project\n", encoding="utf-8")
        git(root, "add", ".gitignore", "app.py")
        git(root, "commit", "-m", "Create example base commit")
        asyncio.run(run_example(root))


if __name__ == "__main__":
    main()
