from __future__ import annotations

import hashlib
import os
import re
import subprocess
from pathlib import Path
from urllib.parse import urlsplit

from orch.security import sanitized_process_environment
from orch.storage import BlackboardStore


def repository_namespace(repo_root: Path) -> str:
    """Stable namespace for local clones of the same origin repository."""
    configured = os.getenv("ORCH_COORDINATION_NAMESPACE")
    identity = configured.strip() if configured and configured.strip() else ""
    if not identity:
        remote = subprocess.run(
            ["git", "remote", "get-url", "origin"],
            cwd=repo_root,
            env=sanitized_process_environment(),
            capture_output=True,
            text=True,
            check=False,
        )
        if remote.returncode == 0 and remote.stdout.strip():
            identity = _normalize_remote(remote.stdout.strip())
    if not identity:
        common_dir = subprocess.run(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=repo_root,
            env=sanitized_process_environment(),
            capture_output=True,
            text=True,
            check=False,
        )
        identity = str((repo_root / common_dir.stdout.strip()).resolve()) if common_dir.returncode == 0 else str(repo_root.resolve())
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    return f"repo:{digest[:24]}"


def coordination_store() -> BlackboardStore:
    configured = os.getenv("ORCH_COORDINATION_DB")
    if configured:
        path = Path(configured).expanduser()
    else:
        state_home = Path(os.getenv("XDG_STATE_HOME", Path.home() / ".local" / "state")).expanduser()
        path = state_home / "orch-framework" / "coordination.db"
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    return BlackboardStore(path)


def worktree_lease_key(namespace: str, agent_id: str) -> str:
    return f"{namespace}:worktree:{agent_id}"


def _normalize_remote(remote: str) -> str:
    if "://" in remote:
        parsed = urlsplit(remote)
        host = parsed.hostname or parsed.netloc.split("@")[-1]
        path = parsed.path
    else:
        ssh_match = re.match(r"(?:[^@]+@)?([^:]+):(.+)$", remote)
        if ssh_match:
            host, path = ssh_match.groups()
        else:
            return remote.rstrip("/").removesuffix(".git")
    return f"{host.lower()}/{path.strip('/').removesuffix('.git')}"
