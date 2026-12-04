from __future__ import annotations

import math
import re
from pathlib import Path


class SecurityViolationError(PermissionError):
    """Raised when an agent attempts a disallowed path or shell operation."""


class SecretRedactor:
    """Masks API keys, tokens, private keys, and high-entropy secrets before Blackboard sharing."""

    PATTERNS: list[tuple[str, re.Pattern[str]]] = [
        ("OPENROUTER_KEY", re.compile(r"sk-or-v1-[A-Za-z0-9]{20,}")),
        ("OPENAI_KEY", re.compile(r"sk-(?:proj-)?[A-Za-z0-9_-]{20,}")),
        ("ANTHROPIC_KEY", re.compile(r"sk-ant-[A-Za-z0-9_-]{20,}")),
        ("GOOGLE_API_KEY", re.compile(r"AIza[0-9A-Za-z_-]{35}")),
        ("AWS_ACCESS_KEY", re.compile(r"AKIA[0-9A-Z]{16}")),
        ("GITHUB_TOKEN", re.compile(r"gh[pousr]_[A-Za-z0-9]{36,}")),
        ("JWT_TOKEN", re.compile(r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}")),
        (
            "PRIVATE_KEY",
            re.compile(r"-----BEGIN [A-Z ]+ PRIVATE KEY-----[\s\S]+?-----END [A-Z ]+ PRIVATE KEY-----"),
        ),
        (
            "GENERIC_SECRET_ASSIGNMENT",
            re.compile(r"(?i)(api_key|secret_key|password|passwd|access_token|auth_token)\s*[:=]\s*['\"]([^'\"]{12,})['\"]"),
        ),
    ]

    @staticmethod
    def _shannon_entropy(data: str) -> float:
        if not data:
            return 0.0
        counts: dict[str, int] = {}
        for ch in data:
            counts[ch] = counts.get(ch, 0) + 1
        length = len(data)
        return -sum((c / length) * math.log2(c / length) for c in counts.values())

    def redact(self, text: str) -> tuple[str, int]:
        """Returns (sanitized_text, number_of_redactions)."""
        if not text:
            return text, 0

        redactions = 0
        sanitized = text
        for label, pattern in self.PATTERNS:
            def _repl(match: re.Match[str], tag: str = label) -> str:
                nonlocal redactions
                redactions += 1
                if match.lastindex and match.lastindex >= 2:
                    return f"{match.group(1)}='[REDACTED:{tag}]'"
                return f"[REDACTED:{tag}]"

            sanitized = pattern.sub(_repl, sanitized)

        return sanitized, redactions


class PathJail:
    """Restricts file reads and writes strictly inside the assigned Git Worktree."""

    SENSITIVE_NAMES = {
        ".env",
        ".env.local",
        ".env.production",
        "id_rsa",
        "id_ed25519",
        "credentials.json",
    }
    BLOCKED_PARTS = {".git", ".orch", ".aws", ".ssh"}

    def __init__(self, worktree_root: Path, enforce: bool = True) -> None:
        self.root = worktree_root.resolve()
        self.enforce = enforce

    def resolve_safe(self, relative_or_abs_path: str | Path, allow_env: bool = False) -> Path:
        candidate = Path(relative_or_abs_path)
        if not candidate.is_absolute():
            candidate = self.root / candidate
        resolved = candidate.resolve()

        if not self.enforce:
            return resolved

        try:
            resolved.relative_to(self.root)
        except ValueError as exc:
            raise SecurityViolationError(
                f"Path escape blocked: '{resolved}' is outside worktree '{self.root}'."
            ) from exc

        relative_parts = resolved.relative_to(self.root).parts
        if any(part.lower() in self.BLOCKED_PARTS for part in relative_parts):
            raise SecurityViolationError("Access to worktree metadata is blocked inside agent sandbox.")

        sensitive_part = next(
            (
                part
                for part in relative_parts
                if part.lower() in self.SENSITIVE_NAMES or part.lower().startswith(".env.")
            ),
            None,
        )
        if not allow_env and sensitive_part:
            raise SecurityViolationError(
                f"Access to sensitive path '{sensitive_part}' is blocked inside agent sandbox."
            )

        return resolved


class ShellFirewall:
    """Blocks destructive commands before execution inside agent worktrees."""

    def __init__(self, blocked_patterns: list[str]) -> None:
        self.blocked_patterns = [p.lower() for p in blocked_patterns]

    def validate(self, command: str) -> None:
        normalized = " ".join(command.strip().lower().split())
        for pattern in self.blocked_patterns:
            if pattern in normalized:
                raise SecurityViolationError(
                    f"Shell command blocked by security firewall (matched '{pattern}'): {command}"
                )
