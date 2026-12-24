from __future__ import annotations

import math
import os
import re
from pathlib import Path


class SecurityViolationError(PermissionError):
    """Raised when an agent attempts a disallowed path or shell operation."""


def sanitized_process_environment(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Return a small, non-secret environment for tools and project commands."""
    allowed = {
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "LANG",
        "LC_ALL",
        "TERM",
        "TMPDIR",
        "TMP",
        "TEMP",
        "XDG_CONFIG_HOME",
        "XDG_CACHE_HOME",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "SYSTEMROOT",
        "WINDIR",
        "PATHEXT",
    }
    env = {key: value for key, value in os.environ.items() if key in allowed}
    env.update(extra or {})
    return env


class SecretRedactor:
    """Masks API keys, tokens, private keys, and high-entropy secrets before Blackboard sharing."""

    REDACTED_MARKER = "[REDACTED:"
    MIN_HIGH_ENTROPY_BITS = 3.0

    PATTERNS: list[tuple[str, re.Pattern[str]]] = [
        (
            "PRIVATE_KEY",
            re.compile(r"-----BEGIN [A-Z ]+ PRIVATE KEY-----[\s\S]+?-----END [A-Z ]+ PRIVATE KEY-----"),
        ),
        (
            "URI_CREDENTIAL",
            re.compile(
                r"(?i)((?:postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|rediss?|amqp)://[^:/@\s\"']+:)"
                r"([^@\s\"']{4,})(@)"
            ),
        ),
        (
            "GENERIC_SECRET_ASSIGNMENT",
            re.compile(
                r"(?i)([\"']?(?:api_key|secret_key|password|passwd|access_token|auth_token|client_secret)[\"']?\s*[:=]\s*)([\"'])([^\"']{12,})\2"
            ),
        ),
        ("OPENROUTER_KEY", re.compile(r"sk-or-v1-[A-Za-z0-9]{20,}")),
        ("ANTHROPIC_KEY", re.compile(r"sk-ant-[A-Za-z0-9_-]{20,}")),
        ("STRIPE_KEY", re.compile(r"(?:sk|rk)_(?:live|test)_[0-9A-Za-z]{20,}")),
        ("OPENAI_KEY", re.compile(r"sk-(?:proj-)?[A-Za-z0-9_-]{20,}")),
        ("GOOGLE_API_KEY", re.compile(r"AIza[0-9A-Za-z_-]{35}")),
        ("AWS_ACCESS_KEY", re.compile(r"AKIA[0-9A-Z]{16}")),
        ("GITHUB_TOKEN", re.compile(r"gh[pousr]_[A-Za-z0-9]{36,}")),
        ("SLACK_TOKEN", re.compile(r"xox[baprs]-[0-9A-Za-z-]{10,}")),
        ("JWT_TOKEN", re.compile(r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}")),
        (
            "BEARER_TOKEN",
            re.compile(r"(?i)(Bearer\s+)([A-Za-z0-9._~+/=-]{20,})"),
        ),
        (
            "GENERIC_SECRET_UNQUOTED",
            re.compile(
                r"(?im)^([ \t]*(?:export[ \t]+)?[A-Za-z0-9_]*(?:api_key|secret_key|password|passwd|access_token|auth_token|client_secret|aws_secret_access_key)[ \t]*[:=][ \t]*)([^\s\"'#]{16,})"
            ),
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
                if self.REDACTED_MARKER in match.group(0):
                    return match.group(0)
                if tag == "URI_CREDENTIAL":
                    redactions += 1
                    return f"{match.group(1)}[REDACTED:{tag}]{match.group(3)}"
                if tag == "BEARER_TOKEN":
                    redactions += 1
                    return f"{match.group(1)}[REDACTED:{tag}]"
                if tag == "GENERIC_SECRET_ASSIGNMENT":
                    redactions += 1
                    return f"{match.group(1)}{match.group(2)}[REDACTED:{tag}]{match.group(2)}"
                if tag == "GENERIC_SECRET_UNQUOTED":
                    candidate = match.group(2)
                    if self._shannon_entropy(candidate) < self.MIN_HIGH_ENTROPY_BITS:
                        return match.group(0)
                    redactions += 1
                    return f"{match.group(1)}[REDACTED:{tag}]"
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
        ".npmrc",
        ".pypirc",
        ".netrc",
        ".dockercfg",
        ".dockerconfigjson",
        ".mcp.json",
        ".orch_agent_meta.json",
        "id_rsa",
        "id_ed25519",
        "id_ecdsa",
        "id_dsa",
        "credentials.json",
        "credentials.yaml",
        "credentials.yml",
        "secrets.json",
        "secrets.yaml",
        "secrets.yml",
        "service-account.json",
    }
    SENSITIVE_EXTENSIONS = {".pem", ".key", ".p12", ".pfx", ".jks", ".keystore"}
    SENSITIVE_RELATIVE_PATHS = {
        (".gemini", "settings.json"),
        (".codex", "config.toml"),
    }
    WRITE_PROTECTED_NAMES = {
        "agents.yaml",
        "orch-workspace.yaml",
        ".gitmodules",
    }
    BLOCKED_PARTS = {".git", ".orch", ".aws", ".azure", ".ssh", ".gnupg", ".kube"}

    def __init__(
        self,
        worktree_root: Path,
        enforce: bool = True,
        allowed_write_prefixes: list[str] | None = None,
    ) -> None:
        self.root = worktree_root.resolve()
        self.enforce = enforce
        normalized: list[str] = []
        for raw in allowed_write_prefixes or []:
            cleaned = raw.strip().strip("/")
            if not cleaned or cleaned == ".":
                continue
            parts = Path(cleaned).parts
            if any(part in {"", ".", ".."} for part in parts):
                raise SecurityViolationError(f"Invalid write scope prefix: {raw!r}")
            normalized.append("/".join(parts))
        self.allowed_write_prefixes = normalized

    def resolve_safe(
        self,
        relative_or_abs_path: str | Path,
        allow_env: bool = False,
        *,
        for_write: bool = False,
    ) -> Path:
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
        lower_parts = tuple(part.lower() for part in relative_parts)
        if any(part in self.BLOCKED_PARTS for part in lower_parts):
            raise SecurityViolationError("Access to worktree metadata is blocked inside agent sandbox.")

        if lower_parts in self.SENSITIVE_RELATIVE_PATHS:
            raise SecurityViolationError(
                f"Access to sensitive path '{'/'.join(relative_parts)}' is blocked inside agent sandbox."
            )

        sensitive_part = next(
            (
                part
                for part in relative_parts
                if part.lower() in self.SENSITIVE_NAMES
                or part.lower().startswith(".env.")
                or part.lower().startswith("id_")
                or Path(part).suffix.lower() in self.SENSITIVE_EXTENSIONS
                or ("credential" in part.lower() and Path(part).suffix.lower() in {".json", ".yml", ".yaml", ".toml"})
                or ("secret" in part.lower() and Path(part).suffix.lower() in {".json", ".yml", ".yaml", ".toml"})
            ),
            None,
        )
        if not allow_env and sensitive_part:
            raise SecurityViolationError(
                f"Access to sensitive path '{sensitive_part}' is blocked inside agent sandbox."
            )

        if for_write:
            if (len(lower_parts) >= 2 and lower_parts[0] == ".github" and lower_parts[1] == "workflows") or (
                lower_parts and lower_parts[-1] in self.WRITE_PROTECTED_NAMES
            ):
                raise SecurityViolationError(
                    f"Writing to protected control file '{'/'.join(relative_parts)}' is blocked inside agent sandbox."
                )
            if self.allowed_write_prefixes:
                rel_posix = "/".join(relative_parts)
                if not any(
                    rel_posix == prefix or rel_posix.startswith(prefix + "/")
                    for prefix in self.allowed_write_prefixes
                ):
                    raise SecurityViolationError(
                        f"Write outside allowed monorepo scope ({', '.join(self.allowed_write_prefixes)}): '{rel_posix}'."
                    )

        return resolved


class ShellFirewall:
    """Rejects configured deny-list patterns in Merge Gate command arguments."""

    def __init__(self, blocked_patterns: list[str]) -> None:
        self.blocked_patterns = [p.lower() for p in blocked_patterns]

    def validate(self, command: str) -> None:
        normalized = " ".join(command.strip().lower().split())
        for pattern in self.blocked_patterns:
            if pattern in normalized:
                raise SecurityViolationError(
                    f"Shell command blocked by security firewall (matched '{pattern}'): {command}"
                )
