from __future__ import annotations

import ast
import os
import re
from pathlib import Path


class RepoMapExtractor:
    """Builds compact structural signatures (~80% fewer tokens than raw files)."""

    IGNORE_DIRS = {".git", ".orch", ".worktrees", "node_modules", ".venv", "__pycache__", "dist", "build"}

    def extract_python_signatures(self, source: str) -> list[str]:
        lines: list[str] = []
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return lines

        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
                args = [a.arg for a in node.args.args]
                ret = f" -> {ast.unparse(node.returns)}" if node.returns else ""
                lines.append(f"  {prefix} {node.name}({', '.join(args)}){ret}")
            elif isinstance(node, ast.ClassDef):
                bases = [ast.unparse(b) for b in node.bases]
                base_str = f"({', '.join(bases)})" if bases else ""
                lines.append(f"  class {node.name}{base_str}:")
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        prefix = "async def" if isinstance(item, ast.AsyncFunctionDef) else "def"
                        args = [a.arg for a in item.args.args]
                        ret = f" -> {ast.unparse(item.returns)}" if item.returns else ""
                        lines.append(f"    {prefix} {item.name}({', '.join(args)}){ret}")
        return lines

    def extract_generic_signatures(self, source: str) -> list[str]:
        sig_re = re.compile(
            r"^\s*(?:export\s+)?(?:async\s+)?(?:function|class|interface|type|const\s+\w+\s*=\s*\(|def|func|struct)\s+[^{;]+",
            re.MULTILINE,
        )
        return [f"  {m.group(0).strip()}" for m in sig_re.finditer(source)][:40]

    MAX_FILE_BYTES = 256_000
    SOURCE_SUFFIXES = {".py", ".ts", ".tsx", ".js", ".jsx", ".go", ".rs", ".sql"}

    MAX_SCANNED_FILES = 3000

    def build_repo_map(self, root: Path, max_files: int = 80, query: str = "", max_chars: int = 24_000) -> str:
        """Signature map of the repo, most relevant files to `query` first, capped by size."""
        from orch.security import PathJail, SecretRedactor, SecurityViolationError

        jail = PathJail(root)
        candidates: list[tuple[str, str]] = []
        scanned = 0
        # os.walk with in-place pruning never descends into node_modules/.venv/etc.
        for parent, dirs, files in os.walk(root):
            dirs[:] = sorted(d for d in dirs if d not in self.IGNORE_DIRS and not d.startswith("."))
            for name in sorted(files):
                path = Path(parent) / name
                if path.suffix not in self.SOURCE_SUFFIXES or path.is_symlink():
                    continue
                scanned += 1
                try:
                    jail.resolve_safe(path)  # skips secrets.py-like credential files and blocked dirs
                    if path.stat().st_size > self.MAX_FILE_BYTES:
                        continue
                    content = path.read_text(encoding="utf-8", errors="ignore")
                except (OSError, SecurityViolationError):
                    continue
                sigs = (
                    self.extract_python_signatures(content)
                    if path.suffix == ".py"
                    else self.extract_generic_signatures(content)
                )
                if sigs:
                    candidates.append((path.relative_to(root).as_posix(), "\n".join(sigs)))
                if scanned >= self.MAX_SCANNED_FILES:
                    break
            if scanned >= self.MAX_SCANNED_FILES:
                break

        # ponytail: keyword overlap ranking; swap for embeddings if large repos still miss files.
        words = {w for w in re.findall(r"[a-z0-9_]{3,}", query.lower())}
        def score(item: tuple[str, str]) -> int:
            haystack = f"{item[0]} {item[1]}".lower()
            return sum(1 for w in words if w in haystack)
        if words:
            candidates.sort(key=score, reverse=True)  # stable: ties keep path order
        sections: list[str] = []
        used = 0
        for rel, sigs in candidates[:max_files]:
            section = f"{rel}:\n{sigs}"
            if used + len(section) > max_chars and sections:
                break
            sections.append(section)
            used += len(section) + 2

        repo_map = "\n\n".join(sections) if sections else "(empty repository map)"
        # Signatures can embed default values (e.g. api_key="..."); never ship those to providers.
        return SecretRedactor().redact(repo_map)[0]


def truncate_terminal_output(stdout: str, stderr: str, exit_code: int, max_lines: int = 25) -> str:
    """Preserves exit codes and failure tracebacks while discarding noisy passing output."""
    if exit_code == 0:
        lines = [ln for ln in stdout.strip().splitlines() if ln.strip()]
        tail = "\n".join(lines[-5:]) if lines else "OK"
        return f"[exit_code=0] Passed.\n{tail}"

    combined = (stderr + "\n" + stdout).strip().splitlines()
    if len(combined) <= max_lines:
        body = "\n".join(combined)
    else:
        head = "\n".join(combined[:8])
        tail = "\n".join(combined[-(max_lines - 8):])
        body = f"{head}\n... [truncated {len(combined) - max_lines} lines] ...\n{tail}"
    return f"[exit_code={exit_code}] FAILED:\n{body}"
