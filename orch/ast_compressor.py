from __future__ import annotations

import ast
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

    def build_repo_map(self, root: Path, max_files: int = 80) -> str:
        sections: list[str] = []
        count = 0
        for path in sorted(root.rglob("*")):
            if count >= max_files:
                break
            if any(part in self.IGNORE_DIRS for part in path.parts) or not path.is_file():
                continue
            if path.suffix not in {".py", ".ts", ".tsx", ".js", ".jsx", ".go", ".rs", ".sql"}:
                continue

            try:
                content = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue

            rel = path.relative_to(root).as_posix()
            if path.suffix == ".py":
                sigs = self.extract_python_signatures(content)
            else:
                sigs = self.extract_generic_signatures(content)

            if sigs:
                sections.append(f"{rel}:\n" + "\n".join(sigs))
                count += 1

        return "\n\n".join(sections) if sections else "(empty repository map)"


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
