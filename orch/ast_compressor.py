from __future__ import annotations

import ast
import fnmatch
import importlib
import os
import re
from pathlib import Path
from typing import Any


_TREE_SITTER_LANGUAGES: dict[str, str] = {
    ".ts": "typescript",
    ".tsx": "tsx",
    ".js": "javascript",
    ".jsx": "javascript",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".kt": "kotlin",
    ".cs": "c_sharp",
    ".rb": "ruby",
    ".php": "php",
}

_TS_CONTAINER_TYPES = frozenset({
    "class_declaration",
    "class_definition",
    "interface_declaration",
    "enum_declaration",
    "struct_item",
    "trait_item",
    "impl_item",
    "module",
    "class",
    "namespace_declaration",
})

_TS_DECLARATION_TYPES = frozenset({
    "function_declaration",
    "function_item",
    "function_definition",
    "method_declaration",
    "method_definition",
    "method_signature",
    "public_field_definition",
    "abstract_method_signature",
    "type_alias_declaration",
    "type_declaration",
    "const_item",
    "static_item",
    "constructor_declaration",
    "method",
    "singleton_method",
})

_TS_WRAPPER_TYPES = frozenset({
    "export_statement",
    "decorated_definition",
    "ambient_declaration",
})

_TS_BODY_TYPES = frozenset({
    "statement_block",
    "block",
    "class_body",
    "interface_body",
    "object_type",
    "enum_body",
    "declaration_list",
    "field_declaration_list",
    "body_statement",
    "compound_statement",
})


class RepoMapExtractor:
    """Builds compact structural signatures (~80% fewer tokens than raw files)."""

    IGNORE_DIRS = {
        ".git",
        ".orch",
        ".worktrees",
        "node_modules",
        ".venv",
        "venv",
        "__pycache__",
        "dist",
        "build",
        "target",
        ".next",
        ".nuxt",
        "coverage",
        "htmlcov",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
    }
    MAX_FILE_BYTES = 256_000
    SOURCE_SUFFIXES = {
        ".py",
        ".ts",
        ".tsx",
        ".js",
        ".jsx",
        ".go",
        ".rs",
        ".sql",
        ".java",
        ".kt",
        ".cs",
        ".rb",
        ".php",
        ".proto",
    }
    MAX_SCANNED_FILES = 3000

    def __init__(self, parser_factory: Any | None = None) -> None:
        # Per-file signature cache keyed by (resolved_path, mtime_ns, size): always fresh, avoids re-parsing.
        self._sig_cache: dict[tuple[str, int, int], list[str]] = {}
        self._parser_factory = parser_factory
        self._parsers: dict[str, Any] = {}

    @staticmethod
    def tree_sitter_available() -> bool:
        try:
            importlib.import_module("tree_sitter_language_pack")
            return True
        except ImportError:
            return False

    def _get_tree_sitter_parser(self, language: str) -> Any | None:
        if language in self._parsers:
            return self._parsers[language]
        parser = None
        if self._parser_factory is not None:
            try:
                parser = self._parser_factory(language)
            except Exception:
                parser = None
        else:
            try:
                pack = importlib.import_module("tree_sitter_language_pack")
                get_parser = getattr(pack, "get_parser", None)
                if callable(get_parser):
                    parser = get_parser(language)
            except Exception:
                parser = None
        self._parsers[language] = parser
        return parser

    @staticmethod
    def _node_header(source_bytes: bytes, node: Any) -> str:
        """Extract a clean one-line declaration header before any body block."""
        start = getattr(node, "start_byte", 0)
        end = getattr(node, "end_byte", start)
        for child in getattr(node, "children", ()):
            if getattr(child, "type", "") in _TS_BODY_TYPES:
                end = min(end, getattr(child, "start_byte", end))
                break
        snippet = source_bytes[start:end].decode("utf-8", errors="ignore").strip()
        if "{" in snippet:
            snippet = snippet.split("{", 1)[0].strip()
        header = re.sub(r"\s+", " ", snippet).rstrip(";")
        return header[:180]

    def extract_tree_sitter_signatures(self, source: str, suffix: str) -> list[str]:
        """Extract structural signatures with tree-sitter when available; empty list triggers regex fallback."""
        language = _TREE_SITTER_LANGUAGES.get(suffix.lower())
        if not language:
            return []
        parser = self._get_tree_sitter_parser(language)
        if parser is None:
            return []
        source_bytes = source.encode("utf-8", errors="ignore")
        try:
            tree = parser.parse(source_bytes)
        except Exception:
            return []
        root = getattr(tree, "root_node", None)
        if root is None:
            return []

        lines: list[str] = []

        def visit(node: Any, indent: str, depth: int) -> None:
            if len(lines) >= 50 or depth > 3:
                return
            for child in getattr(node, "children", ()):
                if len(lines) >= 50:
                    return
                ctype = getattr(child, "type", "")
                if ctype in _TS_WRAPPER_TYPES:
                    visit(child, indent, depth)
                    continue
                if ctype in _TS_CONTAINER_TYPES:
                    header = self._node_header(source_bytes, child)
                    if header:
                        lines.append(f"{indent}{header}:")
                    for sub in getattr(child, "children", ()):
                        if getattr(sub, "type", "") in _TS_BODY_TYPES:
                            visit(sub, indent + "  ", depth + 1)
                    continue
                if ctype in _TS_DECLARATION_TYPES:
                    header = self._node_header(source_bytes, child)
                    if header:
                        lines.append(f"{indent}{header}")
                    continue
                if ctype in {"lexical_declaration", "variable_declaration"}:
                    text = self._node_header(source_bytes, child)
                    if "=>" in text or "function" in text:
                        lines.append(f"{indent}{text}")

        visit(root, "  ", 0)
        return lines

    @staticmethod
    def _format_py_args(args: ast.arguments) -> str:
        parts: list[str] = []
        for arg in args.posonlyargs:
            parts.append(f"{arg.arg}: {ast.unparse(arg.annotation)}" if arg.annotation else arg.arg)
        if args.posonlyargs:
            parts.append("/")
        for arg in args.args:
            parts.append(f"{arg.arg}: {ast.unparse(arg.annotation)}" if arg.annotation else arg.arg)
        if args.vararg:
            var = f"*{args.vararg.arg}"
            if args.vararg.annotation:
                var += f": {ast.unparse(args.vararg.annotation)}"
            parts.append(var)
        elif args.kwonlyargs:
            parts.append("*")
        for arg in args.kwonlyargs:
            parts.append(f"{arg.arg}: {ast.unparse(arg.annotation)}" if arg.annotation else arg.arg)
        if args.kwarg:
            kw = f"**{args.kwarg.arg}"
            if args.kwarg.annotation:
                kw += f": {ast.unparse(args.kwarg.annotation)}"
            parts.append(kw)
        return ", ".join(parts)

    @staticmethod
    def _format_decorators(decorators: list[ast.expr], indent: str) -> list[str]:
        rendered: list[str] = []
        for dec in decorators[:3]:
            text = ast.unparse(dec)
            if len(text) <= 80:
                rendered.append(f"{indent}@{text}")
        return rendered

    def extract_python_signatures(self, source: str) -> list[str]:
        lines: list[str] = []
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return lines

        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                lines.extend(self._format_decorators(node.decorator_list, "  "))
                prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
                arg_str = self._format_py_args(node.args)
                ret = f" -> {ast.unparse(node.returns)}" if node.returns else ""
                lines.append(f"  {prefix} {node.name}({arg_str}){ret}")
            elif isinstance(node, ast.ClassDef):
                lines.extend(self._format_decorators(node.decorator_list, "  "))
                bases = [ast.unparse(b) for b in node.bases]
                base_str = f"({', '.join(bases)})" if bases else ""
                lines.append(f"  class {node.name}{base_str}:")
                field_count = 0
                for item in node.body:
                    if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name) and field_count < 12:
                        lines.append(f"    {item.target.id}: {ast.unparse(item.annotation)}")
                        field_count += 1
                    elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        lines.extend(self._format_decorators(item.decorator_list, "    "))
                        prefix = "async def" if isinstance(item, ast.AsyncFunctionDef) else "def"
                        arg_str = self._format_py_args(item.args)
                        ret = f" -> {ast.unparse(item.returns)}" if item.returns else ""
                        lines.append(f"    {prefix} {item.name}({arg_str}){ret}")
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id.isupper():
                lines.append(f"  {node.target.id}: {ast.unparse(node.annotation)}")
        return lines

    def extract_generic_signatures(self, source: str) -> list[str]:
        sig_re = re.compile(
            r"^\s*(?:(?:export|public|private|protected|internal|pub(?:\([^)]*\))?)\s+)*"
            r"(?:(?:static|abstract|final|async|unsafe)\s+)*"
            r"(?:function|class|interface|type|record|enum|trait|impl|struct|fn|func|def|message|service|"
            r"const\s+\w+\s*=\s*(?:async\s*)?\()[^{;]+",
            re.MULTILINE,
        )
        return [f"  {m.group(0).strip()}" for m in sig_re.finditer(source)][:40]

    @staticmethod
    def _load_gitignore_patterns(root: Path) -> list[str]:
        gitignore = root / ".gitignore"
        if not gitignore.is_file():
            return []
        patterns: list[str] = []
        try:
            for raw in gitignore.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or line.startswith("!"):
                    continue
                patterns.append(line.rstrip("/"))
        except OSError:
            return []
        return patterns

    @staticmethod
    def _is_gitignored(rel_posix: str, name: str, patterns: list[str]) -> bool:
        for pat in patterns:
            if "/" in pat:
                if fnmatch.fnmatch(rel_posix, pat.lstrip("/")) or rel_posix.startswith(pat.lstrip("/") + "/"):
                    return True
            elif fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(rel_posix, pat):
                return True
        return False

    def _signatures_for_file(self, path: Path, mtime_ns: int, size: int) -> list[str]:
        key = (str(path), mtime_ns, size)
        cached = self._sig_cache.get(key)
        if cached is not None:
            return cached
        content = path.read_text(encoding="utf-8", errors="ignore")
        if path.suffix == ".py":
            sigs = self.extract_python_signatures(content)
        else:
            sigs = self.extract_tree_sitter_signatures(content, path.suffix) or self.extract_generic_signatures(content)
        if len(self._sig_cache) > 10_000:
            self._sig_cache.clear()
        self._sig_cache[key] = sigs
        return sigs

    def build_repo_map(
        self,
        root: Path,
        max_files: int = 80,
        query: str = "",
        max_chars: int = 24_000,
        scope_paths: list[str] | None = None,
    ) -> str:
        """Signature map of the repo, prioritizing monorepo `scope_paths` and `query` relevance."""
        from orch.security import PathJail, SecretRedactor, SecurityViolationError

        root = root.resolve()
        jail = PathJail(root)
        gitignore_patterns = self._load_gitignore_patterns(root)
        normalized_scopes = [s.strip().strip("/") for s in (scope_paths or []) if s.strip().strip("/") not in {"", "."}]
        candidates: list[tuple[str, str]] = []
        scanned = 0
        # os.walk with in-place pruning never descends into node_modules/.venv/gitignored dirs.
        for parent, dirs, files in os.walk(root):
            parent_path = Path(parent)
            kept_dirs: list[str] = []
            for d in sorted(dirs):
                if d in self.IGNORE_DIRS or d.startswith(".") or d.endswith(".egg-info"):
                    continue
                rel_dir = (parent_path / d).relative_to(root).as_posix()
                if gitignore_patterns and self._is_gitignored(rel_dir, d, gitignore_patterns):
                    continue
                kept_dirs.append(d)
            dirs[:] = kept_dirs
            for name in sorted(files):
                path = parent_path / name
                if path.suffix not in self.SOURCE_SUFFIXES or path.is_symlink():
                    continue
                rel_posix = path.relative_to(root).as_posix()
                if gitignore_patterns and self._is_gitignored(rel_posix, name, gitignore_patterns):
                    continue
                scanned += 1
                try:
                    jail.resolve_safe(path)  # skips secrets/credential files and blocked dirs
                    st = path.stat()
                    if st.st_size > self.MAX_FILE_BYTES:
                        continue
                    sigs = self._signatures_for_file(path, st.st_mtime_ns, st.st_size)
                except (OSError, SecurityViolationError):
                    continue
                if sigs:
                    candidates.append((rel_posix, "\n".join(sigs)))
                if scanned >= self.MAX_SCANNED_FILES:
                    break
            if scanned >= self.MAX_SCANNED_FILES:
                break

        words = {w for w in re.findall(r"[a-z0-9_]{3,}", query.lower())}

        def score(item: tuple[str, str]) -> int:
            rel = item[0]
            in_scope = 100 if normalized_scopes and any(
                rel == scope or rel.startswith(scope + "/") for scope in normalized_scopes
            ) else 0
            if not words:
                return in_scope
            haystack = f"{rel} {item[1]}".lower()
            return in_scope + sum(1 for w in words if w in haystack)

        if words or normalized_scopes:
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
