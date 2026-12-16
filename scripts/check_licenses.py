#!/usr/bin/env python3
"""Automated Zero-AGPL License, Zero-CDN, Honesty & JS Syntax Gate.

Pure Python stdlib (no third-party dependencies) — runs identically locally
and in GitHub Actions across both VisionBrain and visionBrain-bridge.

Checks enforced (non-zero exit with exact ``file:line`` diagnostics on failure):
1. Zero AGPL dependencies in packaging & CI files (``pyproject.toml``,
   ``.github/workflows/*.yml``, ``requirements*.txt``): rejects ``ultralytics``,
   ``pymupdf``, ``fitz``, and ``rfdetr-plus``.
2. Zero AGPL imports in production Python code (``src/``, ``bridge/``,
   ``scripts/``): pure ``ast.parse()`` inspection of ``import`` / ``from ... import``
   and dynamic ``__import__`` / ``import_module`` calls so explicit allowlist or
   rejection regex strings never false-positive.
3. Zero external CDN links (``http://`` / ``https://`` / protocol-relative ``//``)
   in local-first operator HTML files (``src/visionbrain/static/*.html``,
   ``bridge/vb_bridge/dashboard/*.html``), while allowing inline data URIs,
   W3C XML namespaces, and JS URL-validation regexes / protocol checks.
4. Zero ``"AI CLEAR"`` approval language in production source files (outside
   explicit scrubbing regexes and prohibition docstrings/comments).
5. Operator HTML inline ``<script>`` syntax check via ``node --check``
   (enabled by default when ``node`` is installed; hard-fails with
   ``--require-node`` in CI if ``node`` is absent or any script fails).
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
from html.parser import HTMLParser
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Iterable, Optional

try:
    import tomllib  # Python 3.11+
except ImportError:  # pragma: no cover
    tomllib = None  # type: ignore[assignment]

BANNED_PKG_RE = re.compile(
    r"(?<![A-Za-z0-9_-])"
    r"(ultralytics(?:[-_][A-Za-z0-9_-]+)?|pymupdf(?:[-_][A-Za-z0-9_-]+)?|fitz|rfdetr[-_]plus)"
    r"(?![A-Za-z0-9_-])",
    re.IGNORECASE,
)

BANNED_IMPORT_ROOTS: frozenset[str] = frozenset(
    {
        "ultralytics",
        "pymupdf",
        "fitz",
        "rfdetr_plus",
    }
)

AI_CLEAR_RE = re.compile(r"\bai[\s_-]+clear\b", re.IGNORECASE)
PROHIBITION_RE = re.compile(
    r"\b(never|forbid\w*|prohibit\w*|ban\w*|scrub\w*|guard\w*|without|replace\w*|no\s+false|not\s+allow\w*)\b",
    re.IGNORECASE,
)
ALLOW_GUARD_MARKER = "check-licenses: allow-guard"

CSS_IMPORT_EXTERNAL_RE = re.compile(
    r"@import\s+(?:url\s*\(\s*)?['\"]?\s*(?:https?:|//)",
    re.IGNORECASE,
)
CSS_URL_EXTERNAL_RE = re.compile(
    r"url\s*\(\s*['\"]?\s*(?:https?:|//)",
    re.IGNORECASE,
)
RAW_HTTP_URL_RE = re.compile(
    r"https?://[A-Za-z0-9][A-Za-z0-9.-]*(?::\d+)?(?:/[^\s'\"<>)]*)?",
    re.IGNORECASE,
)
XMLNS_PREFIX_RE = re.compile(r"\bxmlns(?::[A-Za-z0-9_-]+)?\s*=\s*['\"]?$", re.IGNORECASE)

SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        "build",
        "dist",
        "node_modules",
        ".pytest_cache",
        ".gradle",
        ".kotlin",
        ".mypy_cache",
        ".ruff_cache",
    }
)

URL_ATTRS: frozenset[str] = frozenset({"href", "src", "action", "poster", "data"})
JS_SCRIPT_TYPES: frozenset[str] = frozenset(
    {"", "text/javascript", "application/javascript", "text/ecmascript", "application/ecmascript", "module"}
)
PROD_TEXT_EXTS: frozenset[str] = frozenset({".py", ".kt", ".java", ".xml", ".html", ".js", ".ts", ".css"})


@dataclass(frozen=True)
class Violation:
    rule: str
    path: str
    line: int
    message: str

    def format(self) -> str:
        return f"{self.path}:{self.line}: [{self.rule}] {self.message}"


def _rel(path: Path, repo_root: Path) -> str:
    try:
        return path.relative_to(repo_root).as_posix()
    except ValueError:
        return path.as_posix()


def _strip_unquoted_hash_comment(line: str) -> str:
    """Remove an unquoted ``# ...`` comment from a TOML/YAML/requirements line."""
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            continue
        if ch == "#" and not in_single and not in_double:
            return line[:idx]
    return line


def _iter_files_under(root: Path, *, exts: Optional[frozenset[str]] = None) -> Iterable[Path]:
    if not root.exists():
        return
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for name in sorted(filenames):
            p = Path(dirpath) / name
            if exts is None or p.suffix.lower() in exts:
                yield p


def _extract_toml_dep_strings(data: dict) -> list[str]:
    deps: list[str] = []

    def _add_seq(val: object) -> None:
        if isinstance(val, list):
            for item in val:
                if isinstance(item, str):
                    deps.append(item)
        elif isinstance(val, dict):
            for k, v in val.items():
                if isinstance(k, str):
                    deps.append(k)
                _add_seq(v)

    build_sys = data.get("build-system")
    if isinstance(build_sys, dict):
        _add_seq(build_sys.get("requires"))

    project = data.get("project")
    if isinstance(project, dict):
        _add_seq(project.get("dependencies"))
        opt = project.get("optional-dependencies")
        if isinstance(opt, dict):
            for group_deps in opt.values():
                _add_seq(group_deps)

    dep_groups = data.get("dependency-groups")
    if isinstance(dep_groups, dict):
        for group_deps in dep_groups.values():
            _add_seq(group_deps)

    tool = data.get("tool")
    if isinstance(tool, dict):
        poetry = tool.get("poetry")
        if isinstance(poetry, dict):
            _add_seq(poetry.get("dependencies"))
            _add_seq(poetry.get("dev-dependencies"))
            groups = poetry.get("group")
            if isinstance(groups, dict):
                for grp in groups.values():
                    if isinstance(grp, dict):
                        _add_seq(grp.get("dependencies"))

    return deps


def _find_lines_matching(lines: list[str], pattern: re.Pattern[str], *, needle: Optional[str] = None) -> list[int]:
    hits: list[int] = []
    needle_l = needle.lower() if needle else None
    for idx, raw in enumerate(lines, start=1):
        code = _strip_unquoted_hash_comment(raw)
        if not code.strip():
            continue
        if needle_l and needle_l not in code.lower():
            continue
        if pattern.search(code):
            hits.append(idx)
    return hits


def check_packaging_and_ci(repo_root: Path) -> tuple[list[Violation], int]:
    """Check pyproject.toml, .github/workflows/*.yml, and requirements*.txt for banned AGPL deps."""
    violations: list[Violation] = []
    checked_files = 0

    candidates: list[Path] = []
    req_files: list[Path] = []
    for p in _iter_files_under(repo_root):
        rel_parts = p.relative_to(repo_root).parts
        if rel_parts and rel_parts[0] in {"tests", "docs", "backups"}:
            continue
        if p.name == "pyproject.toml":
            candidates.append(p)
        elif p.name.startswith("requirements") and p.suffix.lower() == ".txt":
            req_files.append(p)

    wf_dir = repo_root / ".github" / "workflows"
    wf_files: list[Path] = []
    if wf_dir.is_dir():
        wf_files = sorted(
            p for p in wf_dir.iterdir() if p.is_file() and p.suffix.lower() in {".yml", ".yaml"}
        )

    for pyproj in candidates:
        checked_files += 1
        rel = _rel(pyproj, repo_root)
        text = pyproj.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        parsed_ok = False
        if tomllib is not None:
            try:
                data = tomllib.loads(text)
                parsed_ok = True
                reported: set[tuple[int, str]] = set()
                for dep in _extract_toml_dep_strings(data):
                    m = BANNED_PKG_RE.search(dep)
                    if not m:
                        continue
                    pkg = m.group(1)
                    hit_lines = _find_lines_matching(lines, BANNED_PKG_RE, needle=pkg) or [1]
                    for lineno in hit_lines:
                        key = (lineno, pkg.lower())
                        if key not in reported:
                            reported.add(key)
                            violations.append(
                                Violation(
                                    "AGPL_DEP",
                                    rel,
                                    lineno,
                                    f"Banned AGPL/PML dependency {pkg!r} in pyproject.toml ({dep!r})",
                                )
                            )
            except Exception:
                parsed_ok = False
        if not parsed_ok:
            for lineno in _find_lines_matching(lines, BANNED_PKG_RE):
                m = BANNED_PKG_RE.search(_strip_unquoted_hash_comment(lines[lineno - 1]))
                pkg = m.group(1) if m else "banned-package"
                violations.append(
                    Violation("AGPL_DEP", rel, lineno, f"Banned AGPL/PML dependency {pkg!r} in pyproject.toml")
                )

    for req in req_files:
        checked_files += 1
        rel = _rel(req, repo_root)
        lines = req.read_text(encoding="utf-8", errors="replace").splitlines()
        for idx, raw in enumerate(lines, start=1):
            code = _strip_unquoted_hash_comment(raw)
            if not code.strip():
                continue
            m = BANNED_PKG_RE.search(code)
            if m:
                violations.append(
                    Violation("AGPL_DEP", rel, idx, f"Banned AGPL/PML package {m.group(1)!r} in {rel}")
                )

    for wf in wf_files:
        checked_files += 1
        rel = _rel(wf, repo_root)
        lines = wf.read_text(encoding="utf-8", errors="replace").splitlines()
        for idx, raw in enumerate(lines, start=1):
            stripped = raw.lstrip()
            if stripped.startswith("#"):
                continue
            code = _strip_unquoted_hash_comment(raw)
            m = BANNED_PKG_RE.search(code)
            if m:
                violations.append(
                    Violation("AGPL_DEP", rel, idx, f"Banned AGPL/PML package {m.group(1)!r} in workflow")
                )

    return violations, checked_files


def _is_banned_module_name(module_name: str) -> Optional[str]:
    norm = module_name.strip().lower().replace("-", "_")
    if not norm:
        return None
    root = norm.split(".")[0]
    if root in BANNED_IMPORT_ROOTS:
        return root
    if "rfdetr_plus" in norm:
        return "rfdetr_plus"
    return None


def check_python_imports(repo_root: Path) -> tuple[list[Violation], int]:
    """AST-inspect all production Python files under src/, bridge/, and scripts/."""
    violations: list[Violation] = []
    checked_files = 0
    seen: set[Path] = set()

    for subdir in ("src", "bridge", "scripts"):
        base = repo_root / subdir
        if not base.is_dir():
            continue
        for py_path in _iter_files_under(base, exts=frozenset({".py"})):
            if py_path in seen:
                continue
            seen.add(py_path)
            checked_files += 1
            rel = _rel(py_path, repo_root)
            source = py_path.read_text(encoding="utf-8", errors="replace")
            try:
                tree = ast.parse(source, filename=rel)
            except SyntaxError as exc:
                violations.append(
                    Violation("PY_SYNTAX", rel, exc.lineno or 1, f"Python syntax error: {exc.msg}")
                )
                continue

            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        banned = _is_banned_module_name(alias.name)
                        if banned:
                            violations.append(
                                Violation(
                                    "AGPL_IMPORT",
                                    rel,
                                    node.lineno,
                                    f"Banned AGPL/PML import {alias.name!r}",
                                )
                            )
                elif isinstance(node, ast.ImportFrom):
                    if node.module:
                        banned = _is_banned_module_name(node.module)
                        if banned:
                            violations.append(
                                Violation(
                                    "AGPL_IMPORT",
                                    rel,
                                    node.lineno,
                                    f"Banned AGPL/PML import from {node.module!r}",
                                )
                            )
                elif isinstance(node, ast.Call):
                    func = node.func
                    is_dyn_import = (
                        (isinstance(func, ast.Name) and func.id in {"__import__", "import_module"})
                        or (isinstance(func, ast.Attribute) and func.attr == "import_module")
                    )
                    if is_dyn_import:
                        target_arg: Optional[ast.expr] = node.args[0] if node.args else None
                        if target_arg is None:
                            for kw in node.keywords:
                                if kw.arg == "name":
                                    target_arg = kw.value
                                    break
                        if isinstance(target_arg, ast.Constant) and isinstance(target_arg.value, str):
                            banned = _is_banned_module_name(target_arg.value)
                            if banned:
                                violations.append(
                                    Violation(
                                        "AGPL_IMPORT",
                                        rel,
                                        node.lineno,
                                        f"Banned AGPL/PML dynamic import {target_arg.value!r}",
                                    )
                                )

    return violations, checked_files


def _is_external_ref(value: str) -> bool:
    v = value.strip()
    low = v.lower()
    return low.startswith("http://") or low.startswith("https://") or low.startswith("//")


class _OperatorHtmlScanner(HTMLParser):
    def __init__(self, rel_path: str) -> None:
        super().__init__(convert_charrefs=False)
        self.rel_path = rel_path
        self.violations: list[Violation] = []
        self.scripts: list[tuple[int, bool, str]] = []
        self._in_script = False
        self._script_start_line = 1
        self._script_is_module = False
        self._script_chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        tag_l = tag.lower()
        lineno, _ = self.getpos()
        attr_map: dict[str, str] = {}
        for k, v in attrs:
            if k is None:
                continue
            kl = k.lower()
            val = "" if v is None else v
            attr_map[kl] = val
            if kl in URL_ATTRS and _is_external_ref(val):
                self.violations.append(
                    Violation(
                        "EXTERNAL_CDN",
                        self.rel_path,
                        lineno,
                        f"External URL in <{tag_l} {kl}=...>: {val.strip()!r}",
                    )
                )
            elif kl == "srcset":
                for part in val.split(","):
                    cand = part.strip().split()[0] if part.strip() else ""
                    if _is_external_ref(cand):
                        self.violations.append(
                            Violation(
                                "EXTERNAL_CDN",
                                self.rel_path,
                                lineno,
                                f"External URL in <{tag_l} srcset=...>: {cand!r}",
                            )
                        )
            elif kl == "style" and CSS_URL_EXTERNAL_RE.search(val):
                self.violations.append(
                    Violation(
                        "EXTERNAL_CDN",
                        self.rel_path,
                        lineno,
                        f"External CSS url() in <{tag_l} style=...>",
                    )
                )

        if tag_l == "script":
            has_src = "src" in attr_map and bool(attr_map["src"].strip())
            stype = attr_map.get("type", "").strip().lower().split(";")[0].strip()
            if not has_src and stype in JS_SCRIPT_TYPES:
                self._in_script = True
                self._script_start_line = lineno
                self._script_is_module = stype == "module"
                self._script_chunks = []

    def handle_data(self, data: str) -> None:
        if self._in_script:
            self._script_chunks.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "script" and self._in_script:
            self.scripts.append(
                (self._script_start_line, self._script_is_module, "".join(self._script_chunks))
            )
            self._in_script = False
            self._script_chunks = []


def _discover_operator_html_files(repo_root: Path) -> list[Path]:
    found: list[Path] = []
    for rel_dir in (
        Path("src/visionbrain/static"),
        Path("bridge/vb_bridge/dashboard"),
    ):
        d = repo_root / rel_dir
        if d.is_dir():
            found.extend(sorted(d.rglob("*.html")))
    return found


def check_operator_html(
    repo_root: Path,
    *,
    check_js: bool = True,
    require_node: bool = False,
) -> tuple[list[Violation], dict[str, int]]:
    """Verify zero external CDN links in operator HTML and run ``node --check`` on inline JS."""
    violations: list[Violation] = []
    html_files = _discover_operator_html_files(repo_root)
    stats = {
        "html_files": len(html_files),
        "js_blocks_checked": 0,
        "js_skipped_no_node": 0,
    }

    run_js = check_js or require_node
    node_bin = shutil.which("node") if run_js else None
    if require_node and node_bin is None:
        violations.append(
            Violation(
                "JS_SYNTAX",
                "<environment>",
                1,
                "node binary not found on PATH (--require-node specified)",
            )
        )

    for html_path in html_files:
        rel = _rel(html_path, repo_root)
        text = html_path.read_text(encoding="utf-8", errors="replace")
        scanner = _OperatorHtmlScanner(rel)
        scanner.feed(text)
        scanner.close()

        flagged_cdn_lines: set[int] = set()
        for v in scanner.violations:
            violations.append(v)
            flagged_cdn_lines.add(v.line)

        for idx, line in enumerate(text.splitlines(), start=1):
            if idx in flagged_cdn_lines:
                continue
            if CSS_IMPORT_EXTERNAL_RE.search(line):
                violations.append(
                    Violation("EXTERNAL_CDN", rel, idx, "External CSS @import link in operator HTML")
                )
                flagged_cdn_lines.add(idx)
                continue
            if CSS_URL_EXTERNAL_RE.search(line):
                violations.append(
                    Violation("EXTERNAL_CDN", rel, idx, "External CSS url() reference in operator HTML")
                )
                flagged_cdn_lines.add(idx)
                continue
            for m in RAW_HTTP_URL_RE.finditer(line):
                prefix = line[: m.start()]
                url_str = m.group(0)
                if XMLNS_PREFIX_RE.search(prefix) and url_str.lower().startswith("http://www.w3.org/"):
                    continue
                violations.append(
                    Violation("EXTERNAL_CDN", rel, idx, f"External HTTP(S) URL in operator HTML: {url_str!r}")
                )
                flagged_cdn_lines.add(idx)
                break

        if run_js and scanner.scripts:
            if node_bin is None:
                stats["js_skipped_no_node"] += len(scanner.scripts)
            else:
                for start_line, is_module, body in scanner.scripts:
                    stats["js_blocks_checked"] += 1
                    padded = ("\n" * max(0, start_line - 1)) + body
                    suffix = ".mjs" if is_module else ".js"
                    tmp_name: Optional[str] = None
                    try:
                        with tempfile.NamedTemporaryFile(
                            "w", encoding="utf-8", suffix=suffix, delete=False
                        ) as tf:
                            tf.write(padded)
                            tmp_name = tf.name
                        res = subprocess.run(
                            [node_bin, "--check", tmp_name],
                            capture_output=True,
                            text=True,
                            check=False,
                        )
                        if res.returncode != 0:
                            err = (res.stderr or res.stdout or "syntax error").strip().splitlines()
                            summary = " | ".join(err[:4])
                            violations.append(
                                Violation("JS_SYNTAX", rel, start_line, f"node --check failed: {summary}")
                            )
                    finally:
                        if tmp_name and os.path.exists(tmp_name):
                            os.unlink(tmp_name)

    return violations, stats


def _is_re_compile_call(node: ast.Call) -> bool:
    func = node.func
    return (
        isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Name)
        and func.value.id in {"re", "regex"}
        and func.attr == "compile"
    )


def _collect_python_docstring_node_ids(tree: ast.AST) -> set[int]:
    doc_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                doc_ids.add(id(node.body[0].value))
    return doc_ids


def _collect_re_compile_arg_ids(tree: ast.AST) -> set[int]:
    arg_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _is_re_compile_call(node):
            for arg in list(node.args) + [kw.value for kw in node.keywords]:
                for sub in ast.walk(arg):
                    arg_ids.add(id(sub))
    return arg_ids


def _check_ai_clear_python(path: Path, rel: str) -> list[Violation]:
    violations: list[Violation] = []
    source = path.read_text(encoding="utf-8", errors="replace")
    lines = source.splitlines()
    try:
        tree = ast.parse(source, filename=rel)
    except SyntaxError:
        return violations  # Already reported by check_python_imports

    doc_ids = _collect_python_docstring_node_ids(tree)
    re_arg_ids = _collect_re_compile_arg_ids(tree)
    joined_const_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            for val in node.values:
                if isinstance(val, ast.Constant):
                    joined_const_ids.add(id(val))

    for node in ast.walk(tree):
        if id(node) in re_arg_ids:
            continue
        if isinstance(node, ast.JoinedStr):
            literal = "".join(
                v.value for v in node.values if isinstance(v, ast.Constant) and isinstance(v.value, str)
            )
            if AI_CLEAR_RE.search(literal):
                lineno = getattr(node, "lineno", 1)
                raw_line = lines[lineno - 1] if 0 < lineno <= len(lines) else ""
                if ALLOW_GUARD_MARKER in raw_line:
                    continue
                violations.append(
                    Violation("AI_CLEAR_FORBIDDEN", rel, lineno, 'Forbidden "AI CLEAR" language in f-string')
                )
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) in joined_const_ids:
                continue
            if not AI_CLEAR_RE.search(node.value):
                continue
            lineno = getattr(node, "lineno", 1)
            raw_line = lines[lineno - 1] if 0 < lineno <= len(lines) else ""
            if ALLOW_GUARD_MARKER in raw_line:
                continue
            if id(node) in doc_ids and PROHIBITION_RE.search(node.value):
                continue
            violations.append(
                Violation("AI_CLEAR_FORBIDDEN", rel, lineno, 'Forbidden "AI CLEAR" approval language in string literal')
            )
    return violations


_REGEX_CTOR_RE = re.compile(
    r"(?:Regex|Pattern\.compile|new\s+RegExp|re\.compile)\s*\([^)\n]*\)",
    re.IGNORECASE,
)


def _check_ai_clear_text(path: Path, rel: str) -> list[Violation]:
    violations: list[Violation] = []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    for idx, raw in enumerate(lines, start=1):
        if not AI_CLEAR_RE.search(raw):
            continue
        if ALLOW_GUARD_MARKER in raw:
            continue
        stripped = raw.lstrip()
        is_comment = stripped.startswith(("//", "/*", "*", "<!--", "#"))
        if is_comment and PROHIBITION_RE.search(raw):
            continue
        without_regex_ctors = _REGEX_CTOR_RE.sub("", raw)
        if not AI_CLEAR_RE.search(without_regex_ctors):
            continue
        violations.append(
            Violation("AI_CLEAR_FORBIDDEN", rel, idx, 'Forbidden "AI CLEAR" approval language in production source')
        )
    return violations


def check_ai_clear(repo_root: Path) -> tuple[list[Violation], int]:
    """Verify customer-facing ``AI CLEAR`` approval copy never re-enters production source."""
    violations: list[Violation] = []
    checked_files = 0
    seen: set[Path] = set()

    roots: list[Path] = []
    for subdir in ("src", "bridge", "scripts"):
        p = repo_root / subdir
        if p.is_dir():
            roots.append(p)
    android_dir = repo_root / "android"
    if android_dir.is_dir():
        for mod in sorted(android_dir.iterdir()):
            if not mod.is_dir() or mod.name in SKIP_DIRS or mod.name == "uxsdk":
                continue
            main_src = mod / "src" / "main"
            if main_src.is_dir():
                roots.append(main_src)

    self_gate = (repo_root / "scripts" / "check_licenses.py").resolve()
    for root in roots:
        for path in _iter_files_under(root, exts=PROD_TEXT_EXTS):
            if path in seen or path.resolve() == self_gate:
                continue
            seen.add(path)
            checked_files += 1
            rel = _rel(path, repo_root)
            if path.suffix.lower() == ".py":
                violations.extend(_check_ai_clear_python(path, rel))
            else:
                violations.extend(_check_ai_clear_text(path, rel))

    return violations, checked_files


def run_all_checks(
    repo_root: Path,
    *,
    check_js: bool = True,
    require_node: bool = False,
) -> tuple[list[Violation], dict[str, int]]:
    repo_root = repo_root.resolve()
    v_pkg, n_pkg = check_packaging_and_ci(repo_root)
    v_imp, n_imp = check_python_imports(repo_root)
    v_html, html_stats = check_operator_html(
        repo_root, check_js=check_js, require_node=require_node
    )
    v_ai, n_ai = check_ai_clear(repo_root)

    all_violations = [*v_pkg, *v_imp, *v_html, *v_ai]
    stats = {
        "packaging_ci_files": n_pkg,
        "python_files_ast": n_imp,
        "html_files": html_stats["html_files"],
        "js_blocks_checked": html_stats["js_blocks_checked"],
        "js_skipped_no_node": html_stats["js_skipped_no_node"],
        "honesty_files": n_ai,
    }
    return all_violations, stats


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Automated Zero-AGPL license, zero-CDN, honesty & operator JS syntax gate."
    )
    p.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root to inspect (defaults to parent of scripts/).",
    )
    js_group = p.add_mutually_exclusive_group()
    js_group.add_argument(
        "--check-js",
        dest="check_js",
        action="store_true",
        default=True,
        help="Verify inline <script> blocks in operator HTML using node --check (default: on).",
    )
    js_group.add_argument(
        "--no-check-js",
        dest="check_js",
        action="store_false",
        help="Skip node --check JS verification (ignored if --require-node is set).",
    )
    p.add_argument(
        "--require-node",
        action="store_true",
        default=False,
        help="Fail hard if node is not installed on PATH (recommended in CI).",
    )
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    violations, stats = run_all_checks(
        args.repo_root,
        check_js=args.check_js,
        require_node=args.require_node,
    )
    summary = (
        f"pkg/ci={stats['packaging_ci_files']} "
        f"py_ast={stats['python_files_ast']} "
        f"html={stats['html_files']} "
        f"js_blocks={stats['js_blocks_checked']} "
        f"honesty={stats['honesty_files']}"
    )
    if stats["js_skipped_no_node"]:
        print(
            f"WARN: node not found on PATH; skipped node --check on {stats['js_skipped_no_node']} script block(s)",
            file=sys.stderr,
        )
    if violations:
        for v in violations:
            print(v.format(), file=sys.stderr)
        print(f"LICENSE/HYGIENE GATE: FAIL ({len(violations)} violation(s); {summary})", file=sys.stderr)
        return 1
    print(f"LICENSE/HYGIENE GATE: PASS ({summary})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
