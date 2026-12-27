"""CI Hygiene, Zero-AGPL License Gate & Workflow Policy Tests (VisionBrain).

Verifies ``scripts/check_licenses.py`` passes on the clean repository and fails
loudly (non-zero exit with exact ``file:line`` diagnostics) on synthetic AGPL
dependencies, AGPL Python imports, external CDN links, ``AI CLEAR`` approval
language, broken operator JS syntax, or missing ``node`` under ``--require-node``.
Also validates ``.github/workflows/ci.yml`` against the org CI/CD policy.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
GATE_SCRIPT = REPO_ROOT / "scripts" / "check_licenses.py"


def _load_gate_module():
    spec = importlib.util.spec_from_file_location("check_licenses_vb", GATE_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _run_gate_cli(repo_root: Path, *extra_args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(GATE_SCRIPT), "--repo-root", str(repo_root), *extra_args],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


class TestCleanRepoAndWorkflowPolicy:
    def test_clean_visionbrain_repo_passes_gate(self):
        """WHY: The real VisionBrain repository must pass all license, zero-CDN,
        honesty, and operator HTML JS syntax checks with zero violations."""
        extra = ("--require-node",) if shutil.which("node") else ()
        res = _run_gate_cli(REPO_ROOT, *extra)
        assert res.returncode == 0, f"gate failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        assert "LICENSE/HYGIENE GATE: PASS" in res.stdout
        assert "html=1" in res.stdout
        if shutil.which("node"):
            assert "js_blocks=1" in res.stdout

    def test_ci_workflow_yaml_and_runner_policy(self):
        """WHY: VisionBrain/.github/workflows/ci.yml must parse cleanly, enforce
        fork-safe GitHub-hosted default + vars.CI_RUNNER fallback, run the
        license/CDN/JS gate with --require-node, and clean generated artifacts."""
        wf_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
        raw = wf_path.read_text(encoding="utf-8")

        import yaml

        doc = yaml.safe_load(raw)
        assert isinstance(doc, dict)
        # PyYAML parses unquoted `on:` as boolean True
        triggers = doc.get("on", doc.get(True))
        assert isinstance(triggers, dict)
        assert "push" in triggers and "pull_request" in triggers
        assert "main" in triggers["push"]["branches"]
        assert "dev" in triggers["push"]["branches"]
        assert "research/**" in triggers["push"]["branches"]

        test_job = doc["jobs"]["test"]
        runs_on = str(test_job["runs-on"])
        assert "github.event.pull_request.head.repo.fork" in runs_on
        assert "vars.CI_RUNNER" in runs_on
        assert "'ubuntu-latest'" in runs_on

        py_versions = test_job["strategy"]["matrix"]["python-version"]
        assert "3.12" in py_versions and "3.13" in py_versions

        steps = test_job["steps"]
        run_cmds = [str(s.get("run", "")) for s in steps]
        uses = [str(s.get("uses", "")) for s in steps]
        assert any(u.startswith("actions/setup-node@") for u in uses)
        assert any("scripts/check_licenses.py --require-node" in cmd for cmd in run_cmds)
        assert any("pytest tests/" in cmd for cmd in run_cmds)
        cleanup_steps = [s for s in steps if s.get("if") == "always()"]
        assert cleanup_steps, "Missing if: always() post-job workspace cleanup step"
        assert any(".pytest_cache" in str(s.get("run", "")) for s in cleanup_steps)


class TestSyntheticGateViolations:
    @pytest.mark.parametrize(
        "dep_line,expected_pkg",
        [
            ('"ultralytics>=8.3.0",', "ultralytics"),
            ('"PyMuPDF>=1.24",', "PyMuPDF"),
            ('"fitz==0.0.1",', "fitz"),
            ('"rfdetr-plus>=1.0",', "rfdetr-plus"),
        ],
    )
    def test_catches_banned_pyproject_dependency(self, tmp_path: Path, dep_line: str, expected_pkg: str):
        """WHY: Any AGPL/PML package added to pyproject.toml must fail CI immediately
        with exact file:line diagnostics."""
        (tmp_path / "pyproject.toml").write_text(
            '[project]\nname = "demo"\ndependencies = [\n    "numpy>=1.24",\n'
            f"    {dep_line}\n"
            "]\n",
            encoding="utf-8",
        )
        res = _run_gate_cli(tmp_path, "--no-check-js")
        assert res.returncode == 1
        assert "pyproject.toml:5: [AGPL_DEP]" in res.stderr
        assert expected_pkg.lower() in res.stderr.lower()

    def test_catches_banned_workflow_and_requirements_deps(self, tmp_path: Path):
        """WHY: Sneaking AGPL packages into CI workflow pip installs or requirements.txt
        must fail the gate with exact file:line diagnostics."""
        wf = tmp_path / ".github" / "workflows" / "ci.yml"
        wf.parent.mkdir(parents=True)
        wf.write_text(
            "name: test\njobs:\n  t:\n    steps:\n"
            "      # Comment mentioning ultralytics is allowed\n"
            "      - run: pip install ultralytics rfdetr-plus\n",
            encoding="utf-8",
        )
        (tmp_path / "requirements.txt").write_text(
            "# comment mentioning fitz is ignored\nnumpy>=1.24\npymupdf>=1.24\n",
            encoding="utf-8",
        )
        res = _run_gate_cli(tmp_path, "--no-check-js")
        assert res.returncode == 1
        assert ".github/workflows/ci.yml:6: [AGPL_DEP]" in res.stderr
        assert "requirements.txt:3: [AGPL_DEP]" in res.stderr
        # Comment lines must not false-positive
        assert ":5:" not in res.stderr
        assert "requirements.txt:1:" not in res.stderr

    @pytest.mark.parametrize(
        "code,expected_line",
        [
            ("import os\nimport ultralytics\n", 2),
            ("from ultralytics import YOLO\n", 1),
            ("import fitz\n", 1),
            ("from pymupdf import open as pdf_open\n", 1),
            ("import importlib\nmod = importlib.import_module('ultralytics.models')\n", 2),
            ("from importlib import import_module\nmod = import_module('ultralytics')\n", 2),
            ("m = __import__('fitz')\n", 1),
        ],
    )
    def test_catches_banned_python_imports_via_ast(self, tmp_path: Path, code: str, expected_line: int):
        """WHY: Production Python code must never import AGPL modules statically or dynamically."""
        src = tmp_path / "src" / "pkg" / "bad.py"
        src.parent.mkdir(parents=True)
        src.write_text(code, encoding="utf-8")
        res = _run_gate_cli(tmp_path, "--no-check-js")
        assert res.returncode == 1
        assert f"src/pkg/bad.py:{expected_line}: [AGPL_IMPORT]" in res.stderr

    def test_allowlist_regex_strings_do_not_false_positive(self, tmp_path: Path):
        """WHY: Explicit rejection regexes (e.g. rfdetr_compat.py _AGPL_RE) mention
        'ultralytics' as a string to reject it and must NOT trigger AGPL_IMPORT."""
        src = tmp_path / "src" / "pkg" / "guard.py"
        src.parent.mkdir(parents=True)
        src.write_text(
            'import re\n'
            '_AGPL_RE = re.compile(r"(yolo|ultralytics|pymupdf|fitz)", re.IGNORECASE)\n'
            'def reject_bad(name: str) -> None:\n'
            '    if _AGPL_RE.search(name):\n'
            '        raise ValueError("AGPL model ultralytics blocked")\n',
            encoding="utf-8",
        )
        res = _run_gate_cli(tmp_path, "--no-check-js")
        assert res.returncode == 0, res.stderr

    @pytest.mark.parametrize(
        "bad_html_line,expected_line",
        [
            ('<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>', 4),
            ('<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter">', 4),
            ('<script src="//unpkg.com/vue@3"></script>', 4),
            ('<style>@import url("https://fonts.googleapis.com/css2?family=Mono");</style>', 4),
            ('<style>.hero{background:url(https://cdn.example.com/bg.png);}</style>', 4),
            ('<script>fetch("https://cdn.example.com/data.json");</script>', 4),
        ],
    )
    def test_catches_external_cdn_links_in_operator_html(
        self, tmp_path: Path, bad_html_line: str, expected_line: int
    ):
        """WHY: Local-first operator HTML must work air-gapped with zero external CDN links."""
        html_file = tmp_path / "src" / "visionbrain" / "static" / "index.html"
        html_file.parent.mkdir(parents=True)
        html_file.write_text(
            "<!doctype html>\n<html>\n<head>\n"
            f"{bad_html_line}\n"
            "</head>\n<body></body>\n</html>\n",
            encoding="utf-8",
        )
        res = _run_gate_cli(tmp_path, "--no-check-js")
        assert res.returncode == 1
        assert f"src/visionbrain/static/index.html:{expected_line}: [EXTERNAL_CDN]" in res.stderr

    def test_allows_safe_html_namespaces_and_js_protocol_checks(self, tmp_path: Path):
        """WHY: Inline data URIs, SVG xmlns URIs, and JS URL validation regexes or
        protocol-prefix checks must NOT false-positive as external CDN links."""
        html_file = tmp_path / "src" / "visionbrain" / "static" / "index.html"
        html_file.parent.mkdir(parents=True)
        html_file.write_text(
            "<!doctype html>\n<html><head>\n"
            '<link rel="icon" href="data:image/png;base64,AA==">\n'
            "</head><body>\n"
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"></svg>\n'
            "<script>\n"
            "const ok = /^https?:\\/\\//i.test(location.href) || location.href.startsWith('https://');\n"
            "const ws = (location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host;\n"
            "</script>\n</body></html>\n",
            encoding="utf-8",
        )
        extra = ("--require-node",) if shutil.which("node") else ()
        res = _run_gate_cli(tmp_path, *extra)
        assert res.returncode == 0, res.stderr

    def test_catches_ai_clear_in_production_and_allows_scrub_guards(self, tmp_path: Path):
        """WHY: Customer-facing 'AI CLEAR' approval strings must never re-enter
        production code, while explicit scrubbing regexes and prohibition docstrings remain valid."""
        clean_guard = tmp_path / "src" / "pkg" / "honesty.py"
        clean_guard.parent.mkdir(parents=True)
        clean_guard.write_text(
            '"""Honest uncertainty helper (never "AI CLEAR")."""\n'
            "import re\n"
            '_AI_CLEAR_RE = re.compile(r"\\bai[\\s_-]+clear\\b", re.IGNORECASE)\n'
            "def _scrub_ai_clear(s: str) -> str:\n"
            '    return _AI_CLEAR_RE.sub("pending human review", s)\n',
            encoding="utf-8",
        )
        res_clean = _run_gate_cli(tmp_path, "--no-check-js")
        assert res_clean.returncode == 0, res_clean.stderr

        bad_py = tmp_path / "src" / "pkg" / "bad_copy.py"
        bad_py.write_text(
            'STATUS = "AI CLEAR"\n'
            'def fmt(ms: int) -> str:\n'
            '    return f"AI CLEAR · {ms}ms"\n'
            'compile("AI CLEAR", "<x>", "eval")\n',
            encoding="utf-8",
        )
        bad_html = tmp_path / "src" / "visionbrain" / "static" / "index.html"
        bad_html.parent.mkdir(parents=True)
        bad_html.write_text("<html><body><span>AI CLEAR</span></body></html>\n", encoding="utf-8")

        res_bad = _run_gate_cli(tmp_path, "--no-check-js")
        assert res_bad.returncode == 1
        assert "src/pkg/bad_copy.py:1: [AI_CLEAR_FORBIDDEN]" in res_bad.stderr
        assert "src/pkg/bad_copy.py:3: [AI_CLEAR_FORBIDDEN]" in res_bad.stderr
        assert "src/pkg/bad_copy.py:4: [AI_CLEAR_FORBIDDEN]" in res_bad.stderr
        assert "src/visionbrain/static/index.html:1: [AI_CLEAR_FORBIDDEN]" in res_bad.stderr

    def test_js_syntax_check_catches_broken_script_and_require_node_enforces_binary(self, tmp_path: Path):
        """WHY: Operator HTML inline JS syntax errors must fail node --check, and
        CI's --require-node flag must fail hard if node is missing from PATH."""
        html_file = tmp_path / "src" / "visionbrain" / "static" / "index.html"
        html_file.parent.mkdir(parents=True)
        html_file.write_text(
            "<!doctype html>\n<html><body>\n<script>\nfunction broken( {\n  return 1;\n}\n</script>\n</body></html>\n",
            encoding="utf-8",
        )

        if shutil.which("node"):
            res_bad_js = _run_gate_cli(tmp_path, "--require-node")
            assert res_bad_js.returncode == 1
            assert "src/visionbrain/static/index.html:3: [JS_SYNTAX]" in res_bad_js.stderr

        # Verify --require-node fails hard when node is absent from PATH
        mod = _load_gate_module()
        orig_which = mod.shutil.which
        try:
            mod.shutil.which = lambda _cmd: None
            violations, _ = mod.run_all_checks(tmp_path, check_js=True, require_node=True)
            assert any(v.rule == "JS_SYNTAX" and "node binary not found" in v.message for v in violations)
        finally:
            mod.shutil.which = orig_which
