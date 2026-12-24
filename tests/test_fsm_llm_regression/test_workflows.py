"""The CI, release and pin-refresh workflows: the rules `actionlint` and `zizmor` do not check.

Those two run in the CI lint job. Here: which jobs may write and that they run no project code,
the action pins, the test matrix and selection, the install lines, and the vulnerability canary.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest

from tests.test_fsm_llm_regression.workflow_support import (
    load_workflow,
    passthrough_env,
)

_ROOT = Path(__file__).resolve().parents[2]
_TEXTS = {
    path.name: path.read_text(encoding="utf-8")
    for path in sorted((_ROOT / ".github" / "workflows").glob("*.y*ml"))
}
_WORKFLOWS = {name: load_workflow(text) for name, text in _TEXTS.items()}
_CI = _WORKFLOWS["python-package.yml"]["jobs"]
_CANARY_PINS = "tests/fixtures/canary-vulnerable-pins.txt"

#: Every job that holds a write scope. A new grant adds its line here.
_WRITE_ALLOWED = {
    ("python-package.yml", "dependency-review"): {"pull-requests"},
    ("refresh-pins.yml", "propose"): {"contents", "pull-requests"},
    ("release.yml", "publish"): {"id-token"},
    ("release.yml", "github-release"): {"contents"},
}

_USES = re.compile(r"^\s*(?:-\s*)?uses:\s*(\S+)(.*)$", re.MULTILINE)
_LINUX, _WINDOWS = "ubuntu-24.04", "windows-2025"


def _steps(job: dict[str, Any]) -> list[dict[str, Any]]:
    return [step for step in job.get("steps", []) if isinstance(step, dict)]


def _script(job: dict[str, Any]) -> str:
    return "\n".join(str(step.get("run", "")) for step in _steps(job))


def _jobs() -> list[tuple[str, str, dict[str, Any]]]:
    return [
        (f, j, job) for f, wf in _WORKFLOWS.items() for j, job in wf["jobs"].items()
    ]


_CODE_COMMANDS = re.compile(
    r"^(?:pip[\d.]*|pipx|uv|uvx|poetry|conda|npm|npx|yarn|pnpm|cargo|gem|bundle|go|"
    r"python[\d.]*|pytest|mypy|ruff|tox|nox|make|bash|sh|zsh|node|source)$"
)
_WRAPPERS = frozenset(
    {"sudo", "env", "time", "nice", "ionice", "exec", "xargs", "command", "timeout"}
)
_KEYWORDS = frozenset({"if", "then", "else", "elif", "fi", "do", "done", "while", "!"})


def runs_code(script: str) -> bool:
    """True when a shell `script` names an installer, an interpreter or a project script.

    Best effort (a test module never imports another):
    heredoc bodies, single-quoted and plain double-quoted strings are dropped, the rest is cut at
    `; & | ( ) { } $(` and newlines, and the first word of each piece (after keywords, wrappers
    such as `nice` or `sudo` with their options, and `NAME=value` assignments) is judged.
    """
    text = re.sub(
        r"<<-?\s*['\"]?(?P<tag>\w+)['\"]?[^\n]*\n.*?\n\s*(?P=tag)[ \t]*(?:\n|$)",
        "\n",
        script,
        flags=re.DOTALL,
    )
    text = re.sub(r"'[^']*'", "''", text)
    text = re.sub(r'"(?:[^"\\$`]|\\.|\$(?!\())*"', '""', text).replace('"', "")
    text = re.sub(r"\\\n", " ", text)
    text = re.sub(r"\$\(|[`;&|(){}]|\n", "\n", text)
    for piece in text.split("\n"):
        words = piece.split()
        while words:
            if words[0] in _WRAPPERS:
                words = words[1:]
                while words and (words[0].startswith("-") or words[0].isdigit()):
                    words = words[1:]
            elif words[0] in _KEYWORDS or re.fullmatch(r"[A-Za-z_]\w*=\S*", words[0]):
                words = words[1:]
            else:
                break
        if not words or words[0].startswith("#"):
            continue
        if _CODE_COMMANDS.match(words[0]) or words[0].startswith(("./", "scripts/")):
            return True
    return False


class TestWriteScopes:
    def test_the_top_level_token_reads_only(self):
        for name, workflow in _WORKFLOWS.items():
            assert isinstance(workflow["permissions"], dict), name
            assert "write" not in workflow["permissions"].values(), name

    def test_only_the_listed_jobs_hold_a_write_scope(self):
        found = {}
        for name, job_id, job in _jobs():
            granted = job.get("permissions") or {}
            assert isinstance(granted, dict), (name, job_id)
            if writes := {s for s, level in granted.items() if level == "write"}:
                found[name, job_id] = writes
        assert found == _WRITE_ALLOWED

    def test_a_job_with_a_write_scope_installs_nothing_and_runs_no_project_code(self):
        for name, job_id in _WRITE_ALLOWED:
            for step in _steps(_WORKFLOWS[name]["jobs"][job_id]):
                assert not str(step.get("uses", "")).startswith("actions/setup-")
                assert not runs_code(str(step.get("run", ""))), (name, job_id, step)

    @pytest.mark.parametrize(
        "script",
        ["pip install x", "python -m build", "pytest", "sudo pip install x"],
    )
    def test_the_scanner_finds_code(self, script: str):
        assert runs_code(script)

    def test_no_workflow_runs_on_pull_request_target(self):
        for name, workflow in _WORKFLOWS.items():
            assert "pull_request_target" not in workflow["on"], name


class TestActionPins:
    def test_every_action_is_a_full_sha_with_its_release_tag(self):
        for name, text in _TEXTS.items():
            uses = _USES.findall(text)
            assert uses, name
            for ref, rest in uses:
                assert re.fullmatch(r"[\w./-]+@[0-9a-f]{40}", ref), (name, ref)
                assert re.fullmatch(r"\s*#\s*v\d+(\.\d+)+\s*", rest), (name, ref, rest)

    def test_one_action_has_one_pin(self):
        pins: dict[str, set[str]] = {}
        for text in _TEXTS.values():
            for ref, _ in _USES.findall(text):
                action, _, sha = ref.partition("@")
                pins.setdefault(action, set()).add(sha)
        assert {a: s for a, s in pins.items() if len(s) > 1} == {}


class TestTheTestJobs:
    def test_the_matrix_covers_the_promised_pythons_on_linux_and_both_ends_on_windows(
        self,
    ):
        strategy = _CI["test"]["strategy"]
        legs = [
            (leg["os"], leg["python-version"]) for leg in strategy["matrix"]["include"]
        ]
        project = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        prefix = "Programming Language :: Python :: 3."
        promised = [
            "3." + c.removeprefix(prefix)
            for c in project["project"]["classifiers"]
            if c.startswith(prefix)
        ]
        ends = [promised[0], promised[-1]]
        assert legs == [(_LINUX, v) for v in promised] + [(_WINDOWS, v) for v in ends]
        assert project["project"]["requires-python"] == f">={promised[0]}"
        assert strategy["fail-fast"] is False

    def test_every_leg_runs_the_documented_selection_once(self):
        job = _CI["test"]
        markers = job["env"]["PYTEST_MARKERS"]
        agents = (_ROOT / "AGENTS.md").read_text(encoding="utf-8")
        assert f'pytest `-m "{markers}"` with no deselect' in agents
        assert "--deselect" not in _script(job)
        steps = [s for s in _steps(job) if "pytest" in str(s.get("run", ""))]
        assert [s["if"] for s in steps] == [
            "${{ !matrix.coverage }}",
            "${{ matrix.coverage }}",
        ]
        plain = steps[0]["run"].strip()
        assert plain == 'python -m pytest tests/ -q -m "$PYTEST_MARKERS"'
        assert steps[1]["run"].startswith(plain)
        assert "--cov-fail-under=" in steps[1]["run"]

    def test_every_install_names_dev_and_every_distribution(self):
        names = sorted(
            p.parent.name for p in (_ROOT / "packages").glob("*/pyproject.toml")
        )
        assert "llm-fsm-okf" in names
        lines = set()
        for job_id in ("lint", "test", "supply-chain"):
            found = re.findall(
                r"pip install -c constraints\.txt -e .*", _script(_CI[job_id])
            )
            assert len(found) == 1, job_id
            lines.update(found)
        (line,) = lines
        assert sorted(re.findall(r"-e packages/(\S+)", line)) == names
        extras = re.search(r'"\.\[(.+)\]"', line)
        assert extras and {"dev", "mcp", "otel", "a2a"} <= set(extras[1].split(","))

    def test_the_lint_job_runs_every_static_check(self):
        script = _script(_CI["lint"])
        for command in (
            "python scripts/audit_pth.py",
            "ruff check src/ packages/ tests/",
            "ruff format --check src/ packages/ tests/",
            "actionlint",
            "zizmor --offline .github/workflows",
            "python -m mypy -p fsm_llm ",
            "tests/test_fsm_llm_regression/test_import_contract.py",
            "python scripts/changelog_check.py check",
        ):
            assert command in script, command


class TestTheVulnerabilityAudit:
    def test_the_installed_environment_is_audited(self):
        assert "pip-audit --skip-editable" in _script(_CI["supply-chain"])
        review = _steps(_CI["dependency-review"])[-1]
        assert review["with"]["fail-on-severity"] == "high"

    def test_the_canary_pins_are_never_installed(self):
        files = ["Makefile", "tox.ini", "pyproject.toml", "constraints.txt"]
        texts = [(_ROOT / name).read_text(encoding="utf-8") for name in files]
        for line in "\n".join([*texts, *_TEXTS.values()]).splitlines():
            if "canary-vulnerable-pins" in line:
                assert "pip-audit" in line, line

    @pytest.mark.skipif(sys.platform == "win32", reason="CI runs this step on Linux")
    @pytest.mark.parametrize(
        ("audit_exit", "vulns", "passes"),
        [(1, 1, True), (1, 0, False), (0, 0, False), (2, 1, False)],
    )
    def test_the_canary_passes_only_when_the_audit_finds_the_vulnerable_pins(
        self, tmp_path: Path, audit_exit: int, vulns: int, passes: bool
    ):
        (script,) = [
            step["run"]
            for step in _steps(_CI["supply-chain"])
            if _CANARY_PINS in str(step.get("run", ""))
        ]
        report = '{"dependencies": [{"vulns": [%s]}]}' % ("{}" if vulns else "")
        stub = tmp_path / "pip-audit"
        stub.write_text(
            f"#!/usr/bin/env bash\necho '{report}' > \"${{@: -1}}\"\nexit {audit_exit}\n",
            encoding="utf-8",
        )
        stub.chmod(0o755)
        path = [str(tmp_path), str(Path(sys.executable).parent), os.environ["PATH"]]
        done = subprocess.run(
            ["bash", "-c", script],
            cwd=_ROOT,
            env={
                "PATH": os.pathsep.join(path),
                "RUNNER_TEMP": str(tmp_path),
                **passthrough_env(),
            },
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert (done.returncode == 0) is passes, done.stdout + done.stderr
