"""Tests for ``fsm-llm-skills`` (``fsm_llm_skills.cli``): commands, exit
codes, output hygiene, wiring. Control, bidi and non-ASCII characters are built
with ``chr`` or YAML escapes: this file stays pure ASCII."""

from __future__ import annotations

import errno
import importlib
import io
import os
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest

import fsm_llm_skills.cli as skills_cli
from fsm_llm_skills import AgentSkill, SkillCatalog, SkillIssue
from fsm_llm_skills import catalog as skills_catalog
from fsm_llm_skills.cli import main
from fsm_llm_skills.errors import SkillError
from tests.conftest import EveryReadLater, symlink_or_skip

_REPO = Path(__file__).resolve().parents[2]
_ESC, _BIDI, _ZWSP, _CJK = chr(0x1B), chr(0x202E), chr(0x200B), chr(0x7F51)
_HOSTILE = f"a{_ESC}[31mred{_ESC}]0;title{chr(7)}b{_BIDI}c{_ZWSP}d"
_TINY = (
    "1e-9"  # a load budget that is spent before the first skill, with `_spent_clock`
)


def _yaml(text: str) -> str:
    """A double-quoted YAML scalar for *text* using escapes only (ASCII source)."""
    body = "".join(
        f"\\u{ord(c):04x}" if ord(c) > 126 or ord(c) < 32 else c for c in text
    )
    return '"' + body.replace('"', '\\"') + '"'


def _skill(
    root: Path,
    name: str,
    description: str = "Does a thing. Use when asked.",
    body: str = "Body line.\n",
    extra: str = "",
    files: dict[str, str] | None = None,
) -> Path:
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    front = f"name: {name}\ndescription: {description}\n{extra}"
    (folder / "SKILL.md").write_text(f"---\n{front}---\n{body}", encoding="utf-8")
    for rel, text in (files or {}).items():
        target = folder / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    return folder


def _run(capsys: pytest.CaptureFixture[str], *argv: str | Path) -> tuple[int, str, str]:
    code = main([str(a) for a in argv])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _path_limit_problem(path: Path) -> str | None:
    """Why *path* cannot be used as a long, missing skill root here, or ``None``.

    Interface contract: *path* is a long path that does not exist. The probe makes
    the two calls the skill loader makes (``resolve`` then ``is_dir``). Returns a
    skip reason when either raises ``OSError`` (a short path limit: ENAMETOOLONG on
    Windows), else ``None`` (the loader reports the missing root with the
    whole path in the message). Raises nothing.
    """
    try:
        path.resolve().is_dir()
    except OSError as exc:
        return f"this file system refuses a path of {len(str(path))} characters: {exc}"
    return None


@pytest.fixture
def _spent_clock(monkeypatch: pytest.MonkeyPatch) -> EveryReadLater:
    """``time`` of the skills catalog moves a second per read, so `_TINY` is spent."""
    clock = EveryReadLater()
    monkeypatch.setattr(skills_catalog, "time", clock)
    return clock


@pytest.fixture
def clean(tmp_path: Path) -> Path:
    """A skills directory with two clean skills, one with bundled files."""
    root = tmp_path / "skills"
    _skill(root, "alpha", files={"references/guide.md": "Guide text.\n", "x.txt": "x"})
    _skill(root, "beta", description="Second skill.")
    return root


def _stub_catalog(
    monkeypatch: pytest.MonkeyPatch, *, issues: tuple[SkillIssue, ...] = ()
) -> None:
    """Make the CLI load a catalog whose strings were built WITHOUT the models'
    own control-stripping, so only the CLI's printing can keep them off the
    terminal."""
    skill = AgentSkill.model_construct(
        name=_HOSTILE, description=_HOSTILE, resources=(f"r{_ESC}[31m.md",)
    )
    catalog = SkillCatalog([skill], issues=issues)
    monkeypatch.setattr(skills_cli, "load_skills", lambda *a, **k: catalog)


class TestValidate:
    def test_an_error_issue_prints_severity_code_path_message_and_exits_1(
        self, clean: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        (clean / "broken").mkdir()
        (clean / "broken" / "SKILL.md").write_text(
            "---\nname: broken\n---\nx\n", encoding="utf-8"
        )

        code, out, err = _run(capsys, "validate", clean)

        assert code == 1
        severity, issue_code, path, message = out.splitlines()[0].split(" ", 3)
        assert (severity, issue_code, path) == (
            "error",
            "description-missing",
            "broken/SKILL.md",
        )
        assert message
        assert "1 errors" in err and "2 skills" in err

    def test_a_symlinked_skill_md_is_an_error_and_exits_1(
        self, clean: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        (clean / "linked").mkdir()
        symlink_or_skip(clean / "linked" / "SKILL.md", clean / "alpha" / "SKILL.md")

        code, out, _ = _run(capsys, "validate", clean)

        assert code == 1 and "error skill-md-unreadable linked/SKILL.md" in out

    def test_a_directory_with_no_skill_warns_and_strict_fails(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        code, out, _ = _run(capsys, "validate", tmp_path)

        assert code == 0 and out.startswith("warning no-skills ")
        assert _run(capsys, "validate", tmp_path, "--strict")[0] == 1

    def test_a_spent_budget_is_an_error_with_a_hint_and_exits_1(
        self,
        clean: Path,
        capsys: pytest.CaptureFixture[str],
        _spent_clock: EveryReadLater,
    ) -> None:
        code, out, err = _run(capsys, "validate", clean, "--max-seconds", _TINY)

        assert code == 1
        assert "error load-deadline" in out and "raise with --max-seconds" in out
        assert "loaded incompletely" not in err  # validate reports the issue itself


class TestListShow:
    def test_the_empty_path_lists_every_file_of_a_skill(
        self, clean: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        code, out, _ = _run(capsys, "show", "alpha", clean, "--file", "")

        assert code == 0 and "files under '' (2)" in out
        assert out.rstrip().endswith("references/guide.md\nx.txt")

    def test_an_empty_path_on_a_skill_without_files_stays_refused(
        self, clean: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        code, out, err = _run(capsys, "show", "beta", clean, "--file", "")

        assert (code, out) == (1, "")
        assert err.strip().startswith("fsm-llm-skills: error: ")
        assert len(err.splitlines()) == 1

    def test_an_unknown_skill_is_a_line_with_a_close_name_and_exit_1(
        self, clean: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        code, out, err = _run(capsys, "show", "alpah", clean)

        assert (code, out) == (1, "")
        assert (
            err.strip() == "fsm-llm-skills: no skill named 'alpah'; did you mean: alpha"
        )

    def test_hostile_skill_text_never_reaches_the_terminal_raw(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _skill(
            tmp_path,
            "evil",
            description=_yaml(_HOSTILE),
            body=f"body {_HOSTILE}\n",
            files={"notes.txt": f"file {_HOSTILE}\n"},
        )
        bad = {_ESC, _BIDI, _ZWSP, chr(7)}

        for argv in (
            ["list", tmp_path],
            ["show", "evil", tmp_path],
            ["show", "evil", tmp_path, "--file", "notes.txt"],
        ):
            code, out, err = _run(capsys, *argv)
            assert code == 0, err
            assert not bad & set(out + err)
            assert "red" in out

    def test_unencodable_text_is_written_as_escapes_on_every_call(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _skill(tmp_path, "cjk", description=_yaml(_CJK + "x"))
        raw = io.BytesIO()
        stream = io.TextIOWrapper(raw, encoding="ascii", errors="strict")
        monkeypatch.setattr(sys, "stdout", stream)
        monkeypatch.setattr(
            sys, "stderr", io.TextIOWrapper(io.BytesIO(), encoding="ascii")
        )

        assert main(["list", str(tmp_path)]) == 0
        assert main(["list", str(tmp_path)]) == 0  # idempotent
        stream.flush()

        assert raw.getvalue().count(b"\\u7f51x") == 2


class TestExitCodes:
    @pytest.mark.parametrize(
        "argv",
        [
            [],
            ["bogus"],
            ["validate"],
            ["show", "only-a-name"],
            ["list", ".", "--nope"],
            ["show", "n", ".", "--offset", "x"],
            *(["list", ".", "--max-seconds", s] for s in "0 -1 nan inf abc".split()),
        ],
    )
    def test_usage_errors_exit_2(self, argv: list[str]) -> None:
        with pytest.raises(SystemExit) as info:
            main(argv)

        assert info.value.code == 2

    def test_help_exits_0(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as info:
            main(["--help"])

        assert info.value.code == 0 and "fsm-llm-skills" in capsys.readouterr().out

    def test_a_very_long_error_line_is_capped(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        # No real path: the cap of report_error must not depend on PATH_MAX.
        def boom(*args: Any, **kwargs: Any) -> Any:
            raise SkillError("x" * 2400)

        monkeypatch.setattr(skills_cli, "load_skills", boom)

        code, _, err = _run(capsys, "list", ".")

        prefix = "fsm-llm-skills: "
        assert code == 1 and len(err.splitlines()) == 1
        assert 1000 < len(err) < 1100
        # the line is the prefix plus exactly the 1,000 characters of the cap
        assert len(err) == len(prefix) + 1000 + 1  # the newline

    @pytest.mark.parametrize("command", ["_cmd_validate", "_cmd_list", "_cmd_show"])
    def test_ctrl_c_exits_130_for_every_command(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        command: str,
    ) -> None:
        def boom(args: Any) -> int:
            raise KeyboardInterrupt

        monkeypatch.setattr(skills_cli, command, boom)
        extra = ["name", "."] if command == "_cmd_show" else ["."]

        try:
            code, out, err = _run(capsys, command[5:], *extra)
        except KeyboardInterrupt:  # a leaked interrupt must fail this test only
            pytest.fail("main() let a KeyboardInterrupt escape")

        assert (code, out) == (130, "")
        assert "interrupted" in err

    def test_main_cli_exits_with_the_code(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(sys, "argv", [skills_cli._PROG, "list", "/no/such/dir"])

        with pytest.raises(SystemExit) as info:
            skills_cli.main_cli()

        assert info.value.code == 1

    def test_a_broken_stdout_pipe_parks_stdout_and_exits_1(
        self, clean: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        read_fd, write_fd = os.pipe()
        os.close(read_fd)  # the reader is gone: the first flush gets EPIPE
        stream = open(write_fd, "w", encoding="utf-8", closefd=True)
        monkeypatch.setattr(sys, "stdout", stream)
        monkeypatch.setattr(sys, "argv", [skills_cli._PROG, "list", str(clean)])

        try:
            with pytest.raises(SystemExit) as info:
                skills_cli.main_cli()
            assert info.value.code == 1
            stream.flush()  # parked on /dev/null now: nothing left to fail
        finally:
            monkeypatch.undo()
            stream.close()

    def test_python_dash_m_runs_the_tool(self, clean: Path) -> None:
        result = subprocess.run(
            [
                sys.executable,
                "-I",
                "-m",
                "fsm_llm_skills.cli",
                "list",
                str(clean),
            ],
            capture_output=True,
            text=True,
            timeout=60,
            cwd=_REPO,
        )

        assert result.returncode == 0, result.stderr
        assert result.stdout.startswith("alpha\t")


class TestPathLimitProbe:
    """The probe that lets the real-path test skip where a path is too long (a
    short MAX_PATH: Windows) and run where it is not (Linux)."""

    def test_the_old_test_form_fails_where_the_path_is_too_long(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        # What the first CI run showed on a short-path volume: is_dir() raising
        # ENAMETOOLONG gives the terse "cannot open skill root" line, so a bound on
        # the real path is false there.
        def too_long(self: Path) -> bool:
            raise OSError(errno.ENAMETOOLONG, "File name too long")

        monkeypatch.setattr(Path, "is_dir", too_long)
        far = tmp_path.joinpath(*["d" * 200] * 12, "x")

        code, _, err = _run(capsys, "list", far)

        assert code == 1 and not 1000 < len(err) < 1100
        assert _path_limit_problem(far)


class TestWiring:
    def test_the_console_script_is_declared_and_its_target_imports(self) -> None:
        with open(_REPO / "packages/llm-fsm-skills/pyproject.toml", "rb") as handle:
            scripts = tomllib.load(handle)["project"]["scripts"]

        assert scripts["fsm-llm-skills"] == "fsm_llm_skills.cli:main_cli"
        module, attr = scripts["fsm-llm-skills"].split(":")
        assert callable(getattr(importlib.import_module(module), attr))
