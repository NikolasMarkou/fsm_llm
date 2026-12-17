"""Tests for ``fsm_llm.cli_support``: the one skeleton under ``fsm-llm-okf`` and
``fsm-llm-skills`` (exit mapping, BrokenPipe parking, output escape,
``--max-seconds`` type). Control and non-ASCII characters are built with
``chr``: this file stays pure ASCII."""

from __future__ import annotations

import argparse
import errno
import inspect
import io
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import fsm_llm
import fsm_llm.okf.cli as okf_cli
import fsm_llm.skills.cli as skills_cli
from fsm_llm import cli_support
from fsm_llm.okf import OKFIssue
from fsm_llm.okf.constants import (
    OKF_MAX_LOAD_SECONDS,
)
from fsm_llm.skills.constants import (
    SKILL_MAX_LOAD_SECONDS,
)

_CLIS = pytest.mark.parametrize("mod", [okf_cli, skills_cli], ids=["okf", "skills"])
_ESC, _BIDI, _CJK = chr(0x1B), chr(0x202E), chr(0x7F51)
_SRC = Path(fsm_llm.__file__).resolve().parent.parent


class _Boom(Exception):
    """A stand-in for a CLI's domain error."""


def _raises(error: BaseException | type[BaseException]) -> Any:
    def command(args: Any) -> int:
        raise error

    return command


def _parser(func: Any) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("t")
    parser.add_argument("--n", type=cli_support.positive_seconds, default=1.0)
    parser.set_defaults(func=func)
    return parser


def _run(func: Any, *argv: str) -> int:
    return cli_support.run_cli(_parser(func), list(argv), prog="t", errors=(_Boom,))


def _max_seconds_types(mod: Any) -> list[Any]:
    """The ``type`` of every ``--max-seconds`` option of *mod*'s parser."""
    subs = [
        a
        for a in mod._build_parser()._actions
        if isinstance(a, argparse._SubParsersAction)
    ]
    return [
        action.type
        for sub in subs[0].choices.values()
        for action in sub._actions
        if "--max-seconds" in action.option_strings
    ]


class TestBothClisUseTheSharedCode:
    @_CLIS
    def test_the_entry_points_and_the_type_are_the_shared_ones(self, mod: Any) -> None:
        types = _max_seconds_types(mod)

        assert mod.run_cli is cli_support.run_cli
        assert mod.exit_main is cli_support.exit_main
        assert types and all(t is cli_support.positive_seconds for t in types)

    @_CLIS
    def test_the_skeleton_is_not_re_inlined(self, mod: Any) -> None:
        source = inspect.getsource(mod)
        needles = ["BrokenPipeError", "os.dup2", ".reconfigure(", "math.nan"]

        assert [n for n in needles if n in source] == []

    def test_the_skills_cli_imports_nothing_from_the_okf_cli(self) -> None:
        source = inspect.getsource(skills_cli)
        assert "okf_cli" not in source and "okf.cli" not in source

    def test_importing_it_loads_no_subpackage_and_fsm_llm_does_not_load_it(
        self, tmp_path: Path
    ) -> None:
        probe = (
            f"import sys; sys.path.insert(0, {str(_SRC)!r})\n"
            "import fsm_llm\n"
            "assert 'fsm_llm.cli_support' not in sys.modules\n"
            "import fsm_llm.cli_support\n"
            "subs = ('agents', 'reasoning', 'workflows', 'meta', 'monitor', 'eval', 'synthesis', 'testing')\n"
            "bad = [m for m in sys.modules if m.split('.')[:2] in "
            "[['fsm_llm', s] for s in subs]]\n"
            "assert not bad, bad\n"
            "for heavy in ('fsm_llm.okf', 'fsm_llm.engine.okf_bridge'):\n"
            "    assert heavy not in sys.modules, heavy\n"
        )

        done = subprocess.run(
            [sys.executable, "-c", probe],
            capture_output=True,
            text=True,
            timeout=60,
            cwd=tmp_path,
        )

        assert done.returncode == 0, done.stderr


class TestRunCli:
    def test_the_return_code_of_the_command_is_returned(self) -> None:
        assert (_run(lambda args: 0), _run(lambda args: 7)) == (0, 7)

    def test_ctrl_c_is_one_line_and_130(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert _run(_raises(KeyboardInterrupt)) == 130
        assert capsys.readouterr().err == "t: interrupted\n"

    @pytest.mark.parametrize("error", [_Boom("bad input"), FileNotFoundError("gone")])
    def test_a_domain_or_os_error_is_one_stripped_line_and_1(
        self, capsys: pytest.CaptureFixture[str], error: Exception
    ) -> None:
        assert _run(_raises(error)) == 1
        assert capsys.readouterr().err == f"t: error: {error}\n"

    def test_hostile_error_text_stays_one_short_line(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        text = f"a{_ESC}[31m\nb{_BIDI}c\r\n{'z' * 5000}"

        assert _run(_raises(_Boom(text))) == 1
        err = capsys.readouterr().err
        assert len(err.splitlines()) == 1 and err.endswith("\n")
        assert _ESC not in err and _BIDI not in err and len(err) < 1100

    @pytest.mark.parametrize("error", [RuntimeError, BrokenPipeError])
    def test_a_bug_and_a_broken_pipe_are_left_to_the_caller(
        self, error: type[BaseException]
    ) -> None:
        with pytest.raises(error):
            _run(_raises(error))

    def test_a_usage_error_is_exit_2_and_echoed_text_is_no_traceback(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        raw = io.BytesIO()
        monkeypatch.setattr(sys, "stderr", io.TextIOWrapper(raw, encoding="ascii"))
        monkeypatch.setattr(sys, "stdout", io.StringIO())  # no reconfigure: left alone

        with pytest.raises(SystemExit) as info:
            _run(lambda args: 0, _CJK)  # "unrecognized arguments" echoes it
        sys.stderr.flush()

        assert info.value.code == 2 and b"\\u7f51" in raw.getvalue()


class TestExitMain:
    @pytest.mark.parametrize("code", [0, 1, 130])
    def test_it_exits_with_the_code_of_main(self, code: int) -> None:
        with pytest.raises(SystemExit) as info:
            cli_support.exit_main(lambda: code)

        assert info.value.code == code

    @_CLIS
    def test_a_broken_stdout_pipe_parks_stdout_and_exits_1(
        self, mod: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def talk(args: Any) -> int:
            print("a line for a reader that is gone")
            return 0

        read_fd, write_fd = os.pipe()
        os.close(read_fd)  # the reader is gone: the first flush gets EPIPE
        stream = open(write_fd, "w", encoding="utf-8", closefd=True)
        monkeypatch.setattr(sys, "stdout", stream)
        monkeypatch.setattr(mod, "_cmd_list", talk)
        monkeypatch.setattr(sys, "argv", [mod._PROG, "list", "somewhere"])

        try:
            with pytest.raises(SystemExit) as info:
                mod.main_cli()
            assert info.value.code == 1
            stream.flush()  # parked on /dev/null now: nothing left to fail
        finally:
            monkeypatch.undo()
            stream.close()


class _Stdout:
    """A stdout whose flush fails with a given error, on a real file descriptor.

    The descriptor is what ``exit_main`` parks on ``os.devnull`` after a broken pipe;
    ``parked()`` writes one byte to it and says whether that byte stayed out of the file.
    """

    def __init__(self, path: Path, error: OSError) -> None:
        self._path, self._error = path, error
        self._fd = os.open(path, os.O_WRONLY | os.O_CREAT)

    def write(self, text: str) -> int:
        return len(text)

    def flush(self) -> None:
        raise self._error

    def fileno(self) -> int:
        return self._fd

    def parked(self) -> bool:
        os.write(self._fd, b"x")
        return self._path.stat().st_size == 0

    def close(self) -> None:
        os.close(self._fd)


def _einval(filename: str | None = None) -> OSError:
    """What a closed Windows pipe gives (no file name), or a Windows path error (a name)."""
    if filename is None:
        return OSError(errno.EINVAL, "Invalid argument")
    return OSError(errno.EINVAL, "Invalid argument", filename)


class TestWindowsBrokenPipe:
    """Windows reports a gone reader as ``OSError`` with ``EINVAL`` on write or flush,
    not ``BrokenPipeError`` (plan d7719b03 step 7). The platform is simulated here;
    unverified until the Windows run of the CI matrix."""

    @pytest.fixture
    def stdout_with(self, tmp_path: Path) -> Any:
        """A factory of `_Stdout` over a file in tmp_path; the descriptors are closed after."""
        made: list[_Stdout] = []

        def make(error: OSError) -> _Stdout:
            stream = _Stdout(tmp_path / f"out{len(made)}", error)
            made.append(stream)
            return stream

        yield make
        for stream in made:
            stream.close()

    @pytest.mark.parametrize(
        ("error", "platform", "expected"),
        [
            (BrokenPipeError(), "linux", True),
            (BrokenPipeError(), "win32", True),
            (BrokenPipeError(), "darwin", True),
            (
                OSError(errno.EPIPE, "Broken pipe"),
                "linux",
                True,
            ),  # is a BrokenPipeError
            (_einval(), "win32", True),
            (_einval(), "linux", False),
            (_einval(), "darwin", False),
            # Windows maps a bad path (ERROR_INVALID_NAME, ERROR_INVALID_PARAMETER)
            # to EINVAL too; a path error names the file, a closed pipe does not.
            (_einval("bad<name"), "win32", False),
            (OSError(errno.ENOSPC, "No space left"), "win32", False),
            (OSError("no errno"), "win32", False),
            (ValueError("x"), "win32", False),
        ],
    )
    def test_which_errors_are_a_gone_reader(
        self,
        monkeypatch: pytest.MonkeyPatch,
        error: BaseException,
        platform: str,
        expected: bool,
    ) -> None:
        monkeypatch.setattr(sys, "platform", platform)

        assert cli_support._is_broken_pipe(error) is expected

    @pytest.mark.parametrize("platform", ["win32", "linux", "darwin"])
    def test_a_broken_pipe_error_parks_stdout_on_every_platform(
        self, monkeypatch: pytest.MonkeyPatch, stdout_with: Any, platform: str
    ) -> None:
        stream = stdout_with(BrokenPipeError())
        monkeypatch.setattr(sys, "platform", platform)
        monkeypatch.setattr(sys, "stdout", stream)

        with pytest.raises(SystemExit) as info:
            cli_support.exit_main(lambda: 0)

        assert info.value.code == 1 and stream.parked()

    def test_einval_on_flush_parks_stdout_and_exits_1_on_windows(
        self, monkeypatch: pytest.MonkeyPatch, stdout_with: Any
    ) -> None:
        stream = stdout_with(_einval())
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setattr(sys, "stdout", stream)

        with pytest.raises(SystemExit) as info:
            cli_support.exit_main(lambda: 0)

        assert info.value.code == 1 and stream.parked()

    def test_the_same_error_elsewhere_is_an_ordinary_error(
        self, monkeypatch: pytest.MonkeyPatch, stdout_with: Any
    ) -> None:
        stream = stdout_with(_einval())
        monkeypatch.setattr(sys, "platform", "linux")
        monkeypatch.setattr(sys, "stdout", stream)

        with pytest.raises(OSError) as info:
            cli_support.exit_main(lambda: 0)

        assert info.value.errno == errno.EINVAL and not stream.parked()

    @pytest.mark.parametrize(
        ("platform", "reraised"), [("win32", True), ("linux", False)]
    )
    def test_run_cli_hands_a_windows_broken_pipe_to_exit_main_only_there(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        platform: str,
        reraised: bool,
    ) -> None:
        monkeypatch.setattr(sys, "platform", platform)
        func = _raises(_einval())

        if reraised:
            with pytest.raises(OSError):
                _run(func)
        else:
            assert _run(func) == 1
            assert "error: " in capsys.readouterr().err

    def test_a_windows_path_error_is_reported_not_taken_for_a_gone_reader(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.setattr(sys, "platform", "win32")

        assert (
            _run(_raises(_einval("bad<name"))) == 1
        )  # not re-raised, stdout not parked

        assert "error: " in capsys.readouterr().err

    def test_a_windows_path_error_does_not_park_stdout(
        self, monkeypatch: pytest.MonkeyPatch, stdout_with: Any
    ) -> None:
        stream = stdout_with(_einval("bad<name"))
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setattr(sys, "stdout", stream)

        with pytest.raises(OSError) as info:
            cli_support.exit_main(lambda: 0)

        assert info.value.filename == "bad<name" and not stream.parked()

    @_CLIS
    def test_both_clis_park_stdout_on_a_windows_broken_pipe(
        self, mod: Any, monkeypatch: pytest.MonkeyPatch, stdout_with: Any
    ) -> None:
        def talk(args: Any) -> int:
            print("a line for a reader that is gone")
            return 0

        stream = stdout_with(_einval())
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setattr(sys, "stdout", stream)
        monkeypatch.setattr(mod, "_cmd_list", talk)
        monkeypatch.setattr(sys, "argv", [mod._PROG, "list", "somewhere"])

        with pytest.raises(SystemExit) as info:
            mod.main_cli()

        assert info.value.code == 1 and stream.parked()


class TestSmallHelpers:
    def test_positive_seconds_refuses_what_is_not_a_finite_positive_number(
        self, subtests
    ) -> None:
        for text in ["0", "-1", "nan", "inf", "-inf", "x", ""]:
            with subtests.test(text=text):
                with pytest.raises(argparse.ArgumentTypeError):
                    cli_support.positive_seconds(text)

    def test_positive_seconds_accepts_a_positive_number(self) -> None:
        assert cli_support.positive_seconds("0.5") == 0.5


class _Issue:
    def __init__(self, severity: str, code: str, path: str = "p") -> None:
        self.severity, self.code, self.path = severity, code, path
        self.message = "m\x1b[31m"


class TestOneValidateReport:
    """F-OK-09, F-XD-11, F-OK-08: the shared report and ``--max-seconds``."""

    @staticmethod
    def _report(issues: list[Any], *, strict: bool = False) -> Callable[[], int]:
        return lambda: cli_support.report_issues(
            issues,
            label="things",
            count=3,
            strict=strict,
            where=lambda issue: issue.path,
        )

    def test_the_report_lines_the_summary_and_the_exit_code(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        issues = [_Issue("warning", "w"), _Issue("info", "i"), _Issue("error", "e")]

        code = self._report(issues)()

        out, err = capsys.readouterr()
        assert code == 1
        assert out == "warning w p m\ninfo i p m\nerror e p m\n"
        assert err == "3 things, 1 errors, 1 warnings, 1 info\n"

    def test_a_warning_fails_only_under_strict(self) -> None:
        warnings = [_Issue("warning", "w")]

        assert self._report(warnings)() == 0
        assert self._report(warnings, strict=True)() == 1
        assert self._report([])() == 0

    @pytest.mark.parametrize("code", ["load-deadline", "check-deadline"])
    def test_both_deadline_codes_hint_the_flag(
        self, capsys: pytest.CaptureFixture[str], code: str
    ) -> None:
        self._report([_Issue("error", code)])()

        assert capsys.readouterr().out.endswith("m (raise with --max-seconds)\n")

    def test_other_codes_have_no_hint(self, capsys: pytest.CaptureFixture[str]) -> None:
        self._report([_Issue("error", "type-missing")])()

        assert "--max-seconds" not in capsys.readouterr().out

    def test_the_okf_cli_hints_a_check_deadline(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        (tmp_path / "a.md").write_text("---\ntype: Note\n---\nx\n", encoding="utf-8")
        deadline = OKFIssue(severity="error", code="check-deadline", message="late")
        monkeypatch.setattr(okf_cli, "check_bundle", lambda bundle: [deadline])

        code = okf_cli.main(["validate", str(tmp_path)])

        out = capsys.readouterr().out
        assert code == 1
        assert "error check-deadline - late (raise with --max-seconds)" in out

    def test_the_max_seconds_argument_is_one_definition(self) -> None:
        parser = argparse.ArgumentParser()
        cli_support.add_max_seconds(parser, 7.0)
        action = next(a for a in parser._actions if "--max-seconds" in a.option_strings)

        assert action.type is cli_support.positive_seconds
        assert parser.parse_args([]).max_seconds == 7.0
        assert parser.parse_args(["--max-seconds", "2"]).max_seconds == 2.0

    def test_neither_cli_repeats_the_report_or_the_argument(self) -> None:
        for mod in (okf_cli, skills_cli):
            source = inspect.getsource(mod)
            assert "raise with --max-seconds" not in source
            assert "type=positive_seconds" not in source
            assert "Counter" not in source

    def test_the_defaults_are_still_the_per_format_constants(self) -> None:
        for mod, default in (
            (okf_cli, OKF_MAX_LOAD_SECONDS),
            (skills_cli, SKILL_MAX_LOAD_SECONDS),
        ):
            parser = mod._build_parser()
            sub = next(
                a for a in parser._actions if isinstance(a, argparse._SubParsersAction)
            )
            action = next(
                a
                for a in sub.choices["validate"]._actions
                if "--max-seconds" in a.option_strings
            )
            assert action.default == default
