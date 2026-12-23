"""Tests for ``fsm_llm.cli_support``: the one skeleton under ``fsm-llm-okf`` and
``fsm-llm-skills`` (exit mapping, BrokenPipe parking, output escape,
``--max-seconds`` type). Control and non-ASCII characters are built with
``chr``: this file stays pure ASCII."""

from __future__ import annotations

import argparse
import errno
import io
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import fsm_llm
import fsm_llm_okf.cli as okf_cli
import fsm_llm_skills.cli as skills_cli
from fsm_llm import cli_support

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


class TestRunCli:
    def test_hostile_error_text_stays_one_short_line(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        text = f"a{_ESC}[31m\nb{_BIDI}c\r\n{'z' * 5000}"

        assert _run(_raises(_Boom(text))) == 1
        err = capsys.readouterr().err
        assert len(err.splitlines()) == 1 and err.endswith("\n")
        assert _ESC not in err and _BIDI not in err and len(err) < 1100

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

    def test_the_same_error_elsewhere_is_an_ordinary_error(
        self, monkeypatch: pytest.MonkeyPatch, stdout_with: Any
    ) -> None:
        stream = stdout_with(_einval())
        monkeypatch.setattr(sys, "platform", "linux")
        monkeypatch.setattr(sys, "stdout", stream)

        with pytest.raises(OSError) as info:
            cli_support.exit_main(lambda: 0)

        assert info.value.errno == errno.EINVAL and not stream.parked()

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


class TestSmallHelpers:
    def test_positive_seconds_refuses_what_is_not_a_finite_positive_number(
        self, subtests
    ) -> None:
        for text in ["0", "-1", "nan", "inf", "-inf", "x", ""]:
            with subtests.test(text=text):
                with pytest.raises(argparse.ArgumentTypeError):
                    cli_support.positive_seconds(text)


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

    def test_a_warning_fails_only_under_strict(self) -> None:
        warnings = [_Issue("warning", "w")]

        assert self._report(warnings)() == 0
        assert self._report(warnings, strict=True)() == 1
        assert self._report([])() == 0
