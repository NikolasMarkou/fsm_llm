"""The skeleton shared by the command-line entry points: exit-code mapping, BrokenPipe
parking, the unencodable-output escape, the ``--max-seconds`` argument, the ``validate``
report and the ``--env-file`` flag (only for a CLI that can build a model interface).

``run_cli`` returns 0, 1 or 130 and lets a broken pipe and a usage ``SystemExit`` through;
``exit_main`` never returns. A kernel module.
"""

from __future__ import annotations

import argparse
import errno
import math
import os
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from contextlib import suppress
from typing import Any, NoReturn

from .constants import CLI_EXIT_FAILURE, CLI_EXIT_INTERRUPTED, CLI_EXIT_OK
from .env import load_env
from .text import capped_line, strip_unsafe_text

__all__ = [
    "add_env_file",
    "add_max_seconds",
    "apply_env_file",
    "escape_unencodable_output",
    "exit_main",
    "load_env_file",
    "positive_seconds",
    "report_error",
    "report_issues",
    "run_cli",
]

_DEADLINE_CODES = ("load-deadline", "check-deadline")  # both obey --max-seconds


def escape_unencodable_output() -> None:
    """Make stdout and stderr write unencodable text as ``\\uXXXX``, not raise.
    Process-level, never undone; a stream without ``reconfigure`` is left alone."""
    for stream in (sys.stdout, sys.stderr):
        with suppress(AttributeError, ValueError):  # io.UnsupportedOperation too
            stream.reconfigure(errors="backslashreplace")  # type: ignore[union-attr]


def report_error(prog: str, message: str) -> None:
    """One stderr line ``prog: message``, control-stripped and capped."""
    print(f"{prog}: {capped_line(message, 1000)}", file=sys.stderr)


def positive_seconds(text: str) -> float:
    """argparse ``type`` of ``--max-seconds``: a finite number above zero."""
    try:
        seconds = float(text)
    except ValueError:
        seconds = math.nan
    if not 0 < seconds < math.inf:
        raise argparse.ArgumentTypeError("must be a finite number above 0")
    return seconds


def add_max_seconds(
    parser: argparse.ArgumentParser, default: float, *, metavar: str | None = None
) -> None:
    """Add ``--max-seconds`` (type ``positive_seconds``) to *parser*."""
    parser.add_argument(
        "--max-seconds",
        type=positive_seconds,
        default=default,
        metavar=metavar,
        help="wall-clock budget of the load (default %(default)s)",
    )


def add_env_file(parser: argparse.ArgumentParser) -> None:
    """Add ``--env-file PATH`` (dest ``env_file``, default ``None``) to *parser*.

    Only a CLI that can build a model interface adds it. Pair it with
    :func:`apply_env_file`, called after parsing and before the model is resolved.
    """
    parser.add_argument(
        "--env-file",
        default=None,
        metavar="PATH",
        help="read this .env file into the environment first (a variable the "
        "process already has wins, a blank one counts as unset (to keep one "
        "empty on purpose, do not name it in the file); no .env file is "
        "read without this flag)",
    )


# The one place a bad ``--env-file`` becomes a one-line failure: do NOT translate inside ``load_env``, call it directly from a CLI, or echo file bytes.
def load_env_file(path: str | os.PathLike[str]) -> None:
    """``load_env(path)`` with a one-line failure for every CLI.

    Raises ``FileNotFoundError`` for a path that is not a file and, for a file that
    cannot be read or decoded, one that names the path and the class of failure
    (``permission denied`` or ``not UTF-8 text``), never a byte of the file.
    """
    try:
        load_env(path)
    except (PermissionError, UnicodeDecodeError) as exc:
        why = (
            "permission denied"
            if isinstance(exc, PermissionError)
            else "not UTF-8 text"
        )
        raise FileNotFoundError(f"Cannot read .env file at {path}: {why}") from None


def apply_env_file(args: argparse.Namespace) -> None:
    """Read ``args.env_file`` (when given) with ``load_env_file``.

    The file fills only variables the process has not set (a blank one counts as not
    set), so the model precedence is the ``--model`` flag, the process environment,
    the file, then ``ModelNotConfiguredError``. Raises ``FileNotFoundError`` as
    :func:`load_env_file` does; every caller turns it into one stderr line and exit 1.
    """
    path = getattr(args, "env_file", None)
    if path is not None:
        load_env_file(path)


def report_issues(
    issues: Iterable[Any],
    *,
    label: str,
    count: int,
    strict: bool,
    where: Callable[[Any], str],
) -> int:
    """Print one stdout line per issue (``severity code where message``, plus a
    ``--max-seconds`` hint on a deadline code) and ``count label, N errors, ...``
    on stderr; return 1 on an error, or a warning when *strict*, else 0. Each
    issue needs ``severity``, ``code`` and ``message``; *where* names its place."""
    found = list(issues)
    for issue in found:
        hint = " (raise with --max-seconds)" if issue.code in _DEADLINE_CODES else ""
        line = f"{issue.severity} {issue.code} {where(issue)} {issue.message}{hint}"
        print(strip_unsafe_text(line))
    n = Counter(issue.severity for issue in found)
    summary = f"{count} {label}, {n['error']} errors, {n['warning']} warnings, "
    print(strip_unsafe_text(f"{summary}{n['info']} info"), file=sys.stderr)
    return CLI_EXIT_FAILURE if n["error"] or (strict and n["warning"]) else CLI_EXIT_OK


def run_cli(
    parser: argparse.ArgumentParser,
    argv: Sequence[str] | None,
    *,
    prog: str,
    errors: tuple[type[BaseException], ...],
) -> int:
    """Run the command bound as ``func``. Ctrl-C is 130; *errors* (the domain error)
    or an ``OSError`` is one stderr line and 1. Output is made safe before parsing,
    so an unencodable argument echoed by a usage error is no traceback."""
    escape_unencodable_output()
    args = parser.parse_args(argv)
    caught: tuple[type[BaseException], ...] = (*errors, OSError)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        report_error(prog, "interrupted")
        return CLI_EXIT_INTERRUPTED
    except caught as exc:
        if _is_broken_pipe(exc):
            raise  # handled by exit_main, which owns stdout
        report_error(prog, f"error: {exc}")
        return CLI_EXIT_FAILURE


def _is_broken_pipe(exc: BaseException) -> bool:
    """Whether *exc* says the reader of stdout is gone.

    True for a ``BrokenPipeError``, and on Windows also for an ``OSError`` whose
    ``errno`` is ``EINVAL`` and which names no file (a write to a closed pipe). A bad
    path gives ``EINVAL`` there too, but that error names the file.
    """
    if isinstance(exc, BrokenPipeError):
        return True
    return (
        sys.platform == "win32"
        and isinstance(exc, OSError)
        and exc.errno == errno.EINVAL
        and exc.filename is None
    )


def exit_main(main: Callable[[], int]) -> NoReturn:
    """Console-script body: exit with ``main()``'s code."""
    try:
        code = main()
        sys.stdout.flush()
    except OSError as exc:
        if not _is_broken_pipe(exc):
            raise
        # Piped into `head`: park stdout so the exit flush prints no second error.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        code = CLI_EXIT_FAILURE
    sys.exit(code)
