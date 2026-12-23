"""
CLI entry point for the design chat (``fsm-llm-design``).

Usage:
    fsm-llm-design --library ./library                       # build, then keep adjusting
    fsm-llm-design --edit appointment --library ./library    # open a saved artifact
    fsm-llm-design --resume appointment --library ./library  # reopen a kept design session

Nothing is saved unasked: the library is written only by ``/save`` and ``/save-session``.
The chat reads stdin and writes stdout; notices and errors go to stderr.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from fsm_llm.cli_support import add_env_file, apply_env_file, exit_main, run_cli
from fsm_llm.engine.executables import default_registry
from fsm_llm.llm import PLACEHOLDER_MODEL, resolve_model
from fsm_llm.meta.cli_support import (
    BUILDER_CLI_ERRORS,
    add_builder_flags,
    build_config,
    role_facts,
    user_registry,
)
from fsm_llm.meta.definitions import ArtifactType
from fsm_llm.meta.exceptions import MetaBuilderError

from .chat import run_chat
from .reply import ReplyKind
from .session import DesignSession

_PROG = "fsm-llm-design"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=_PROG,
        description="The design chat: build an FSM, a workflow or an agent preset with a "
        "model, checked by the real validators, then keep changing the draft (needs a "
        "model). --edit NAME opens a saved artifact instead of a new build, --resume NAME "
        "a kept session",
        epilog="say what to build, then say what to change; a line that starts with / is a "
        "command (/help lists them: /show, /diff, /check, /fix, /undo, /redo, /try, /save, "
        "/load, /quit). The artifact is written only by /save; /save-session NAME keeps the "
        "session itself (--resume NAME reopens it).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_builder_flags(parser)
    parser.add_argument(
        "--type",
        choices=[t.value for t in ArtifactType],
        help="the artifact type, fsm when not given (nothing chooses it for you): the type "
        "of the build, or with --edit which kind of NAME to open",
    )
    parser.add_argument(
        "--library",
        metavar="DIR",
        help="the library /save, /load and /list use and --edit and --resume read; a "
        "saved FSM runs with fsm-llm --library DIR --name NAME, a saved workflow or agent "
        "with fsm-llm-run NAME --library DIR (a workflow may name your own documents only "
        "when --executables points at DIR/executables)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="with --library: /save NAME and /save-session NAME may replace any existing "
        "NAME (default: only a name the session loaded, saved or resumed itself)",
    )
    parser.add_argument(
        "--edit",
        metavar="NAME",
        help="open the saved artifact NAME of --library as version 1 of the chat "
        "(--type picks fsm, workflow or agent when NAME is ambiguous; "
        "a document the builder cannot write again opens read-only with the reason)",
    )
    parser.add_argument(
        "--resume",
        metavar="NAME",
        help="reopen the design session NAME kept in --library DIR/design by /save-session "
        "(the versions, the undo and redo position and the names it owned "
        "come back; every document is checked again; not combinable with --edit or --type)",
    )
    add_env_file(parser)
    parser.set_defaults(func=_run, parser=parser)
    return parser


def _check_flags(args: argparse.Namespace) -> None:
    """Usage errors (exit 2): flags that only make sense together."""
    parser: argparse.ArgumentParser = args.parser
    if args.edit is not None and not args.edit.strip():
        parser.error("--edit needs a name")
    if args.edit is not None and not args.library:
        parser.error("--edit needs --library")
    if args.resume is not None:
        if not args.resume.strip():
            parser.error("--resume needs a name")
        if not args.library:
            parser.error("--resume needs --library")
        if args.edit is not None:
            parser.error("--resume and --edit open different things; give one")
        if args.type:
            parser.error("--resume reads the type from the saved session; drop --type")
    if args.overwrite and not args.library:
        parser.error("--overwrite needs --library")


def _read(prompt: str) -> str:
    """One line of the chat input. On a terminal ``input`` (line editing); on a pipe the prompt and
    the line are echoed so a piped transcript reads like a session. ``EOFError`` at the end."""
    if sys.stdin.isatty():
        return input(prompt)
    line = sys.stdin.readline()
    if not line:
        raise EOFError
    line = line.rstrip("\r\n")
    print(f"{prompt}{line}", flush=True)
    return line


def _write(text: str) -> None:
    print(text, flush=True)


def _notice(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def _run(args: argparse.Namespace) -> int:
    """The design chat on stdin and stdout (exit 0, 1 or 130).

    Needs a model (``ModelNotConfiguredError``, exit 1, before the prompt) and, for ``--edit``
    or ``--resume``, an entry the library can open: a refusal is exit 1 with the plain reason,
    before any model call. The library is written only by the chat's ``/save``.
    """
    _check_flags(args)
    roles = role_facts(args)  # before any model call; a bad file is exit 1
    # before the model is resolved (a missing file: OSError, exit 1)
    apply_env_file(args)
    builtins = default_registry()
    registry = user_registry(args.executables, builtins, prog=_PROG) or builtins
    config = build_config(args)
    resolve_model(config.model)
    session = DesignSession(
        roles=roles,
        config=config,
        registry=registry,
        allow_executables=args.allow_executable,
        executables_dir=args.executables,
        library_dir=args.library,
        env_file=args.env_file,
    )
    if args.resume is not None:
        opened = session.resume(args.resume)
    elif args.edit is not None:
        opened = session.load(args.edit, args.type)
    else:
        opened = session.start(artifact_type=args.type)
    if opened.kind is ReplyKind.REFUSED:
        raise MetaBuilderError(opened.text)  # main prints it as one error line, exit 1
    return run_chat(
        session,
        read=_read,
        write=_write,
        notice=_notice,
        opening=opened.text,
        library=args.library,
        model=config.model if config.model != PLACEHOLDER_MODEL else None,
        overwrite=args.overwrite,
        show_working=sys.stdin.isatty(),
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run ``fsm-llm-design`` and return its exit code (0, 1 or 130).

    A usage error or ``--help`` raises ``SystemExit`` (argparse); a ``MetaBuilderError``,
    ``ModelNotConfiguredError``, ``LibraryError``, an invalid option value or an ``OSError``
    is one stderr line and exit 1, never a traceback. The standard streams are reconfigured
    for the rest of the process so unencodable text is written as escapes.
    """
    return run_cli(_build_parser(), argv, prog=_PROG, errors=BUILDER_CLI_ERRORS)


def main_cli() -> None:
    """Console-script entry point for ``fsm-llm-design``."""
    exit_main(main)


if __name__ == "__main__":
    main_cli()
