"""``fsm-llm-run``: run one executable (an agent preset, a strategy, a saved document) by id.

Usage:
    fsm-llm-run ID [--library DIR] [--input KEY=VALUE ...] [--json] [--model M] [--env-file PATH]
                   [--max-seconds N] [--event-log DIR]
    fsm-llm-run --list --library DIR
    fsm-llm-run --event-log DIR (--resume HANDLE [--message TEXT]
                                 | --notify HANDLE NOTICE [--payload JSON] [--correlation V]
                                 | --list-waiting | --expire) [--library DIR]

The executables are the built-ins (patterns, presets, strategies) plus the documents of
``DIR/executables`` (``core.executable_library``: what ``fsm-llm-meta --library DIR`` saves), loaded as
operator input beside the built-ins, which they never replace. ``ID`` is matched exactly, else in any
case (the registry refuses two ids that differ only in case). An FSM of ``DIR/fsms`` is not an
executable: ``fsm-llm --library DIR --name ID`` chats with it.

Each ``--input KEY=VALUE`` is DATA, text only: it fills a declared input or a placeholder of a
``contract.input_templates`` entry (the one rendering path of ``Executable.run``) and is never
instruction text, a variable or an engine key. The run is ``registry.get(ID).run(inputs, context=
RunContext(llm_interface, registry, max_seconds))``: the model is ``--model``, else ``LLM_MODEL``, else
``ModelNotConfiguredError`` (no built-in model). The budget ``--max-seconds`` defaults to 900 s
(measurements in ``docs/cli.md``) and is read between steps, so a step in flight finishes first.

Output: the status line, the declared outputs and the answer on stdout; with ``--json`` stdout is
exactly one JSON object (``id``, ``kind``, ``model``, ``seconds``, then the ``RunResult`` fields) and
the prose goes to stderr. ``--list`` prints a JSON array of ``{name, kind, valid, mtime,
description}`` of the library (nothing is created and no model is needed).

Exit codes: 0 when the run ended ``ok``; 1 for any other status, an unknown id, a refused input or
any failure; 2 for a usage error; 130 on Ctrl-C.

With ``--event-log DIR`` the run is hosted by a ``Runner`` over a values event log in DIR, so it can
stop to wait (``running``, exit 0, its handle and reason printed), spawn runs and be continued by a
later invocation: ``--resume`` (one leg, ``--message`` is the user's message), ``--notify`` (one
notice for the run), ``--expire`` (the sweep of spent wait deadlines) and ``--list-waiting`` (a JSON
array, no model needed). Every mode but the list and a first run loads the log as ``Runner.load``
does: open spawned runs continue and owed ``call_done`` notices are delivered. Before it exits the
command waits, up to ``--max-seconds``, for the runs spawned in it.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from fsm_llm.cli_support import (
    add_env_file,
    apply_env_file,
    exit_main,
    positive_seconds,
    run_cli,
)
from fsm_llm.constants import CLI_EXIT_FAILURE, CLI_EXIT_OK, DEFAULT_RUN_MAX_SECONDS
from fsm_llm.context.filtering import redacting_json_default
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import FSMError, LLMResponseError, ModelNotConfiguredError
from fsm_llm.core.definitions.executable import ExecutableError
from fsm_llm.core.executable_library import executables_dir, list_executables
from fsm_llm.core.fsm_library import LibraryError, fsm_path
from fsm_llm.core.results import RunResult
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.executables import ExecutableRegistry, Runner
from fsm_llm.engine.executables.directory import load_directory_registry
from fsm_llm.llm import LLMInterface, resolve_model
from fsm_llm.llm.providers.litellm import LiteLLMInterface

# Importing this registers what a registry lists: the agent patterns and the reasoning strategies
# (sources). Without it the registry is empty.
from fsm_llm.meta.builders.executables import bases_lookup, default_registry
from fsm_llm.runtime import EventLog
from fsm_llm.text import strip_unsafe_text

_PROG = "fsm-llm-run"

#: ``--payload`` not given (``None`` is a payload a caller may write as ``null``).
_NO_PAYLOAD = object()


def _payload(text: str) -> Any:
    """argparse ``type`` of ``--payload``: one JSON value (the text is not echoed)."""
    try:
        return json.loads(text)
    except (ValueError, RecursionError):
        raise argparse.ArgumentTypeError("not valid JSON") from None


def _input(text: str) -> tuple[str, str]:
    """argparse ``type`` of ``--input``: ``KEY=VALUE`` split at the FIRST ``=`` (the value may hold more)."""
    key, sep, value = text.partition("=")
    if not sep or not key.strip():
        raise argparse.ArgumentTypeError(f"{text!r} is not KEY=VALUE")
    return key.strip(), value


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=_PROG,
        description="Run an agent preset, a strategy or a saved document by id: a built-in one, or "
        "one saved in a library by fsm-llm-meta --library",
    )
    parser.add_argument("id", nargs="?", metavar="ID", help="the executable to run")
    parser.add_argument(
        "--library",
        type=Path,
        metavar="DIR",
        help="also load the documents of DIR/executables (nothing is created there)",
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--list",
        action="store_true",
        help="with --library: print its executables (name, kind, valid, description) as JSON",
    )
    modes.add_argument(
        "--resume",
        metavar="HANDLE",
        help="with --event-log: continue the open run HANDLE by one leg",
    )
    modes.add_argument(
        "--notify",
        nargs=2,
        metavar=("HANDLE", "NOTICE"),
        help="with --event-log: give the open run HANDLE the notice NOTICE (and continue it "
        "when its wait takes the notice)",
    )
    modes.add_argument(
        "--list-waiting",
        action="store_true",
        help="with --event-log: print the open runs and what they wait for as JSON (no model)",
    )
    modes.add_argument(
        "--expire",
        action="store_true",
        help="with --event-log: end the waits whose deadline passed and continue those runs",
    )
    parser.add_argument(
        "--event-log",
        type=Path,
        metavar="DIR",
        help="keep the run in an event log in DIR, so it can wait, spawn runs and be continued",
    )
    parser.add_argument(
        "--message",
        metavar="TEXT",
        help="with --resume: the user's message to the run",
    )
    parser.add_argument(
        "--payload",
        type=_payload,
        default=_NO_PAYLOAD,
        metavar="JSON",
        help="with --notify: the payload of the notice, one JSON value",
    )
    parser.add_argument(
        "--correlation",
        metavar="V",
        help="with --notify: the correlation value of the notice",
    )
    parser.add_argument(
        "--input",
        "-i",
        action="append",
        default=[],
        type=_input,
        metavar="KEY=VALUE",
        help="an input of the executable (repeat it); text only, passed as data",
    )
    parser.add_argument(
        "--model",
        "-m",
        default=None,
        help="LLM model to use (default: env LLM_MODEL; there is no built-in model)",
    )
    parser.add_argument(
        "--max-seconds",
        type=positive_seconds,
        default=DEFAULT_RUN_MAX_SECONDS,
        metavar="N",
        help="wall-clock budget of the run, read between steps (default %(default)s)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="print one JSON object on stdout and all prose on stderr",
    )
    add_env_file(parser)
    parser.set_defaults(func=_run, parser=parser)
    return parser


def _check_flags(args: argparse.Namespace) -> dict[str, str]:
    """Usage errors (exit 2) and the ``--input`` pairs as a dict."""
    parser: argparse.ArgumentParser = args.parser
    hosted = {
        "--resume": args.resume is not None,
        "--notify": args.notify is not None,
        "--list-waiting": args.list_waiting,
        "--expire": args.expire,
    }
    mode = next((flag for flag, given in hosted.items() if given), None)
    if args.list:
        if args.id or args.input:
            parser.error("--list takes no ID and no --input")
        if args.library is None:
            parser.error("--list needs --library DIR")
        if args.event_log is not None:
            parser.error(
                "--list takes no --event-log (--list-waiting lists the open runs)"
            )
    elif mode is not None:
        if args.id or args.input:
            parser.error(f"{mode} takes no ID and no --input")
        if args.event_log is None:
            parser.error(f"{mode} needs --event-log DIR")
    elif not args.id:
        parser.error("an ID is required (or --list --library DIR)")
    if args.message is not None and args.resume is None:
        parser.error("--message needs --resume HANDLE")
    if args.notify is None:
        if args.payload is not _NO_PAYLOAD:
            parser.error("--payload needs --notify HANDLE NOTICE")
        if args.correlation is not None:
            parser.error("--correlation needs --notify HANDLE NOTICE")
    inputs: dict[str, str] = {}
    for key, value in args.input:
        if key in inputs:
            parser.error(f"--input {key} is given twice")
        inputs[key] = value
    return inputs


def _registry(library: Path | None, *, must_exist: bool = True) -> ExecutableRegistry:
    """The built-in executables, plus ``<library>/executables`` when that directory exists.

    Contract: a ``library`` that is not a directory is ``FileNotFoundError`` (``--list`` passes
    ``must_exist=False``: an absent library lists nothing, as ``fsm-llm --library DIR --list``
    does) and a symlinked
    ``executables`` is ``LibraryError`` (both one stderr line); a missing ``executables`` adds
    nothing and is not created; each refused file is one stderr warning and a built-in id is never
    replaced (``load_directory_registry``).
    """
    builtins = default_registry()
    if library is None:
        return builtins
    if not library.is_dir():
        if must_exist:
            raise FileNotFoundError(f"--library {library}: not an existing directory")
        return builtins
    folder = executables_dir(library)
    if folder is None:
        return builtins
    return load_directory_registry([folder], builtins.list(), prog=_PROG)


def _lookup(registry: ExecutableRegistry, ident: str, library: Path | None) -> Any:
    """The executable named ``ident``: exact, else the one that differs only in case.

    Raises ``ExecutableError`` naming what to run instead when ``ident`` is an FSM of the library.
    """
    ids = {e.id.casefold(): e.id for e in registry.list()}
    found = ident if ident in ids.values() else ids.get(ident.casefold())
    if found is not None:
        return registry.get(found)
    try:
        is_fsm = library is not None and fsm_path(library, ident).is_file()
    except LibraryError:
        is_fsm = False
    if is_fsm:
        raise ExecutableError(
            f"{ident!r} is an FSM, not an executable: chat with it using "
            f"fsm-llm --library {library} --name {ident}"
        )
    raise ExecutableError(
        f"no executable {ident!r} (fsm-llm-run --list --library DIR shows a library's; "
        "the built-in ids are those of the agent patterns and reasoning.*)"
    )


def _report(
    ident: str, kind: str, result: Any, model: str | None, seconds: float
) -> dict[str, Any]:
    """The ``--json`` object: the run's identity, then the ``RunResult`` fields."""
    return {
        "id": ident,
        "kind": kind,
        "model": model,
        "seconds": round(seconds, 1),
        **result.model_dump(mode="json"),
    }


def _show(report: dict[str, Any], *, hosted: bool = False) -> str:
    """The prose of a report: a status line, the declared outputs, the answer (control-stripped).

    *hosted* adds the handle of a run that is still open and the notice names it waits for.
    """
    reason = f" ({report['reason']})" if report["reason"] else ""
    lines = [
        f"{report['id']} ({report['kind']}): {report['status']}{reason} "
        f"in {report['seconds']} s with {report['model']}"
    ]
    if hosted and report["handle"] and report["status"] != Status.OK.value:
        lines.append(f"handle: {report['handle']}")
    if hosted and report.get("waiting_for"):
        lines.append(f"waiting for: {', '.join(report['waiting_for'])}")
    lines += [f"{key}: {value}" for key, value in report["outputs"].items()]
    if report["answer"]:
        lines += ["", report["answer"]]
    return strip_unsafe_text("\n".join(lines), multiline=True)


def _run(args: argparse.Namespace) -> int:
    inputs = _check_flags(args)
    # before the model is resolved (a missing file: OSError, exit 1)
    apply_env_file(args)
    registry = _registry(args.library, must_exist=not args.list)
    if args.list:
        rows = list_executables(args.library, bases=bases_lookup(registry))
        print(json.dumps(rows))
        return CLI_EXIT_OK
    if args.event_log is not None:
        return _hosted(args, registry, inputs)
    executable = _lookup(
        registry, args.id, args.library
    )  # an unknown id needs no model
    model = resolve_model(args.model)
    context = RunContext(
        llm_interface=LiteLLMInterface(model=model),
        registry=registry,
        max_seconds=args.max_seconds,
    )
    started = time.monotonic()
    try:
        result = executable.run(inputs, context=context)
    except ValueError as exc:  # a refused input: before any model call, names only
        raise ExecutableError(f"{executable.id!r}: {exc}") from exc
    report = _report(
        executable.id, executable.kind, result, model, time.monotonic() - started
    )
    _emit(args, report)
    return CLI_EXIT_OK if result.success else CLI_EXIT_FAILURE


def _emit(
    args: argparse.Namespace, report: dict[str, Any], *, hosted: bool = False
) -> None:
    """Print one report: prose on stdout, or with ``--json`` the object there and prose on stderr."""
    prose = _show(report, hosted=hosted)
    if args.json:
        print(json.dumps(report, default=redacting_json_default))
        print(prose, file=sys.stderr)
    else:
        print(prose)


class _NoModel(LLMInterface):
    """The interface of ``--list-waiting``: listing opens each run and calls no model."""

    def generate_response(self, request: Any) -> Any:
        raise LLMResponseError("fsm-llm-run --list-waiting makes no model call")


def _hosted(
    args: argparse.Namespace, registry: ExecutableRegistry, inputs: dict[str, str]
) -> int:
    """Every mode with ``--event-log``: one ``Runner`` over the log for the life of the command.

    Contract: only a first run creates the directory; an ``FSMError`` or ``ValueError`` of the
    Runner is one ``ExecutableError`` line; the Runner and the log are closed on every path.
    """
    root: Path = args.event_log
    if not root.is_dir() and (not args.id or root.exists()):
        raise FileNotFoundError(f"--event-log {root}: not an existing directory")
    executable = _lookup(registry, args.id, args.library) if args.id else None
    model: str | None = None
    llm: LLMInterface = _NoModel()
    if not args.list_waiting:
        model = resolve_model(args.model)
        llm = LiteLLMInterface(model=model)
    log = EventLog(root)
    runner = Runner(
        registry,
        context=RunContext(
            llm_interface=llm,
            event_log=log,
            registry=registry,
            max_seconds=args.max_seconds,
        ),
    )
    try:
        if executable is not None:
            return _host_start(args, runner, executable, inputs, model)
        if args.list_waiting:
            return _host_list(runner)
        loaded = runner.load()
        _drain(args, runner)
        if args.expire:
            return _host_expire(args, runner, loaded)
        return _host_leg(args, registry, runner, loaded, model)
    except ExecutableError:
        raise
    except FSMError as exc:
        raise ExecutableError(str(exc)) from exc
    finally:
        runner.close()
        log.close()


def _drain(args: argparse.Namespace, runner: Runner) -> None:
    """Let the runs spawned here finish: ``close`` would cancel them."""
    if not runner.drain(args.max_seconds):
        print(
            f"{_PROG}: spawned runs are still going after {args.max_seconds:g} s; they stay "
            "open in the log and continue with the next --resume, --notify or --expire",
            file=sys.stderr,
        )


def _finish(
    args: argparse.Namespace,
    runner: Runner,
    ident: str,
    kind: str,
    result: RunResult,
    model: str | None,
    started: float,
) -> int:
    """Report where the run stands once its spawned runs are through: exit 0 for ``ok`` and for
    ``running`` (a suspension is no failure), else 1."""
    handle = result.handle
    if handle is not None:
        _drain(args, runner)
        result = runner.take_result(handle) or result
    report = _report(ident, kind, result, model, time.monotonic() - started)
    report["handle"] = result.handle or handle
    entry = runner.list_waiting().get(report["handle"] or "")
    report["waiting_for"] = _notice_names(entry) if entry else []
    _emit(args, report, hosted=True)
    return _exit_code(result.status)


def _exit_code(status: Status) -> int:
    return CLI_EXIT_OK if status in (Status.OK, Status.RUNNING) else CLI_EXIT_FAILURE


def _notice_names(entry: dict[str, Any]) -> list[str]:
    """The notice names one ``Runner.list_waiting`` entry waits for."""
    notice = entry["notice"]
    if notice is None:
        return []
    return list(notice) if isinstance(notice, list) else [notice]


def _host_start(
    args: argparse.Namespace,
    runner: Runner,
    executable: Any,
    inputs: dict[str, str],
    model: str | None,
) -> int:
    started = time.monotonic()
    try:
        result = runner.start(executable.id, inputs)
    except ValueError as exc:  # a refused input: before any model call, names only
        raise ExecutableError(f"{executable.id!r}: {exc}") from exc
    return _finish(args, runner, executable.id, executable.kind, result, model, started)


def _host_list(runner: Runner) -> int:
    loaded = runner.load(drive=False)
    _warn_unread(loaded)
    rows = [
        {
            "handle": handle,
            "id": entry["target"],
            "reason": entry["reason"].value if entry["reason"] else None,
            "notices": _notice_names(entry),
            "correlation": entry["correlation"],
        }
        for handle, entry in sorted(runner.list_waiting().items())
    ]
    print(json.dumps(rows, default=redacting_json_default))
    return CLI_EXIT_OK


def _warn_unread(loaded: dict[str, list[str]]) -> None:
    for key, why in (
        (
            "failed",
            "could not be opened (is its executable in --library DIR, or held by another process?)",
        ),
        ("lost", "were started from another version of their executable"),
        ("left", "are over the cap of open runs"),
    ):
        if loaded[key]:
            names = ", ".join(sorted(loaded[key]))
            print(f"{_PROG}: warning: open runs that {why}: {names}", file=sys.stderr)


def _host_leg(
    args: argparse.Namespace,
    registry: ExecutableRegistry,
    runner: Runner,
    loaded: dict[str, list[str]],
    model: str | None,
) -> int:
    """``--resume`` or ``--notify`` of one loaded run."""
    handle: str = args.resume if args.notify is None else args.notify[0]
    started = time.monotonic()
    entry = runner.list_waiting().get(handle)
    woke = runner.take_result(handle)  # the load may have delivered it a `call_done`
    if entry is None:
        if woke is not None and args.notify is None:
            _emit(args, _report(handle, "run", woke, model, 0.0), hosted=True)
            return _exit_code(woke.status)
        if handle in loaded["lost"]:
            raise ExecutableError(
                f"run {handle!r} was started from another version of its executable"
            )
        if handle in loaded["failed"]:
            raise ExecutableError(
                f"run {handle!r} could not be opened: is its executable in --library DIR, "
                "or is the run held by another process?"
            )
        raise ExecutableError(
            f"no open run {handle!r} in {args.event_log} (--list-waiting shows them)"
        )
    ident = entry["target"]
    kind = registry.get(ident).kind
    if args.notify is None:
        if entry["reason"] is Reason.AWAITING_APPROVAL:
            # this command has no approver: a leg would refuse the call and move the run on
            raise ExecutableError(
                f"run {handle!r} waits for the approver of the host that started it; "
                f"{_PROG} has no approver and does not resume it"
            )
        result = runner.resume(handle, message=args.message)
    else:
        name = args.notify[1]
        payload = None if args.payload is _NO_PAYLOAD else args.payload
        correlation: str | int | None = args.correlation
        awaited = entry["correlation"]
        if type(awaited) is int and correlation == str(awaited):
            correlation = awaited  # the wait compares with the same type
        try:
            woken = runner.notify(handle, name, payload, correlation=correlation)
        except ValueError as exc:  # a bad notice name or payload: nothing was queued
            raise ExecutableError(f"--notify: {exc}") from exc
        result = woken or RunResult(
            status=Status.RUNNING,
            reason=entry["reason"],
            handle=handle,
            detail={"queued": name},
        )
    return _finish(args, runner, ident, kind, result, model, started)


def _host_expire(
    args: argparse.Namespace, runner: Runner, loaded: dict[str, list[str]]
) -> int:
    """``--expire``: the Runner's sweep; one row per swept run, exit 1 when one failed."""
    _warn_unread(loaded)
    swept = runner.expire()
    _drain(args, runner)
    rows: list[dict[str, Any]] = []
    code = CLI_EXIT_OK
    for handle, outcome in sorted(swept.items()):
        if isinstance(outcome, Exception):
            rows.append({"handle": handle, "error": type(outcome).__name__})
            code = CLI_EXIT_FAILURE
            continue
        result = runner.take_result(handle) or outcome
        rows.append({**result.model_dump(mode="json"), "handle": handle})
        code = max(code, _exit_code(result.status))
    lines = [
        f"{row['handle']}: {row.get('error') or row['status']}"
        + (f" ({row['reason']})" if row.get("reason") else "")
        for row in rows
    ] or ["no wait deadline has passed"]
    prose = strip_unsafe_text("\n".join(lines), multiline=True)
    if args.json:
        print(json.dumps({"expired": rows}, default=redacting_json_default))
        print(prose, file=sys.stderr)
    else:
        print(prose)
    return code


def main(argv: Sequence[str] | None = None) -> int:
    """Run ``fsm-llm-run`` and return its exit code (0, 1 or 130).

    Interface contract: a usage error or ``--help`` raises ``SystemExit`` (argparse, code 2); a
    missing model, an unknown id, a refused input, a library that cannot be read or any ``OSError``
    is one stderr line and exit 1, never a traceback.
    """
    return run_cli(
        _build_parser(),
        argv,
        prog=_PROG,
        errors=(ExecutableError, ModelNotConfiguredError, LibraryError),
    )


def main_cli() -> None:
    """Console-script entry point for ``fsm-llm-run``."""
    exit_main(main)


if __name__ == "__main__":
    main_cli()
