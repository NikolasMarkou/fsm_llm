"""``fsm-llm-run``: run one executable (a workflow, an agent preset, a strategy) by id.

Usage:
    fsm-llm-run ID [--library DIR] [--input KEY=VALUE ...] [--json] [--model M] [--max-seconds N]
    fsm-llm-run --list --library DIR

The executables are the built-ins (patterns, presets, strategies) plus the documents of
``DIR/executables`` (``core.executable_library``: what ``fsm-llm-meta --library DIR`` saves), loaded as
operator input beside the built-ins, which they never replace. ``ID`` is matched exactly, else in any
case (the registry refuses two ids that differ only in case). An FSM of ``DIR/fsms`` is not an
executable: ``fsm-llm --library DIR --name ID`` chats with it.

Each ``--input KEY=VALUE`` is DATA, text only: it fills a declared input or a placeholder of a
``contract.input_templates`` entry (the one rendering path of ``Executable.run``) and is never
instruction text, a variable or an engine key. The run is ``registry.get(ID).run(inputs, context=
RunContext(llm_interface, registry, max_seconds))``: the model is ``--model``, else ``LLM_MODEL``, else
``ModelNotConfiguredError`` (no built-in model), and the budget ``--max-seconds`` defaults to 900 s (a
three-strategy workflow took 260 to 330 s on a 9b and 881 to over 960 s on a 27b: D-043 of
plan 276ef57a). The budget is read between steps, so a step in flight finishes first.

Output: the status line, the declared outputs and the answer on stdout; with ``--json`` stdout is
exactly one JSON object (``id``, ``kind``, ``model``, ``seconds``, then the ``RunResult`` fields) and
the prose goes to stderr. ``--list`` prints a JSON array of ``{name, kind, valid, mtime,
description}`` of the library (nothing is created and no model is needed).

Exit codes: 0 when the run ended ``ok``; 1 for any other status, an unknown id, a refused input or
any failure; 2 for a usage error; 130 on Ctrl-C.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

# Importing these registers what a registry lists: the agent patterns and the reasoning strategies
# (sources) and the ``workflow`` kind. Without them the registry is empty or cannot load a workflow.
import fsm_llm.workflows.executable  # noqa: F401
from fsm_llm.agents.meta_builders.executables import bases_lookup, default_registry
from fsm_llm.cli_support import (
    add_env_file,
    apply_env_file,
    exit_main,
    positive_seconds,
    run_cli,
)
from fsm_llm.constants import CLI_EXIT_FAILURE, CLI_EXIT_OK
from fsm_llm.core.definitions import ModelNotConfiguredError
from fsm_llm.core.definitions.executable import ExecutableError
from fsm_llm.core.executable_library import executables_dir, list_executables
from fsm_llm.core.fsm_library import LibraryError, fsm_path
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.engine.executables.directory import load_directory_registry
from fsm_llm.engine.executables.namespaces import namespace_resolver
from fsm_llm.llm import resolve_model
from fsm_llm.llm.providers.litellm import LiteLLMInterface
from fsm_llm.text import strip_unsafe_text

_PROG = "fsm-llm-run"
# DECISION plan-2026-11-28T175224-276ef57a/D-043
# The default run budget is 900 s, measured: one strategy step takes 110 to 130 s on a 9b that nothing
# else uses and a three-strategy workflow 330 s, so the 600 s of the first plan text would stop a healthy
# run as `aborted/budget_spent` (a built workflow did so at 420 s on a shared server). The budget is read
# between steps. Do NOT lower it to look strict and do NOT make it unbounded (a run is always bounded);
# a 27b workflow of several strategies needs `--max-seconds` raised by the user.
DEFAULT_MAX_SECONDS = 900.0


def _input(text: str) -> tuple[str, str]:
    """argparse ``type`` of ``--input``: ``KEY=VALUE`` split at the FIRST ``=`` (the value may hold more)."""
    key, sep, value = text.partition("=")
    if not sep or not key.strip():
        raise argparse.ArgumentTypeError(f"{text!r} is not KEY=VALUE")
    return key.strip(), value


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=_PROG,
        description="Run a workflow, an agent preset or a strategy by id: a built-in one, or "
        "one saved in a library by fsm-llm-meta --library",
    )
    parser.add_argument("id", nargs="?", metavar="ID", help="the executable to run")
    parser.add_argument(
        "--library",
        type=Path,
        metavar="DIR",
        help="also load the documents of DIR/executables (nothing is created there)",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="with --library: print its executables (name, kind, valid, description) as JSON",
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
        default=DEFAULT_MAX_SECONDS,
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
    if args.list:
        if args.id or args.input:
            parser.error("--list takes no ID and no --input")
        if args.library is None:
            parser.error("--list needs --library DIR")
    elif not args.id:
        parser.error("an ID is required (or --list --library DIR)")
    inputs: dict[str, str] = {}
    for key, value in args.input:
        if key in inputs:
            parser.error(f"--input {key} is given twice")
        inputs[key] = value
    return inputs


def _registry(library: Path | None) -> ExecutableRegistry:
    """The built-in executables, plus ``<library>/executables`` when that directory exists.

    Contract: a ``library`` that is not a directory is ``FileNotFoundError`` and a symlinked
    ``executables`` is ``LibraryError`` (both one stderr line); a missing ``executables`` adds
    nothing and is not created; each refused file is one stderr warning and a built-in id is never
    replaced (``load_directory_registry``).
    """
    builtins = default_registry()
    if library is None:
        return builtins
    if not library.is_dir():
        raise FileNotFoundError(f"--library {library}: not an existing directory")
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


def _report(executable: Any, result: Any, model: str, seconds: float) -> dict[str, Any]:
    """The ``--json`` object: the run's identity, then the ``RunResult`` fields."""
    return {
        "id": executable.id,
        "kind": executable.kind,
        "model": model,
        "seconds": round(seconds, 1),
        **result.model_dump(mode="json"),
    }


def _show(report: dict[str, Any]) -> str:
    """The prose of a report: a status line, the declared outputs, the answer (control-stripped)."""
    reason = f" ({report['reason']})" if report["reason"] else ""
    lines = [
        f"{report['id']} ({report['kind']}): {report['status']}{reason} "
        f"in {report['seconds']} s with {report['model']}"
    ]
    lines += [f"{key}: {value}" for key, value in report["outputs"].items()]
    if report["answer"]:
        lines += ["", report["answer"]]
    return strip_unsafe_text("\n".join(lines), multiline=True)


def _run(args: argparse.Namespace) -> int:
    inputs = _check_flags(args)
    # before the model is resolved (a missing file: OSError, exit 1)
    apply_env_file(args)
    registry = _registry(args.library)
    if args.list:
        rows = list_executables(
            args.library, bases=bases_lookup(registry), resolver=namespace_resolver()
        )
        print(json.dumps(rows))
        return CLI_EXIT_OK
    model = resolve_model(args.model)
    executable = _lookup(registry, args.id, args.library)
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
    report = _report(executable, result, model, time.monotonic() - started)
    if args.json:
        print(json.dumps(report, default=str))
        print(_show(report), file=sys.stderr)
    else:
        print(_show(report))
    return CLI_EXIT_OK if result.success else CLI_EXIT_FAILURE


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
