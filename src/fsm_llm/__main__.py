#!/usr/bin/env python3
"""
Command-line entry-point for the **FSM-LLM** framework.

This module exposes a *single* public function - :pyfunc:`main_cli` - which
implements a thin wrapper around the three high-level workflows offered by the
package:

* **run** - interactively execute an FSM-driven conversation
* **validate** - perform static analysis on an FSM definition
* **visualize** - produce an ASCII diagram of an FSM

All heavy-lifting is delegated to the corresponding ``main`` functions in
:pyfile:`runner.py`, :pyfile:`core/verify/cli.py`, and :pyfile:`core/visualize/cli.py`.  That
keeps this file small while still allowing users to
invoke the framework with the canonical

------------------------------------------------------------------------------
CLI synopsis
------------

.. code-block:: text

   usage: python -m fsm_llm [-h]
                            [--mode {run,validate,visualize}]
                            (--fsm FILE | --library DIR (--list | --name NAME))
                            [--executables DIR]
                            [--style {full,compact,minimal}]
                            [--history-size N] [--message-length L]
                            [--model NAME] [--env-file PATH]
                            [--version]

Positional / required arguments
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``--fsm, -f``
    Path to a *JSON* file containing a Finite-State-Machine definition
    (see :pyfile:`core/definitions/` for the concrete schema).

Optional switches
^^^^^^^^^^^^^^^^^

``--library DIR`` with ``--list`` or ``--name NAME``
    Use a library of named FSMs (``DIR/fsms/<name>.json``, ``fsm_llm.core.fsm_library``)
    instead of ``--fsm``: ``--list`` prints a JSON array of ``{name, states, valid, mtime,
    description}`` on stdout, ``--name`` runs that FSM in the chosen mode. A wrong name, an
    FSM that does not load, or ``--list`` / ``--name`` without ``--library`` is one stderr
    line and exit 1.

``--executables DIR`` *(run only)*
    Where the targets of the FSM's ``call`` states are: the executable documents of DIR,
    beside the built-ins. ``--library DIR`` with ``--name`` gives them too
    (``DIR/executables``). Without either, an FSM with a ``call`` state is refused.

``--mode`` *(default: ``run``)*
    • ``run`` - chat with the FSM using the model and environment settings
    • ``validate`` - lint the FSM and emit a pass/fail report
    • ``visualize`` - render an ASCII diagram to stdout

``--style, -s`` *(visualize only)*
    Rendering style: ``full`` (rich, multi-section), ``compact``, or ``minimal``.

``--model, -m`` *(run only)*
    The model name. Without it the model is the environment variable
    ``LLM_MODEL``; with neither, ``fsm-llm`` prints one line on stderr and
    exits 1.

``--env-file`` *(run only)*
    Read this ``.env`` file into the environment first (``fsm_llm.load_env``).
    A variable the process already has is not replaced (a blank one counts
    as unset). No ``.env`` file is read unless you pass this flag.

``--history-size, -n``
    Circular buffer length for conversation memory
    (default: :pydata:`fsm_llm.constants.DEFAULT_MAX_HISTORY_SIZE`).

``--message-length, -l``
    Soft limit on characters retained per message before truncation
    (default: :pydata:`fsm_llm.constants.DEFAULT_MAX_MESSAGE_LENGTH`).


``--version, -v``
    Print the package version and exit.
"""

from __future__ import annotations

import argparse
import json
import sys

from .__version__ import __version__

# --------------------------------------------------------------
# local imports
# --------------------------------------------------------------
from .cli_support import add_env_file
from .constants import (
    CLI_EXIT_FAILURE,
    CLI_EXIT_INTERRUPTED,
    CLI_EXIT_OK,
    DEFAULT_MAX_HISTORY_SIZE,
    DEFAULT_MAX_MESSAGE_LENGTH,
)
from .core.definitions import ModelNotConfiguredError

# --------------------------------------------------------------


def _use_library(parser: argparse.ArgumentParser, args: argparse.Namespace):
    """Serve ``--library``: print the list and return an exit code, or set ``args.fsm`` to the
    named file and return ``None`` so the chosen mode runs on it. A combination that makes no
    sense is a usage error (exit 2); a missing ``--library``, a wrong name or an FSM that does
    not load is one ``Error:`` line on stderr and exit 1."""
    from .core.fsm_library import LibraryError, fsm_path, list_fsms, load_fsm
    from .core.verify.check import check_fsm

    if args.fsm and (args.list or args.name):
        parser.error("--fsm cannot be combined with --list or --name")
    if args.list and args.name:
        parser.error("--list cannot be combined with --name")
    if args.library and not (args.list or args.name):
        parser.error("--library needs --list or --name NAME")
    if not args.library:
        print("Error: --list and --name need --library DIR", file=sys.stderr)
        return CLI_EXIT_FAILURE
    try:
        if args.list:
            print(json.dumps(list_fsms(args.library)))
            return CLI_EXIT_OK
        if bad := check_fsm(load_fsm(args.library, args.name)).load_errors:
            raise LibraryError(
                f"the FSM {args.name!r} does not load: {' '.join(bad[0].split())[:200]}",
                code="invalid",
            )
        args.fsm = str(fsm_path(args.library, args.name))
    except LibraryError as e:
        print(f"Error: {e}", file=sys.stderr)
        return CLI_EXIT_FAILURE
    return None


def main_cli():
    """Entry point for the CLI."""
    from .core.verify.cli import main as main_validator
    from .core.visualize import ASCII_STYLES
    from .core.visualize.cli import main as main_visualizer
    from .logging import setup_cli_logging
    from .runner import main as main_runner

    parser = argparse.ArgumentParser(
        description=f"Run / Evaluate / Visualize an FSM-based conversations v{__version__}"
    )
    parser.add_argument(
        "--mode",
        choices=["run", "validate", "visualize"],
        default="run",
        help="Mode in which to run the program: 'run', 'validate', or 'visualize' (default: 'run')",
    )
    parser.add_argument(
        "--fsm", "-f", type=str, help="Path to FSM definition JSON file"
    )
    parser.add_argument(
        "--library", type=str, help="Directory of a library of named FSMs"
    )
    parser.add_argument(
        "--list", action="store_true", help="With --library: print its FSMs as JSON"
    )
    parser.add_argument("--name", type=str, help="With --library: the FSM to use")
    parser.add_argument(
        "--executables",
        type=str,
        metavar="DIR",
        help="Directory of executable documents the FSM's call states may run",
    )
    parser.add_argument(
        "--style",
        "-s",
        default="full",
        choices=ASCII_STYLES,
        help="Visualization style (default: full)",
    )

    parser.add_argument(
        "--history-size",
        "-n",
        type=int,
        default=DEFAULT_MAX_HISTORY_SIZE,
        help=f"Exchanges stored per conversation; the last N messages are shown to the model (default: {DEFAULT_MAX_HISTORY_SIZE})",
    )
    parser.add_argument(
        "--message-length",
        "-l",
        type=int,
        default=DEFAULT_MAX_MESSAGE_LENGTH,
        help=f"Maximum length of messages in characters (default: {DEFAULT_MAX_MESSAGE_LENGTH})",
    )
    parser.add_argument(
        "--model",
        "-m",
        type=str,
        default=None,
        help="Model name for --mode run (default: env LLM_MODEL; there is no built-in model)",
    )
    add_env_file(parser)  # read only for --mode run
    parser.add_argument(
        "--version", "-v", action="version", version=f"fsm_llm v{__version__}"
    )
    args = parser.parse_args()

    if args.library or args.list or args.name:
        code = _use_library(parser, args)
        if code is not None:
            return code
    if not args.fsm:
        parser.error("the following arguments are required: --fsm/-f")

    # Run with the provided parameters. Ctrl-C anywhere (model load, first
    # turn, ...) exits with the shell's SIGINT code, not a traceback (C8).
    try:
        if args.mode == "run":
            return main_runner(
                fsm_path=args.fsm,
                max_history_size=args.history_size,
                max_message_length=args.message_length,
                model=args.model,
                env_file=args.env_file,
                executables=args.executables,
                library=args.library,
            )
        elif args.mode == "validate":
            setup_cli_logging("INFO")
            return main_validator(fsm_path=args.fsm)
        elif args.mode == "visualize":
            setup_cli_logging("INFO")
            return main_visualizer(fsm_path=args.fsm, style=args.style)
        else:
            raise ValueError(f"Invalid mode {args.mode}")
    except (ModelNotConfiguredError, FileNotFoundError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return CLI_EXIT_FAILURE
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        return CLI_EXIT_INTERRUPTED


# --------------------------------------------------------------

if __name__ == "__main__":
    sys.exit(main_cli())

# --------------------------------------------------------------
