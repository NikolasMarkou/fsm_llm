"""The ``fsm-llm-validate`` console script: ``main`` (the run) and ``main_cli`` (argparse)."""

from __future__ import annotations

import json

from fsm_llm.constants import CLI_EXIT_FAILURE, CLI_EXIT_OK
from fsm_llm.core.definitions.schema import EXECUTABLE_SCHEMA_ID
from fsm_llm.logging import enable_library_logging, logger, setup_cli_logging

from .result import FSMValidationResult
from .validator import validate_fsm_from_file


def _executable_document(path: str) -> dict | None:
    """The parsed object when the file's header names an executable, else ``None``.

    The route is decided by the ``schema`` header, never by the extension. A file
    that is not readable JSON or not an object takes the FSM path, which keeps its
    own messages.
    """
    try:
        # a byte order mark is accepted, as the registry that loads these files accepts it
        with open(path, encoding="utf-8-sig") as f:
            data = json.load(f)
    except Exception:  # OSError, ValueError, RecursionError, UnicodeDecodeError, ...
        return None
    ours = isinstance(data, dict) and data.get("schema") == EXECUTABLE_SCHEMA_ID
    return data if ours else None


def _validate_executable(data: dict) -> FSMValidationResult:
    """The report of an executable document. No resolver is given, so names are not resolved."""
    # Imported here, never at module top: the executable loader stays out of `sys.modules` for an FSM file.
    from .executable import load_executable

    # No registry here, so a preset's base is one INFO line: never downgrade the error afterwards, skip the base by default or import agents.
    return load_executable(data, base_unavailable=True)[1]


def main(fsm_path):
    # Not redundant: this function is the application, so it opts back in to library logging or the tool prints nothing.
    enable_library_logging()

    executable = _executable_document(fsm_path)
    if executable is not None:
        validation_result = _validate_executable(executable)
    else:
        validation_result = validate_fsm_from_file(fsm_path)

    output = json.dumps(validation_result.as_dict(), indent=2)

    # The report is the primary output and goes to stdout (pipeable); never route it through `logger`, which keeps the diagnostics.
    print(output)
    verdict = "valid" if validation_result.is_valid else "invalid"
    logger.info(f"Validation result: {verdict}")
    return CLI_EXIT_OK if validation_result.is_valid else CLI_EXIT_FAILURE


def main_cli():
    """CLI entry point for fsm-llm-validate."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="Validate an FSM definition file or an executable document"
    )
    parser.add_argument(
        "--fsm",
        "-f",
        required=True,
        help=(
            "Path to an FSM definition JSON file, or to an executable document "
            f'(its header says "schema": "{EXECUTABLE_SCHEMA_ID}"; routed by the header, '
            "never by the extension)"
        ),
    )
    args = parser.parse_args()
    setup_cli_logging("INFO")
    sys.exit(main(fsm_path=args.fsm))
