"""The reasoning CLI, ``python -m fsm_llm.reasoning`` (no console script).

Product output is ``print``, never the logger; library logging is enabled only by
``--verbose``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fsm_llm.cli_support import (
    CLI_EXIT_INTERRUPTED,
    add_env_file,
    apply_env_file,
    escape_unencodable_output,
    report_error,
)
from fsm_llm.context.filtering import redacting_json_default
from fsm_llm.core.definitions import ModelNotConfiguredError
from fsm_llm.engine.executables.directory import load_directory_registry
from fsm_llm.logging import logger, setup_cli_logging

from .__version__ import __version__
from .constants import ContextKeys
from .exceptions import ReasoningExecutionError
from .executables import strategy_builtins
from .solving import solve
from .utilities import get_available_reasoning_types

if TYPE_CHECKING:
    from fsm_llm.engine.executables import ExecutableRegistry

# ============================================================================
# CONSTANTS
# ============================================================================

_PROG = "python -m fsm_llm.reasoning"


class OutputFormat:
    """Available output formats."""

    TEXT = "text"
    JSON = "json"
    DETAILED = "detailed"

    @classmethod
    def choices(cls) -> list[str]:
        """Get all available output format choices."""
        return [cls.TEXT, cls.JSON, cls.DETAILED]


class CLIDefaults:
    """CLI-specific default values."""

    OUTPUT_FORMAT = OutputFormat.TEXT
    MAX_TRACE_STEPS_DISPLAY = 10
    SEPARATOR_LENGTH = 60
    SECTION_SEPARATOR = "=" * SEPARATOR_LENGTH
    SUBSECTION_SEPARATOR = "-" * SEPARATOR_LENGTH


# ============================================================================
# ARGUMENT PARSING
# ============================================================================


def setup_argument_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description=f"FSM-LLM Reasoning Engine v{__version__}",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s "What is 2 + 2?"
  %(prog)s "Design a recommendation system" --type analytical
  %(prog)s "Explain why the sky is blue" --context '{"audience": "child"}'
  %(prog)s --list-types
  %(prog)s "Solve this logic puzzle" --output detailed --save results.json
  %(prog)s "Plan a launch" --executables my_strategies --type my_strategy

Run --list-types for the available reasoning types (with --executables DIR it also lists
the strategies found in DIR).
        """,
    )

    parser.add_argument(
        "problem",
        nargs="?",
        help="Problem statement to solve (use quotes if it contains spaces)",
    )

    reasoning_group = parser.add_argument_group("reasoning options")
    reasoning_group.add_argument(
        "--type",
        "-t",
        metavar="TYPE",
        help="Force a specific reasoning type, by name (see --list-types for options)",
    )
    reasoning_group.add_argument(
        "--executables",
        type=Path,
        metavar="DIR",
        help="Directory of strategy documents (*.json) to choose from beside the "
        "built-in strategies",
    )
    reasoning_group.add_argument(
        "--context",
        "-c",
        type=str,
        metavar="JSON",
        help='Initial context as JSON string (e.g., \'{"key": "value"}\')',
    )

    model_group = parser.add_argument_group("model options")
    model_group.add_argument(
        "--model",
        "-m",
        default=None,
        metavar="MODEL",
        help="LLM model to use (default: env LLM_MODEL; there is no built-in model)",
    )
    add_env_file(parser)

    output_group = parser.add_argument_group("output options")
    output_group.add_argument(
        "--output",
        "-o",
        choices=OutputFormat.choices(),
        default=CLIDefaults.OUTPUT_FORMAT,
        metavar="FORMAT",
        help=f"Output format: {', '.join(OutputFormat.choices())} (default: {CLIDefaults.OUTPUT_FORMAT})",
    )
    output_group.add_argument(
        "--save",
        "-s",
        type=Path,
        metavar="FILE",
        help="Save results to file (format auto-detected from extension)",
    )
    output_group.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose logging and detailed output",
    )
    output_group.add_argument(
        "--quiet",
        "-q",
        action="store_true",
        help="Minimal output (solution only, no formatting)",
    )

    info_group = parser.add_argument_group("information")
    info_group.add_argument(
        "--list-types",
        action="store_true",
        help="List all available reasoning types with descriptions",
    )
    info_group.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )

    return parser


def validate_arguments(args: argparse.Namespace) -> None:
    """Raise ``argparse.ArgumentError`` for ``--quiet`` with ``--verbose``; warn
    about an unusual ``--save`` extension."""
    if args.quiet and args.verbose:
        raise argparse.ArgumentError(
            None, "--quiet and --verbose are mutually exclusive"
        )

    if args.save:
        valid_extensions = {".json", ".txt", ".md"}
        if args.save.suffix.lower() not in valid_extensions:
            logger.warning(
                f"Unusual file extension '{args.save.suffix}'. "
                f"Recommended: {', '.join(valid_extensions)}"
            )


# ============================================================================
# INPUT/OUTPUT HANDLING
# ============================================================================


def parse_context_json(context_str: str | None) -> dict[str, Any]:
    """The ``--context`` JSON object as a dict (``{}`` when not given).

    Text that is not a JSON object is one error line and ``SystemExit(1)``.
    """
    if not context_str:
        return {}

    try:
        context = json.loads(context_str)
        if not isinstance(context, dict):
            report_error(
                _PROG, "error: context must be a JSON object, not an array or a value"
            )
            sys.exit(1)
        return context
    except json.JSONDecodeError as e:
        report_error(
            _PROG,
            f"error: invalid JSON context: {e} "
            '(example: \'{"key": "value", "number": 42}\')',
        )
        sys.exit(1)


def format_solution_output(
    solution: str, trace_info: dict[str, Any], output_format: str, quiet: bool
) -> str:
    """The solution in *output_format* (an ``OutputFormat`` value); with *quiet*
    the bare solution, whatever the format."""
    if quiet:
        return solution.strip()

    if output_format == OutputFormat.JSON:
        return _format_json_output(solution, trace_info)
    elif output_format == OutputFormat.DETAILED:
        return _format_detailed_output(solution, trace_info)
    else:  # text format
        return _format_text_output(solution, trace_info)


def _format_json_output(solution: str, trace_info: dict[str, Any]) -> str:
    """Format output as JSON."""
    trace = trace_info.get("reasoning_trace", {})

    output_data = {
        "solution": solution,
        "metadata": {
            "confidence": trace.get("final_confidence", "unknown"),
            "total_steps": trace.get("total_steps", 0),
            "reasoning_types_used": trace.get("reasoning_types_used", []),
            "execution_time_seconds": trace.get("execution_time_seconds", "unknown"),
        },
        "summary": trace_info.get("summary", "No summary available"),
    }

    return json.dumps(
        output_data, indent=2, ensure_ascii=False, default=redacting_json_default
    )


def _format_detailed_output(solution: str, trace_info: dict[str, Any]) -> str:
    """Format output with detailed reasoning trace."""
    trace = trace_info.get("reasoning_trace", {})
    steps = trace.get("steps", [])

    lines = [
        CLIDefaults.SECTION_SEPARATOR,
        "SOLUTION",
        CLIDefaults.SECTION_SEPARATOR,
        solution,
        "",
        CLIDefaults.SECTION_SEPARATOR,
        "REASONING DETAILS",
        CLIDefaults.SECTION_SEPARATOR,
        trace_info.get("summary", "No summary available"),
        "",
        "Reasoning Trace:",
    ]

    for i, step in enumerate(steps[: CLIDefaults.MAX_TRACE_STEPS_DISPLAY], 1):
        lines.append(f"  {i:2d}. {step}")

    remaining_steps = len(steps) - CLIDefaults.MAX_TRACE_STEPS_DISPLAY
    if remaining_steps > 0:
        lines.append(f"  ... ({remaining_steps} more steps)")

    return "\n".join(lines)


def _format_text_output(solution: str, trace_info: dict[str, Any]) -> str:
    """Format output as simple text."""
    return "\n".join(
        [
            f"Solution: {solution}",
            "",
            trace_info.get("summary", "No summary available"),
        ]
    )


def save_results_to_file(
    save_path: Path,
    problem: str,
    solution: str,
    trace_info: dict[str, Any],
    output_format: str,
) -> None:
    """Write the results to *save_path* (parents are created): JSON for a
    ``.json`` path or the JSON output format, else text."""
    save_path.parent.mkdir(parents=True, exist_ok=True)

    if save_path.suffix.lower() == ".json" or output_format == OutputFormat.JSON:
        _save_as_json(save_path, problem, solution, trace_info)
    else:
        _save_as_text(save_path, problem, solution, trace_info, output_format)

    logger.info(f"Results saved to: {save_path}")


def _save_as_json(
    save_path: Path, problem: str, solution: str, trace_info: dict[str, Any]
) -> None:
    """Save results as JSON file."""
    data = {
        "problem": problem,
        "solution": solution,
        "trace_info": trace_info,
        "timestamp": trace_info.get("reasoning_trace", {}).get("timestamp", "unknown"),
    }

    with save_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=redacting_json_default)


def _save_as_text(
    save_path: Path,
    problem: str,
    solution: str,
    trace_info: dict[str, Any],
    output_format: str,
) -> None:
    """Save results as text file."""
    with save_path.open("w", encoding="utf-8") as f:
        f.write(f"Problem: {problem}\n")
        f.write(CLIDefaults.SECTION_SEPARATOR + "\n")
        f.write(
            format_solution_output(solution, trace_info, output_format, quiet=False)
        )


# ============================================================================
# INFORMATION COMMANDS
# ============================================================================


def display_available_reasoning_types(
    reasoning_types: dict[str, str] | None = None,
) -> None:
    """Print all available reasoning types with descriptions to stdout.

    ``reasoning_types`` is the name -> description table to print (``main`` passes the one of
    its registry); ``None`` is the built-ins.
    """
    # Product output: print(), never the logger (the `fsm_llm` disable would
    # drop it when main() is called in-process).
    print("Available Reasoning Types")
    print(CLIDefaults.SECTION_SEPARATOR)

    if reasoning_types is None:
        reasoning_types = get_available_reasoning_types()

    max_name_length = max(len(name) for name in reasoning_types.keys())

    for type_name, description in reasoning_types.items():
        print(f"  {type_name:<{max_name_length}} - {description}")

    print(CLIDefaults.SECTION_SEPARATOR)
    print(f"Total: {len(reasoning_types)} reasoning types available")


# ============================================================================
# MAIN EXECUTION LOGIC
# ============================================================================


def solve_problem_with_engine(
    problem: str,
    initial_context: dict[str, Any],
    model: str | None,
    verbose: bool,
    registry: ExecutableRegistry | None = None,
) -> tuple[str, dict[str, Any]]:
    """Solve the problem (``solving.solve``) and return ``(answer, detail)``.

    *model* ``None`` reads env ``LLM_MODEL``; *registry* ``None`` is the
    built-ins. Raises when the solve fails or returns no answer.
    """
    # Any failure propagates: main() reports it as the one error line, never the
    # logger (its record carries a timestamp).
    if verbose:
        logger.info(f"Starting problem solving process (model: {model})")
        logger.info(CLIDefaults.SUBSECTION_SEPARATOR)

    result = solve(
        problem, model=model, registry=registry, initial_context=initial_context
    )
    if result.answer is None:
        why = result.detail.get("message") or result.status.value
        raise ReasoningExecutionError(f"Reasoning did not finish: {why}")

    if verbose:
        logger.info(CLIDefaults.SUBSECTION_SEPARATOR)
        logger.info("Problem solving completed successfully")

    return result.answer, result.detail


def load_registry(directory: Path | None) -> ExecutableRegistry | None:
    """The registry of ``--executables DIR``, or ``None`` when the option is not given.

    The built-ins plus the ``*.json`` strategy documents of *directory*
    (``engine.executables.directory.load_directory_registry``; a missing directory is a
    ``FileNotFoundError``). A built-in id in a file is refused, never replaced.
    """
    if directory is None:
        return None
    return load_directory_registry(directory, strategy_builtins(), prog=_PROG)


def main() -> int:
    """The CLI entry point: returns the exit code (0 ok, 1 failure, 130 Ctrl-C).

    A failure is one ``error:`` line on stderr, with a traceback only under
    ``--verbose``.
    """
    # An unencodable character is written as \uXXXX, never ends a finished solve.
    escape_unencodable_output()
    verbose = False  # argparse accepts a prefix (--verb): read the parsed flag
    try:
        parser = setup_argument_parser()
        args = parser.parse_args()
        verbose = args.verbose

        validate_arguments(args)
        apply_env_file(args)  # before the model is resolved

        if args.verbose:
            # Enable library logging only here, on --verbose; never unconditionally or in solve_problem_with_engine (the CLI stays quiet otherwise).
            setup_cli_logging("INFO")

        # The strategies of --executables are read first: --type and --list-types follow the
        # registry (the built-ins when there is none)
        registry = load_registry(args.executables)
        types = get_available_reasoning_types(registry=registry)
        if args.type is not None and args.type not in types:
            parser.error(
                f"argument --type/-t: invalid choice: {args.type!r} "
                f"(choose from {', '.join(repr(name) for name in types)})"
            )

        if args.list_types:
            display_available_reasoning_types(types)
            return 0

        if not args.problem:
            parser.error("Problem statement is required (use --help for examples)")

        initial_context = parse_context_json(args.context)

        if args.type:
            initial_context[ContextKeys.PREFERRED_REASONING_TYPE] = args.type

        solution, trace_info = solve_problem_with_engine(
            args.problem, initial_context, args.model, args.verbose, registry
        )

        output = format_solution_output(solution, trace_info, args.output, args.quiet)

        print(output)

        if args.save:
            save_results_to_file(
                args.save, args.problem, solution, trace_info, args.output
            )

        return 0

    except KeyboardInterrupt:
        report_error(_PROG, "interrupted by user")
        return CLI_EXIT_INTERRUPTED

    except argparse.ArgumentError as e:
        report_error(_PROG, f"error: {e}")
        return 1

    except (ModelNotConfiguredError, FileNotFoundError) as e:
        # A configuration failure (no model, a missing --env-file), not a
        # crash: one stderr line, no traceback.
        report_error(_PROG, f"error: {e}")
        return 1

    except Exception as e:
        if verbose:
            report_error(_PROG, f"error: {e}")
            import traceback

            traceback.print_exc()
        else:  # one line, the hint inside it
            report_error(
                _PROG, f"error: {e} (use --verbose for detailed error information)"
            )
        return 1


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    sys.exit(main())
