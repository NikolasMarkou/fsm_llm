"""
CLI entry point for the meta-builder agent (``fsm-llm-meta``).

Usage:
    fsm-llm-meta --request "a bot that books a doctor visit" --type fsm --json \\
        --library ./library --name appointment
    fsm-llm-meta                                     # answer its questions on stdin

One build per run. Nothing is saved unasked: a build writes only with
``--library DIR --name N`` or ``--output``. With ``--json`` stdout holds exactly one JSON
object and the prose goes to stderr; an error prints no object.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from fsm_llm.cli_support import (
    add_env_file,
    apply_env_file,
    exit_main,
    report_error,
    run_cli,
)
from fsm_llm.constants import CLI_EXIT_FAILURE, CLI_EXIT_OK
from fsm_llm.core.executable_library import (
    executable_path,
    refuse_reserved,
    save_executable,
)
from fsm_llm.core.fsm_library import LibraryError, fsm_path, save_fsm
from fsm_llm.engine.executables import default_registry
from fsm_llm.llm import PLACEHOLDER_MODEL
from fsm_llm.meta.constants import META_NOTES

from .builder import MetaBuilderAgent
from .builders.executables import save_policy
from .cli_support import (
    BUILDER_CLI_ERRORS,
    add_builder_flags,
    build_config,
    role_facts,
    user_registry,
)
from .definitions import ArtifactType, MetaBuilderResult
from .exceptions import MetaBuilderError
from .output import build_report, format_summary, save_artifact, strict_failed

if TYPE_CHECKING:
    from fsm_llm.engine.executables import ExecutableRegistry

_PROG = "fsm-llm-meta"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=_PROG,
        description="Build an FSM, a workflow or an agent preset, checked by the real "
        "validators, interactively or from one --request",
        epilog="One build per run. To keep changing a build after the first one, use the "
        "design chat: the command fsm-llm-design of the distribution llm-fsm-design.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_builder_flags(parser)
    parser.add_argument(
        "--request",
        metavar="TEXT",
        help="build once from this text, no prompts and no terminal needed ('-' reads stdin)",
    )
    parser.add_argument(
        "--type",
        choices=[t.value for t in ArtifactType],
        help="with --request: the artifact type, fsm when not given (nothing chooses it "
        "for you)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="print one JSON object on stdout and all prose on stderr",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Output file path for the artifact JSON",
    )
    parser.add_argument(
        "--library",
        metavar="DIR",
        help="save a valid build into this library as --name: an FSM (run it with "
        "fsm-llm --library DIR --name NAME) or a workflow or agent (run it with "
        "fsm-llm-run NAME --library DIR; a workflow may name your own documents only "
        "when --executables points at DIR/executables)",
    )
    parser.add_argument("--name", help="with --library: the name of the saved artifact")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="with --library: replace an artifact of that name (default: refuse)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="exit 1 on any warning of the build (the verifier's or the check's, the role "
        "warnings unused-role, role-side-effect-unapproved and role-taint included), save "
        "nothing and show them in --json (one shot: to change a build, rerun with a "
        "changed --request)",
    )
    add_env_file(parser)
    parser.set_defaults(func=_run, parser=parser)
    return parser


def _check_flags(args: argparse.Namespace) -> None:
    """Usage errors (exit 2): flags that only make sense together."""
    parser: argparse.ArgumentParser = args.parser
    if args.type and args.request is None:
        parser.error("--type needs --request")
    if bool(args.library) != bool(args.name):
        parser.error("--library and --name go together")
    if args.overwrite and not args.library:
        parser.error("--overwrite needs --library")
    if args.library and args.output:
        parser.error("--library and --output are two ways to save; give one")


def _preflight(args: argparse.Namespace, reserved: list[str]) -> None:
    """Refuse before the first model call what the save would refuse after it.

    ``LibraryError`` for a name the library refuses, an existing name without ``--overwrite``
    or, for a workflow or agent, the id of a built-in executable (``reserved``).
    """
    if not args.library:
        return
    if args.type in (ArtifactType.WORKFLOW.value, ArtifactType.AGENT.value):
        path = executable_path(args.library, args.name)
        refuse_reserved(path, reserved)
    else:
        path = fsm_path(args.library, args.name)
    if path.exists() and not args.overwrite:
        raise LibraryError(
            f"{args.name!r} already exists in the library (--overwrite replaces it)",
            code="exists",
        )


def _build(args: argparse.Namespace, agent: MetaBuilderAgent) -> MetaBuilderResult:
    """The result of one build: from ``--request`` (``-`` is stdin), else questions and answers on stdin."""
    if args.request is None:
        return agent.run_interactive()
    task = sys.stdin.read() if args.request == "-" else args.request
    if not task.strip():
        raise MetaBuilderError("the request is empty")
    return agent.run(task, artifact_type=args.type)


# A workflow or agent is saved against the registry the build used (built-ins plus `--executables DIR`), never `DIR/executables`; a name equal to a built-in id is always refused.
def _save(
    args: argparse.Namespace,
    result: MetaBuilderResult,
    registry: ExecutableRegistry,
    reserved: list[str],
) -> str | None:
    """Write the artifact where ``--output`` or ``--library`` says; the path, or ``None``.

    Nothing is written for an invalid build or one that fails ``--strict``. A workflow or
    agent goes through ``save_executable`` with ``builders.executables.save_policy``, the one
    construction the design chat's ``LibrarySavePort`` and its draft checker use too. Raises
    ``LibraryError`` when the library refuses.
    """
    if (
        not result.artifact_json
        or not result.is_valid
        or strict_failed(result, strict=args.strict)
    ):
        return None
    if args.library:
        if result.artifact_type == ArtifactType.FSM:
            saved = save_fsm(
                args.library, args.name, result.artifact, overwrite=args.overwrite
            )
            return str(saved.path)
        saved = save_executable(
            args.library,
            args.name,
            result.artifact,
            reserved=reserved,
            overwrite=args.overwrite,
            **save_policy(result.artifact_type.value, registry, args.allow_executable),
        )
        return str(saved.path)
    if args.output:
        return str(save_artifact(result.artifact, args.output))
    return None


def _run(args: argparse.Namespace) -> int:
    """The session and its report: summary and artifact to stdout (with ``--json``: one object
    on stdout and everything else on stderr), problems to stderr."""
    _check_flags(args)
    roles = role_facts(args)  # before any model call; a bad file is exit 1
    apply_env_file(
        args
    )  # before the model is resolved (a missing file: OSError, exit 1)
    # the built-ins, loaded once: the base of `--executables`, the agent's registry and `reserved`
    builtins = default_registry()
    reserved = [e.id for e in builtins.list()]
    _preflight(args, reserved)
    config = build_config(args)
    # a flag that was not given passes no keyword (the agent keeps its defaults), but the registry
    agent_kwargs: dict[str, Any] = {}
    registry = user_registry(args.executables, builtins, prog=_PROG) or builtins
    agent_kwargs["registry"] = registry
    if args.allow_executable:
        agent_kwargs["allow_executables"] = args.allow_executable
    if roles is not None:
        agent_kwargs["roles"] = roles
    agent = MetaBuilderAgent(config=config, **agent_kwargs)
    # --json: whatever the build prints (its prompts included) goes to stderr.
    with (
        contextlib.redirect_stdout(sys.stderr)
        if args.json
        else contextlib.nullcontext()
    ):
        result = _build(args, agent)
    out = sys.stderr if args.json else sys.stdout

    saved_to: str | None = None
    problem: str | None = None
    strict = strict_failed(result, strict=args.strict)
    if not result.artifact and not result.is_valid:
        problem = (
            "the session ended before a build: say 'build it' to build "
            "(or give the whole task with --request TEXT)"
        )
    else:
        try:
            saved_to = _save(args, result, registry, reserved)
        except (LibraryError, OSError, MetaBuilderError) as exc:
            problem = f"the artifact was not saved: {exc}"
    model = config.model if config.model != PLACEHOLDER_MODEL else None

    print("\n" + "=" * 60, file=out)
    print(format_summary(result), file=out)
    print("=" * 60, file=out)
    if args.json:
        report = build_report(
            result, model=model, saved_to=saved_to, strict=args.strict
        )
        print(json.dumps(report))
    elif saved_to:
        print(f"\nArtifact saved to: {saved_to}")
    elif result.artifact_json and result.is_valid:
        print("\nGenerated artifact JSON:")
        print(result.artifact_json)
    if result.is_valid and (note := META_NOTES.get(result.artifact_type.value)):
        print(f"\nNote: the {result.artifact_type.value} is a {note}.", file=out)
    for warning in result.validation_warnings:
        report_error(_PROG, f"warning: {warning}")
    if problem:
        report_error(_PROG, problem)
        return CLI_EXIT_FAILURE
    if not result.is_valid:
        report_error(_PROG, "artifact has validation errors; fix them and try again")
        return CLI_EXIT_FAILURE
    if strict:
        report_error(
            _PROG,
            f"--strict: {len(result.validation_warnings)} warning(s); nothing was saved",
        )
        return CLI_EXIT_FAILURE
    return CLI_EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    """Run ``fsm-llm-meta`` and return its exit code (0, 1 or 130).

    A usage error or ``--help`` raises ``SystemExit`` (argparse); a ``MetaBuilderError``,
    ``ModelNotConfiguredError``, ``LibraryError``, an invalid option value or an ``OSError``
    is one stderr line and exit 1, never a traceback. The standard streams are reconfigured
    for the rest of the process so unencodable text is written as escapes.
    """
    return run_cli(
        _build_parser(),
        argv,
        prog=_PROG,
        errors=BUILDER_CLI_ERRORS,
    )


def main_cli() -> None:
    """Console-script entry point for ``fsm-llm-meta``."""
    exit_main(main)


if __name__ == "__main__":
    main_cli()
