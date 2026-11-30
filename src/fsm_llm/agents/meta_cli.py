"""
CLI entry point for the meta-builder agent.

Usage:
    fsm-llm-meta --model ollama_chat/<name> --output my_fsm.json
    fsm-llm-meta --request "a bot that books a doctor visit" --type fsm --json \\
        --library ./library --name appointment

With ``--library DIR --name N`` a valid FSM is saved as ``DIR/fsms/N.json`` (run it with
``fsm-llm --library DIR --name N``), a valid workflow or agent as ``DIR/executables/N.json`` through
``core.executable_library.save_executable`` (run it with ``fsm-llm-run N --library DIR``).

Exit codes: 0 when the artifact built is valid (and, with ``--library``, was saved); 1 for an
invalid build, a failed save, a session that ended before any build or, with ``--strict``, a build
with any warning (nothing is saved); 2 for a usage error. With ``--json`` stdout holds exactly one JSON
object (``meta_output.build_report``) and the prose goes to stderr; an error prints no object.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from fsm_llm.agents.constants import META_NOTES, MetaDefaults
from fsm_llm.cli_support import (
    add_env_file,
    apply_env_file,
    exit_main,
    report_error,
    run_cli,
)
from fsm_llm.constants import (
    CLI_EXIT_FAILURE,
    CLI_EXIT_OK,
    ENV_LLM_MODEL,
)
from fsm_llm.core.definitions import ModelNotConfiguredError
from fsm_llm.core.executable_library import (
    executable_path,
    refuse_reserved,
    save_executable,
)
from fsm_llm.core.fsm_library import LibraryError, fsm_path, save_fsm
from fsm_llm.engine.executables.namespaces import adapter_problems, namespace_resolver
from fsm_llm.llm import PLACEHOLDER_MODEL

from .definitions import ArtifactType, MetaBuilderConfig, MetaBuilderResult
from .exceptions import MetaBuilderError
from .meta_builder import MetaBuilderAgent
from .meta_builders.executables import (
    agent_bases,
    bases_lookup,
    default_registry,
    workflow_targets,
)
from .meta_output import build_report, format_summary, save_artifact, strict_failed

if TYPE_CHECKING:
    from fsm_llm.engine.executables import ExecutableRegistry

_PROG = "fsm-llm-meta"


def _rounds(text: str) -> int:
    """An integer of 0 or more, else a usage error (exit 2, not the config's pydantic text)."""
    if not text.isdecimal():
        raise argparse.ArgumentTypeError(f"{text!r} is not an integer of 0 or more")
    return int(text)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=_PROG,
        description="Build an FSM, a workflow or an agent preset, checked by the real "
        "validators, interactively or from one --request",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=f"LLM model to use (default: env {ENV_LLM_MODEL}; there is no built-in model)",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Output file path for the artifact JSON",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help=f"LLM temperature (default: {MetaDefaults.TEMPERATURE})",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=None,
        help=f"Maximum conversation turns (default: {MetaDefaults.MAX_TURNS})",
    )
    parser.add_argument(
        "--executables",
        type=Path,
        metavar="DIR",
        help="directory of executable documents (*.json): each is a workflow step target "
        "or an agent base beside the built-in ones when it qualifies (a file named like a "
        "built-in is refused; the files are read as operator input, not as model output)",
    )
    parser.add_argument(
        "--allow-executable",
        action="append",
        default=[],
        metavar="ID",
        help="a workflow step may run only the executables named by this flag (repeat it; "
        "default: every built-in or --executables executable that needs no callables and "
        "takes one text input)",
    )
    parser.add_argument(
        "--request",
        metavar="TEXT",
        help="build once from this text, no prompts and no terminal needed ('-' reads stdin)",
    )
    parser.add_argument(
        "--type",
        choices=[t.value for t in ArtifactType],
        help="with --request: the artifact type, so the builder does not choose",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="print one JSON object on stdout and all prose on stderr",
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
        help="exit 1 on any warning of the build (the verifier's or the check's), save "
        "nothing and show them in --json (one shot: to change a build, rerun with a "
        "changed --request)",
    )
    parser.add_argument(
        "--repair-rounds",
        type=_rounds,
        metavar="N",
        help="extra build calls to fix a faulty FSM "
        f"(default: {MetaDefaults.MAX_REPAIR_ROUNDS}, 0 turns repair off)",
    )
    add_env_file(parser)
    parser.set_defaults(func=_run, parser=parser)
    return parser


def _user_registry(
    directory: Path | None, builtins: ExecutableRegistry
) -> ExecutableRegistry | None:
    """``builtins`` plus the documents of ``--executables DIR`` (none for no directory).

    Contract: ``FileNotFoundError`` for a directory that does not exist (one stderr line, exit 1);
    each refused file is one stderr warning (``load_directory_registry``), but a saved ``workflow``
    document is skipped silently (this process has no workflow adapter and a workflow is never a
    step target, so the documented ``--executables DIR/executables`` chain stays quiet); a built-in
    id is never replaced. The files are workflow step targets and agent bases like the built-ins.
    """
    if directory is None:
        return None
    from fsm_llm.engine.executables.directory import load_directory_registry

    return load_directory_registry(
        directory, builtins.list(), prog=_PROG, skip_kinds=("workflow",)
    )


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

    ``LibraryError`` for a name the library refuses, an existing name without ``--overwrite`` (the
    FSM file for an FSM or a build whose type is not fixed, the executable file for a workflow or
    agent) or the id of a built-in executable, ``reserved`` (a workflow or agent only).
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
    """The result of one build: from ``--request`` (``-`` is stdin), else a chat on stdin."""
    if args.request is None:
        return agent.run_interactive()
    task = sys.stdin.read() if args.request == "-" else args.request
    if not task.strip():
        raise MetaBuilderError("the request is empty")
    return agent.run(task, artifact_type=args.type)


# DECISION plan-2026-11-28T175224-276ef57a/D-054
# A workflow or agent is saved against the registry the BUILD used (the built-ins, plus `--executables
# DIR` when given), never against `DIR/executables`: `fsm-llm-run` loads that directory and this module
# cannot (`agents` may not import `workflows`, so a saved `workflow` document has no adapter here).
# A workflow names your own documents only when `--executables DIR/executables` is given too, which
# is documented. Do NOT attach the library directory to the build registry, do NOT import
# `fsm_llm.workflows` here (not even through importlib), and do NOT narrow `reserved` to the user
# directory: a name equal to a built-in id is refused in any case. `adapter_problems` is the registry's
# own structure check of a kind whose adapter is loaded (D-078): this process does not load the
# `workflow` adapter, so a built workflow is covered by the compile (its steps are written by code
# and a test builds each compiled shape through the real adapter), and `fsm-llm-run --list` judges it.
def _save(
    args: argparse.Namespace,
    result: MetaBuilderResult,
    registry: ExecutableRegistry,
    reserved: list[str],
) -> str | None:
    """Write the artifact where ``--output`` or ``--library`` says; the path, or ``None``.

    A workflow or agent goes through ``save_executable`` (origin ``model``: V1 to V7 and the data-flow
    rule again, against the targets the build was offered). Raises ``LibraryError`` when the library
    refuses.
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
        targets = (
            workflow_targets(registry, args.allow_executable)
            if result.artifact_type == ArtifactType.WORKFLOW
            else agent_bases(registry)
        )
        saved = save_executable(
            args.library,
            args.name,
            result.artifact,
            allow={
                "executables": [t.id for t in targets],
                "callables": [],
                "tools": [],
            },
            bases=bases_lookup(registry),
            resolver=namespace_resolver(),
            reserved=reserved,
            overwrite=args.overwrite,
            adapter=adapter_problems,
        )
        return str(saved.path)
    if args.output:
        return str(save_artifact(result.artifact, args.output))
    return None


def _run(args: argparse.Namespace) -> int:
    """The session and its report: summary and artifact to stdout (with ``--json``: one object
    on stdout and everything else on stderr), problems to stderr."""
    _check_flags(args)
    apply_env_file(
        args
    )  # before the model is resolved (a missing file: OSError, exit 1)
    # the built-ins, loaded once: the base of `--executables`, the agent's registry and `reserved`
    builtins = default_registry()
    reserved = [e.id for e in builtins.list()]
    _preflight(args, reserved)
    config_kwargs: dict = {}
    if args.model:
        config_kwargs["model"] = args.model
    if args.temperature is not None:
        config_kwargs["temperature"] = args.temperature
    if args.max_turns is not None:
        config_kwargs["max_turns"] = args.max_turns
    if args.repair_rounds is not None:
        config_kwargs["max_repair_rounds"] = args.repair_rounds

    config = MetaBuilderConfig(**config_kwargs)
    # a flag that was not given passes no keyword (the agent keeps its defaults), but the registry
    agent_kwargs: dict[str, Any] = {}
    registry = _user_registry(args.executables, builtins) or builtins
    agent_kwargs["registry"] = registry
    if args.allow_executable:
        agent_kwargs["allow_executables"] = args.allow_executable
    agent = MetaBuilderAgent(config=config, **agent_kwargs)
    # --json: whatever the build prints (the chat prompts included) goes to stderr.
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

    Interface contract: a usage error or ``--help`` raises ``SystemExit``
    (argparse); a ``MetaBuilderError``, ``ModelNotConfiguredError`` (no model set),
    an invalid option value or an ``OSError`` is one stderr line and exit 1, never a traceback; unencodable
    text is written as ``\\uXXXX`` escapes (the standard streams are
    reconfigured for the rest of the process, as in ``fsm-llm-okf``).
    """
    return run_cli(
        _build_parser(),
        argv,
        prog=_PROG,
        errors=(
            MetaBuilderError,
            ModelNotConfiguredError,
            ValidationError,
            LibraryError,
        ),
    )


def main_cli() -> None:
    """Console-script entry point for ``fsm-llm-meta``."""
    exit_main(main)


if __name__ == "__main__":
    main_cli()
