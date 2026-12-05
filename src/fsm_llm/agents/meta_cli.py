"""
CLI entry point for the meta-builder agent.

Usage:
    fsm-llm-meta --model ollama_chat/<name> --output my_fsm.json
    fsm-llm-meta --request "a bot that books a doctor visit" --type fsm --json \\
        --library ./library --name appointment

    fsm-llm-meta --request "..." --type fsm --json --role-catalog roles.json   # an FSM build that may write roles
    fsm-llm-meta --chat --library ./library          # a design chat: build, then keep adjusting
    fsm-llm-meta --edit appointment --library ./library    # open a saved artifact in that chat
    fsm-llm-meta --resume appointment --library ./library  # reopen a design session kept with /save-session

With ``--library DIR --name N`` a valid FSM is saved as ``DIR/fsms/N.json`` (run it with
``fsm-llm --library DIR --name N``), a valid workflow or agent as ``DIR/executables/N.json`` through
``core.executable_library.save_executable`` (run it with ``fsm-llm-run N --library DIR``).

``--chat`` and ``--edit NAME`` open the design chat (``fsm_llm.agents.meta_design.run_chat``): the builder
keeps talking after the first build (one change per message, ``/show``, ``/diff``, ``/undo``,
``/fix``, ``/try``, ``/save``; ``/help`` lists them); the library is written only by ``/save`` and, once you
give ``/save-session NAME``, by the session file ``DIR/design/NAME.json`` that ``--resume NAME`` reopens
(versions and undo included; the artifact itself is still written only by ``/save``). The one-shot modes
below are unchanged by it.

Exit codes: 0 when the artifact built is valid (and, with ``--library``, was saved); 1 for an
invalid build, a failed save, a session that ended before any build or, with ``--strict``, a build
with any warning (nothing is saved); 2 for a usage error. With ``--json`` stdout holds exactly one JSON
object (``meta_output.build_report``) and the prose goes to stderr; an error prints no object. The design chat
exits 0 after ``/quit`` or the end of the input, 130 after Ctrl-C, 1 for an unreadable ``--edit``
entry or a missing model (before any model call), 2 for a usage error.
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
from fsm_llm.core.verify.roles import RoleFacts
from fsm_llm.llm import PLACEHOLDER_MODEL, resolve_model

from .definitions import ArtifactType, MetaBuilderConfig, MetaBuilderResult
from .exceptions import MetaBuilderError
from .meta_builder import MetaBuilderAgent
from .meta_builders.executables import default_registry
from .meta_design import DesignSession, ReplyKind, run_chat, save_policy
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
        "validators, interactively, from one --request, or in a design chat (--chat, "
        "--edit) that keeps adjusting the draft after the first build",
        epilog="design chat (--chat, or --edit NAME to open a saved artifact): say what to "
        "build, then say what to change; a line that starts with / is a command (/help "
        "lists them: /show, /diff, /check, /fix, /undo, /redo, /try, /save, /load, /quit). "
        "The artifact is written only by /save; /save-session NAME keeps the session itself "
        "(--resume NAME reopens it). Not combinable with --request, --json, "
        "--output, --strict or --name.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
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
        "--allow-roles",
        action="store_true",
        help="let an FSM build write roles (a persona, instructions and a context scope for a "
        "phase, named by state.role); no connection is offered, so no role names a model "
        "(--role-catalog FILE offers its connections). Roles are off without this flag or "
        "--role-catalog: nothing in a prompt or a build changes",
    )
    parser.add_argument(
        "--role-catalog",
        type=Path,
        metavar="FILE",
        help="a role file (the data-only JSON of fsm-llm-monitor --roles; only its NAMES are "
        "read, never a model id, URL or key) naming the connections a role may use; implies "
        "--allow-roles. An unreadable or invalid file is one stderr line and exit 1",
    )
    parser.add_argument(
        "--request",
        metavar="TEXT",
        help="build once from this text, no prompts and no terminal needed ('-' reads stdin)",
    )
    parser.add_argument(
        "--type",
        choices=[t.value for t in ArtifactType],
        help="the artifact type, so the builder does not choose: with --request, with "
        "--chat (fixes the first build) or with --edit (which kind of NAME to open)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="print one JSON object on stdout and all prose on stderr",
    )
    parser.add_argument(
        "--library",
        metavar="DIR",
        help="save a valid build into this library as --name (with --chat or --edit: the "
        "library /save, /load and /list use, no --name): an FSM (run it with "
        "fsm-llm --library DIR --name NAME) or a workflow or agent (run it with "
        "fsm-llm-run NAME --library DIR; a workflow may name your own documents only "
        "when --executables points at DIR/executables)",
    )
    parser.add_argument("--name", help="with --library: the name of the saved artifact")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="with --library: replace an artifact of that name (default: refuse; in the "
        "design chat /save NAME may then replace any existing NAME, otherwise only a name "
        "the session loaded or saved itself)",
    )
    parser.add_argument(
        "--chat",
        action="store_true",
        help="open the design chat: talk to the builder, then keep changing the draft "
        "(/help lists the commands; needs a model; --library DIR enables /save, /load, /list)",
    )
    parser.add_argument(
        "--edit",
        metavar="NAME",
        help="open the saved artifact NAME of --library as version 1 of a design chat "
        "(implies --chat; --type picks fsm, workflow or agent when NAME is ambiguous; "
        "a document the builder cannot write again opens read-only with the reason)",
    )
    parser.add_argument(
        "--resume",
        metavar="NAME",
        help="reopen the design session NAME kept in --library DIR/design by /save-session "
        "(implies --chat; the versions, the undo and redo position and the names it owned "
        "come back; every document is checked again; not combinable with --edit or --type)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="exit 1 on any warning of the build (the verifier's or the check's, the role "
        "warnings unused-role, role-side-effect-unapproved and role-taint included), save "
        "nothing and show them in --json (one shot: to change a build, rerun with a "
        "changed --request, or use --chat)",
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
    if args.edit is not None or args.resume is not None:
        args.chat = True
    if args.chat:
        _check_chat_flags(args)
        return
    if args.type and args.request is None:
        parser.error("--type needs --request")
    if bool(args.library) != bool(args.name):
        parser.error("--library and --name go together")
    if args.overwrite and not args.library:
        parser.error("--overwrite needs --library")
    if args.library and args.output:
        parser.error("--library and --output are two ways to save; give one")


def _check_chat_flags(args: argparse.Namespace) -> None:
    """Usage errors (exit 2) of the design chat: it takes none of the one-shot flags."""
    parser: argparse.ArgumentParser = args.parser
    for flag, given in (
        ("--request", args.request is not None),
        ("--json", args.json),
        ("--output", bool(args.output)),
        ("--strict", args.strict),
        ("--name", bool(args.name)),
    ):
        if given:
            parser.error(
                f"--chat and --edit do not combine with {flag} (in the chat, "
                "/save NAME writes the library)"
            )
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


def _role_facts(args: argparse.Namespace) -> RoleFacts | None:
    """The names-only facts the OPERATOR gave (``--role-catalog``, else ``--allow-roles``), else ``None``.

    ``MetaBuilderError`` for a role file that cannot be read or is invalid: ONE line that names the
    flag and the class of the problem, never the file's content (``RoleFacts.from_json`` states no
    value and no path). ``--allow-roles`` alone gives ``RoleFacts.allow_list()``: no connection, so no
    role may name a model, and no host catalog behind it, so the checker and the save judge nothing
    about the host (an FSM whose role names a connection is checked and saved as without the flag).
    This is the only source: no reply or request field enables roles (D-018 of plan 32019baf).
    """
    if args.role_catalog is not None:
        try:
            return RoleFacts.from_json(args.role_catalog)
        except ValueError as exc:
            raise MetaBuilderError(f"--role-catalog: {exc}") from None
    if args.allow_roles:
        return RoleFacts.allow_list()
    return None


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
    rule again, against the targets the build was offered: the ``allow``, ``bases``, ``resolver`` and
    ``adapter`` of ``meta_design.save_policy``, the one construction the design chat's
    ``LibrarySavePort`` and its draft checker use too). Raises ``LibraryError`` when the library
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


def _config(args: argparse.Namespace) -> MetaBuilderConfig:
    """The builder's config from the flags that were given (the others keep their defaults)."""
    config_kwargs: dict = {}
    if args.model:
        config_kwargs["model"] = args.model
    if args.temperature is not None:
        config_kwargs["temperature"] = args.temperature
    if args.max_turns is not None:
        config_kwargs["max_turns"] = args.max_turns
    if args.repair_rounds is not None:
        config_kwargs["max_repair_rounds"] = args.repair_rounds
    return MetaBuilderConfig(**config_kwargs)


def _chat_read(prompt: str) -> str:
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


def _chat_write(text: str) -> None:
    print(text, flush=True)


def _chat_notice(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def _run_chat(args: argparse.Namespace) -> int:
    """``--chat`` and ``--edit NAME``: the design chat on stdin and stdout (exit 0, 1 or 130).

    Needs a model (``ModelNotConfiguredError``, exit 1, before the prompt) and, for ``--edit``, an
    entry the library can open: a refusal is exit 1 with the plain reason, before any model call.
    The library is written only by the chat's ``/save``.
    """
    builtins = default_registry()
    registry = _user_registry(args.executables, builtins) or builtins
    config = _config(args)
    resolve_model(config.model)
    session = DesignSession(
        roles=_role_facts(args),
        config=config,
        registry=registry,
        allow_executables=args.allow_executable,
        executables_dir=args.executables,
        library_dir=args.library,
        env_file=args.env_file,
    )
    if args.edit is not None or args.resume is not None:
        opened = (
            session.resume(args.resume)
            if args.resume is not None
            else session.load(args.edit, args.type)
        )
        if opened.kind is ReplyKind.REFUSED:
            raise MetaBuilderError(
                opened.text
            )  # main prints it as one error line, exit 1
    else:
        opened = session.start(artifact_type=args.type)
    return run_chat(
        session,
        read=_chat_read,
        write=_chat_write,
        notice=_chat_notice,
        opening=opened.text,
        library=args.library,
        model=config.model if config.model != PLACEHOLDER_MODEL else None,
        overwrite=args.overwrite,
        show_working=sys.stdin.isatty(),
    )


def _run(args: argparse.Namespace) -> int:
    """The session and its report: summary and artifact to stdout (with ``--json``: one object
    on stdout and everything else on stderr), problems to stderr."""
    _check_flags(args)
    roles = _role_facts(args)  # before any model call; a bad file is exit 1
    apply_env_file(
        args
    )  # before the model is resolved (a missing file: OSError, exit 1)
    if args.chat:
        return _run_chat(args)
    # the built-ins, loaded once: the base of `--executables`, the agent's registry and `reserved`
    builtins = default_registry()
    reserved = [e.id for e in builtins.list()]
    _preflight(args, reserved)
    config = _config(args)
    # a flag that was not given passes no keyword (the agent keeps its defaults), but the registry
    agent_kwargs: dict[str, Any] = {}
    registry = _user_registry(args.executables, builtins) or builtins
    agent_kwargs["registry"] = registry
    if args.allow_executable:
        agent_kwargs["allow_executables"] = args.allow_executable
    if roles is not None:
        agent_kwargs["roles"] = roles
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
