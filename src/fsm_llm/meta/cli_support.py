"""The flags and helpers every command around the meta-builder shares.

``fsm-llm-meta`` (``meta.cli``) and the design chat's own command both take the builder
flags below and turn them into the same registry, role facts and config. A flag or a
helper two commands need lives here once.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import ValidationError

from fsm_llm.constants import ENV_LLM_MODEL
from fsm_llm.core.definitions import ModelNotConfiguredError
from fsm_llm.core.fsm_library import LibraryError
from fsm_llm.core.verify.roles import RoleFacts

from .constants import MetaDefaults
from .definitions import MetaBuilderConfig
from .exceptions import MetaBuilderError

if TYPE_CHECKING:
    from fsm_llm.engine.executables import ExecutableRegistry

__all__ = [
    "BUILDER_CLI_ERRORS",
    "add_builder_flags",
    "build_config",
    "role_facts",
    "user_registry",
]

#: What a builder command reports as one stderr line and exit 1 (``run_cli(errors=)``).
BUILDER_CLI_ERRORS: tuple[type[BaseException], ...] = (
    MetaBuilderError,
    ModelNotConfiguredError,
    ValidationError,
    LibraryError,
)


def _rounds(text: str) -> int:
    """An integer of 0 or more, else a usage error (exit 2, not the config's pydantic text)."""
    if not text.isdecimal():
        raise argparse.ArgumentTypeError(f"{text!r} is not an integer of 0 or more")
    return int(text)


def add_builder_flags(parser: argparse.ArgumentParser) -> None:
    """Add the flags of the builder itself: the model and its settings, the executables a
    build may name and the operator's role facts."""
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=f"LLM model to use (default: env {ENV_LLM_MODEL}; there is no built-in model)",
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
        "--repair-rounds",
        type=_rounds,
        metavar="N",
        help="extra build calls to fix a faulty FSM "
        f"(default: {MetaDefaults.MAX_REPAIR_ROUNDS}, 0 turns repair off)",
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


def user_registry(
    directory: Path | None, builtins: ExecutableRegistry, *, prog: str
) -> ExecutableRegistry | None:
    """``builtins`` plus the documents of ``--executables DIR`` (``None`` for no directory).

    ``FileNotFoundError`` for a directory that does not exist; each refused file is one stderr
    warning of ``prog`` (``load_directory_registry``); a built-in id is never replaced.
    """
    if directory is None:
        return None
    from fsm_llm.engine.executables.directory import load_directory_registry

    return load_directory_registry(directory, builtins.list(), prog=prog)


def role_facts(args: argparse.Namespace) -> RoleFacts | None:
    """The names-only facts the OPERATOR gave (``--role-catalog``, else ``--allow-roles``), else ``None``.

    This is the only source: no reply or request field enables roles. ``MetaBuilderError``
    for a role file that cannot be read or is invalid: ONE line that names the flag and the
    class of the problem, never the file's content. ``--allow-roles`` alone offers no
    connection, so no role may name a model.
    """
    if args.role_catalog is not None:
        try:
            return RoleFacts.from_json(args.role_catalog)
        except ValueError as exc:
            raise MetaBuilderError(f"--role-catalog: {exc}") from None
    if args.allow_roles:
        return RoleFacts.allow_list()
    return None


def build_config(args: argparse.Namespace) -> MetaBuilderConfig:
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
