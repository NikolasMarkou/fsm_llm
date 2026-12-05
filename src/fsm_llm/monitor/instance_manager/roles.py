"""The monitor's role catalog, built from a data-only role file (plan 32019baf steps 23 and 24, D-019, D-021).

``fsm-llm-monitor --roles FILE`` names connections the roles of a definition may use. The monitor is a
service that must run no code a request supplied (D-058 of plan 276ef57a), so the catalog it builds is
DATA made into objects here, in server code, and never anything a request names:

- a connection becomes a lazy factory of a ``LiteLLMInterface`` built from the ``model``, ``temperature``,
  ``max_tokens`` and ``api_base`` of its record; the API key is read from the environment variable the
  record NAMES (``api_key_env``) at the FIRST USE of the connection, never at start-up, and it is held
  by nothing but that interface (no snapshot, log line, ``repr`` or error of this module carries it);
- a tool becomes an inert stub that answers every call with one fixed refusal text and carries the flags
  the file declares (``requires_approval``, ``read_only``, ``open_world``), so the checker judges a role
  that names it exactly as it would the real tool; the monitor never runs a tool of a role;
- an approval is served only as mode ``none`` (an object that approves nothing, so a gated tool is
  denied): the monitor has no approver, so ``flagged`` and ``policy`` are refused when the file is read.

A full catalog with real tools and approvals comes only from a Python host through
``InstanceManager.attach_roles`` (or ``API(roles=)``).

Interface contract:

- ``build_role_catalog(path) -> RoleCatalog``: reads the file with ``core.verify.role_file.read_role_file``
  (the one definition of the format: this module does not validate it again) and builds the catalog.
  Constructs no interface and reads no environment variable. ``ValueError`` (``"role file: ..."``, one line,
  never the content or the path) for a file the reader refuses and for an approval mode the monitor
  cannot serve.
- ``RoleConnectionError`` (a ``ValueError``): what a connection factory raises when the variable named by
  ``api_key_env`` is unset or blank; its message names the variable NAME. ``RoleCatalog.interface`` re-raises
  every factory failure as an ``FSMError`` that names the exception CLASS only, so the factory also logs one
  WARNING with the name of the variable for the operator.
- ``role_error_text(error) -> str | None``: the dashboard words for the ``MissingExecutorError`` that ``API`` raises
  for a role it cannot serve (``error.details`` holds ``role``, ``missing`` and ``name``, set by core); ``None`` for any
  other error. With no catalog: "this FSM has role 'x' that names connection 'y'; start the monitor with --roles FILE"
  (and the state, when core names one); with a catalog that lacks a name: "role 'x' names connection 'y' that the
  --roles file does not define"; a tool that needs approval and no approval that approves it (the monitor has no
  approver) has its own line. It never carries core's Python advice, a value, a path or the text of a role.
- ``first_catalog_need(roles) -> tuple[str, str, str] | None``: ``roles`` is the raw ``roles`` table of a
  definition (a mapping of name to a mapping of fields, as read from JSON); returns ``(role, needs, name)``
  of the first role that names a connection, an approval or a tool (``needs`` is ``connection``, ``approval``
  or ``tool``), in the order core's launch check uses, else ``None``. A persona-only role needs no catalog.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from typing import Any

from fsm_llm import LiteLLMInterface, RoleCatalog
from fsm_llm.core.definitions.role import ROLE_APPROVAL_MODE_NONE
from fsm_llm.core.verify.role_file import ConnectionRecord, read_role_file
from fsm_llm.logging import logger
from fsm_llm.policy import HumanInTheLoop
from fsm_llm.tools import ToolAnnotations, ToolRegistry

__all__ = [
    "RoleConnectionError",
    "build_role_catalog",
    "first_catalog_need",
    "missing_catalog_text",
    "role_error_text",
]

STUB_TOOL_REFUSAL = (
    "this tool is not available in the monitor (a role tool is a stub here)"
)


class RoleConnectionError(ValueError):
    """A role connection cannot be built: the variable named by its ``api_key_env`` is unset."""


def _connection_factory(
    name: str, record: ConnectionRecord
) -> Callable[[], LiteLLMInterface]:
    """The factory of connection *name*: it reads ``record.api_key_env`` when CALLED, not before."""

    def make() -> LiteLLMInterface:
        key = None
        if record.api_key_env is not None:
            key = (os.environ.get(record.api_key_env) or "").strip() or None
            if key is None:
                logger.warning(
                    f"role connection '{name}': the environment variable "
                    f"{record.api_key_env} named by 'api_key_env' is not set"
                )
                raise RoleConnectionError(
                    f"role connection '{name}': the environment variable "
                    f"{record.api_key_env} named by 'api_key_env' is not set"
                )
        options: dict[str, Any] = {}
        if record.temperature is not None:
            options["temperature"] = record.temperature
        if record.max_tokens is not None:
            options["max_tokens"] = record.max_tokens
        if record.api_base is not None:
            options["api_base"] = record.api_base
        return LiteLLMInterface(model=record.model, api_key=key, **options)

    return make


def _stub(**_arguments: Any) -> str:
    return STUB_TOOL_REFUSAL


def _role_tool_stubs(tools: Mapping[str, Any]) -> ToolRegistry | None:
    """A registry of stubs that carry the declared flags of *tools* (``None`` for no tool)."""
    if not tools:
        return None
    registry = ToolRegistry()
    for name, flags in tools.items():
        registry.register_function(
            _stub,
            name=name,
            description="A stub: the monitor serves no tool of a role.",
            requires_approval=flags.requires_approval,
            annotations=ToolAnnotations(
                read_only=flags.read_only, open_world=flags.open_world
            ),
        )
    return registry


def build_role_catalog(path: str | os.PathLike[str]) -> RoleCatalog:
    """The catalog of the role file at *path* (see the module contract)."""
    loaded = read_role_file(path)
    for name, mode in loaded.facts.approvals.items():
        if mode != ROLE_APPROVAL_MODE_NONE:
            raise ValueError(
                f"role file: approval '{name}' has mode '{mode}', which the monitor "
                f"cannot serve (it has no approver): use '{ROLE_APPROVAL_MODE_NONE}'"
            )
    return RoleCatalog(
        {
            name: _connection_factory(name, record)
            for name, record in loaded.connections.items()
        },
        tools=_role_tool_stubs(loaded.facts.tools),
        approvals={name: HumanInTheLoop() for name in loaded.facts.approvals},
    )


def missing_catalog_text(
    what: str, role: str, needs: str, name: str, state_id: str | None = None
) -> str:
    """The refusal of a *what* (``FSM`` or ``agent``) whose *role* names *needs* *name* and no catalog is attached."""
    where = f" (state '{state_id}')" if state_id else ""
    return (
        f"this {what} has role '{role}' that names {needs} '{name}'; "
        f"start the monitor with --roles FILE{where}"
    )


def role_error_text(error: Any) -> str | None:
    """The dashboard words for the role refusal *error* of ``API`` (see the module contract), else ``None``."""
    details = getattr(error, "details", None) or {}
    role = details.get("role")
    if role is None:
        return None
    missing, name = details.get("missing"), details.get("name", "?")
    if missing == "catalog":
        return missing_catalog_text(
            "FSM", role, details.get("needs", "a name"), name, error.state_id
        )
    if missing == "approval_for_tool":
        return (
            f"role '{role}' holds tool '{name}' that needs approval, and no approval of "
            "the --roles file approves it (the monitor has no approver)"
        )
    if missing in ("connection", "tool", "approval"):
        return f"role '{role}' names {missing} '{name}' that the --roles file does not define"
    return f"role '{role}' cannot be served by the monitor ({missing})"


def first_catalog_need(roles: Any) -> tuple[str, str, str] | None:
    """``(role, needs, name)`` of the first role that needs a catalog, else ``None`` (module contract)."""
    if not isinstance(roles, Mapping):
        return None
    for name, role in roles.items():
        if not isinstance(role, Mapping):
            continue
        model, approval, tools = (
            role.get("model"),
            role.get("approval"),
            role.get("tools"),
        )
        if model is not None:
            return str(name), "connection", str(model)
        if approval is not None:
            return str(name), "approval", str(approval)
        if isinstance(tools, list) and tools:
            return str(name), "tool", str(tools[0])
    return None
