"""``Role``: the persona, connection, tools, approval and budget a state may wear.

A definition may carry a table ``FSMDefinition.roles`` of name to ``Role``, and any state may
name one entry with ``State.role``. A role holds NAMES and operator text only: ``model``
names a connection, ``tools`` name tools, ``approval`` names an approval object. Core loads
and judges the shape and imports nothing that could resolve a name (no ``llm``, ``policy``,
``tools`` or ``agents``); the host gives the objects behind the names in a catalog the
engine reads. A role is a claim and never authorizes anything. Design record:
``docs/agents_in_fsm.md``.

Interface contract:

- ``Role``: ``extra="forbid"``. Every field is optional: ``persona`` and ``instructions``
  operator text (capped like state text), ``model`` a connection NAME
  (``ROLE_NAME_PATTERN`` refuses ``/`` and ``:``, so a provider model id cannot be
  written), ``tools`` distinct tool names (``ROLE_TOOL_NAME_PATTERN``, the charset of a
  registered tool), ``approval`` an approval NAME, ``context_scope`` a ``ContextScope``,
  ``max_seconds`` a finite number above zero.
- ``worn_roles(state)``: ``((name, where), ...)`` of the roles the branches of a ``parallel``
  state wear (``where`` names the branch); empty for every other state.
- ``role_problem(definition)``: the one loader rule over a loaded ``FSMDefinition``: the
  first defect as a message, else ``None``. It refuses a role name that is not an ASCII
  identifier, a state or a parallel branch that names an unknown role, a branch role that sets
  a field a ``call`` state does not take, a role on a kind that takes none
  (``KindSpec.role_fields`` empty) and a role that sets a field the kind of a state wearing
  it does not take (so a role shared by two kinds may set only the fields both take).
  ``FSMDefinition`` raises it as a ``ValueError``, so ``FSMValidator`` reports the same
  defect and is never stricter than the loader.
- ``catalog_need(model, approval, tools) -> (kind, name) | None``: the first thing a role
  needs from a host catalog (connection, approval, then the first tool). Never raises.
- ``role_digest(name, role) -> str``: the 64-hex content digest of one role
  (``canonical_digest`` over the name and the dump without ``None`` fields), the evidence a
  call wearing a role adds to its ``executable/resolve`` event. A changed field or name
  gives another digest; an unset and an absent field are the same. It is one-way: that event
  never holds the role text. Never raises for a loaded ``Role``.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from fsm_llm.constants import MAX_PERSONA_LENGTH
from fsm_llm.core.state_kinds import get_kind, kind_of

from .kinds import ContextScope, _positive_number
from .limits import _ASCII_IDENTIFIER, EXECUTABLE_MAX_ITEMS

__all__ = [
    "ROLE_APPROVAL_MODE_FLAGGED",
    "ROLE_APPROVAL_MODE_NONE",
    "ROLE_APPROVAL_MODE_POLICY",
    "ROLE_ID_MAX_LENGTH",
    "ROLE_INSTRUCTIONS_MAX_LENGTH",
    "ROLE_NAME_PATTERN",
    "ROLE_TOOL_NAME_PATTERN",
    "Role",
    "catalog_need",
    "is_role_name",
    "role_digest",
    "role_problem",
    "worn_roles",
]

#: A connection or approval name: a letter first, then letters, digits, ``_``, ``.`` and ``-``,
#: at most 64 characters in all. It refuses ``/`` and ``:``, so a provider model id such as
#: ``ollama_chat/some-model`` is never a valid ``Role.model``. Here, not in ``constants.py``
#: (pinned), like the other definition caps.
ROLE_NAME_PATTERN = r"^[A-Za-z][A-Za-z0-9_.-]{0,63}$"

#: The mode of a catalog approval entry, DERIVED by the host catalog from the approval object and
#: never declared (plan 32019baf D-010): ``flagged`` is a callback and no policy (a tool's own
#: ``requires_approval`` flag decides what is asked), ``policy`` is a policy (the host's predicate
#: decides, so no static check can prove cover), ``none`` is an object holding neither (it can
#: approve nothing). They are the strings of the ``approvals`` map of ``RoleCatalog.facts()`` and
#: are spelled once here because core reads those facts duck-typed and cannot import the catalog.
ROLE_APPROVAL_MODE_FLAGGED = "flagged"
ROLE_APPROVAL_MODE_POLICY = "policy"
ROLE_APPROVAL_MODE_NONE = "none"

#: A tool name as a role writes it: the charset of a registered tool (``tools.models``
#: ``_TOOL_NAME_PATTERN``, the provider function-calling contract). Core may not import
#: ``tools``, so the charset is spelled here once for the definition models; a role naming a
#: tool no registry can hold is refused at load instead of at the first run.
# DECISION plan-2026-12-04T145454-32019baf/D-024
# the registered-tool charset is spelled HERE a second time on purpose:
# core may not import `tools` (layer contract), and a role naming a tool no registry can hold
# must fail at load. A test compares the two charsets so they cannot drift. Do NOT import it
# from `tools.models` and do NOT loosen it to any string (a name with `/` or a space would
# load and fail at run).
ROLE_TOOL_NAME_PATTERN = r"^[a-zA-Z0-9_-]{1,64}$"
_TOOL_NAME = re.compile(ROLE_TOOL_NAME_PATTERN)

#: Longest ``Role.instructions``: the cap of ``State.response_instructions``.
ROLE_INSTRUCTIONS_MAX_LENGTH = 5000

#: Longest role name (the key of ``FSMDefinition.roles`` and the value of ``State.role``): the
#: cap of a state id.
ROLE_ID_MAX_LENGTH = 100


class Role(BaseModel):
    """The role of a phase: operator text and the NAMES of what the host provides.

    See the module contract. Which fields mean what depends on the kind of the state wearing
    the role (``KindSpec.role_fields`` lists the ones a kind takes). A claim, never an
    authorization: no grant, callback, credential or model id belongs here.
    """

    model_config = ConfigDict(extra="forbid")

    persona: str | None = Field(
        default=None,
        description="Operator text: who the phase speaks as (added to the reply prompt).",
        max_length=MAX_PERSONA_LENGTH,
    )
    instructions: str | None = Field(
        default=None,
        description="Operator text: how the phase works (a prefix of the run instructions).",
        max_length=ROLE_INSTRUCTIONS_MAX_LENGTH,
    )
    model: str | None = Field(
        default=None,
        description=(
            "A connection NAME in the host's role catalog, never a provider model id."
        ),
        pattern=ROLE_NAME_PATTERN,
    )
    tools: list[str] | None = Field(
        default=None,
        description=(
            "Names of the host tools a run under this role may use; None keeps the host's own "
            "binding, [] gives the run no tool."
        ),
        max_length=EXECUTABLE_MAX_ITEMS,
    )
    approval: str | None = Field(
        default=None,
        description="The NAME of a host approval object for the gated tools of the run.",
        pattern=ROLE_NAME_PATTERN,
    )
    context_scope: ContextScope | None = Field(
        default=None,
        description="Narrows the keys the prompts of the phase see (intersects the state's).",
    )
    max_seconds: float | None = Field(
        default=None,
        description="A run budget in seconds: finite and above zero, narrow-only.",
        gt=0,
        allow_inf_nan=False,
    )

    @field_validator("max_seconds", mode="before")
    @classmethod
    def _validate_budget(cls, value: object) -> object:
        # a budget is a real number: a bool or a str is no count of seconds (as `call`)
        return _positive_number(value)

    @field_validator("tools")
    @classmethod
    def _validate_tools(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return value
        bad = [name for name in value if not _TOOL_NAME.fullmatch(name)]
        if bad:
            raise ValueError(
                f"role tools must be tool names (letters, digits, '_' and '-', at most "
                f"64 characters); refused: {bad}"
            )
        duplicates = sorted({name for name in value if value.count(name) > 1})
        if duplicates:
            raise ValueError(f"role tools name {duplicates} more than once")
        return value


# DECISION plan-2026-12-04T145454-32019baf/D-008
# a role LABEL read back from a log (`llm/request` `role`, `usage_by_role`)
# is judged by THIS rule, the one the loader applies to the keys of `roles`, never by
# `ROLE_NAME_PATTERN`: that is the narrower CONNECTION name rule (64 characters, not 100), and
# a valid role name would lose its label. Do NOT swap them.
def is_role_name(value: object) -> bool:
    """True when *value* can be a role NAME: an ASCII identifier of at most
    ``ROLE_ID_MAX_LENGTH`` characters, the rule ``role_problem`` applies to the keys of
    ``roles``. The one test of a role label read back from a log (``llm/request`` and
    ``usage_by_role``): ``ROLE_NAME_PATTERN`` is the CONNECTION name rule and is narrower."""
    return (
        isinstance(value, str)
        and len(value) <= ROLE_ID_MAX_LENGTH
        and _ASCII_IDENTIFIER.fullmatch(value) is not None
    )


# DECISION plan-2026-12-04T145454-32019baf/D-032
# the order of what a role needs from a catalog (connection, approval,
# then the first tool) is written ONCE, here; `engine/api/helpers.py` and the monitor read it.
# Do NOT re-spell the order or its message in a consumer: the copies had drifted apart.
def catalog_need(
    model: str | None, approval: str | None, tools: Sequence[str] | None
) -> tuple[str, str] | None:
    """What a role with these fields needs from a catalog (see the module contract)."""
    if model is not None:
        return "connection", model
    if approval is not None:
        return "approval", approval
    if tools:  # `[]` names nothing: an empty tool set needs no registry behind it
        return "tool", tools[0]
    return None


def worn_roles(state: Any) -> tuple[tuple[str, str], ...]:
    """The roles the branches of *state* wear (see the module contract). Never raises on a
    loaded state."""
    parallel = getattr(state, "parallel", None)
    if parallel is None:
        return ()
    branches = [
        (f"branch {index}", branch)
        for index, branch in enumerate(parallel.branches or ())
    ]
    if parallel.map is not None:
        branches.append(("the map", parallel.map))
    return tuple(
        (branch.role, where) for where, branch in branches if branch.role is not None
    )


def _branch_role_problem(state: Any, roles: Any) -> str | None:
    """The first defect of a role a branch of *state* wears: its run takes the fields of a
    ``call`` state's role."""
    takes = get_kind("call").role_fields
    for name, where in worn_roles(state):
        role = roles.get(name)
        if role is None:
            return f"State '{state.id}': {where}: role {name!r} is not defined in roles"
        refused = [
            field
            for field in type(role).model_fields
            if getattr(role, field) is not None and field not in takes
        ]
        if refused:
            return (
                f"State '{state.id}': {where}: role {name!r} sets {refused}, which a branch "
                f"does not take (it takes {list(takes)})"
            )
    return None


def role_problem(definition: Any) -> str | None:
    """The first role defect of *definition*, as a message, else ``None``.

    See the module contract. The message of a state defect starts with ``State '<id>':`` like
    the other kind rules, so the loader raises it as it is.
    """
    roles = getattr(definition, "roles", None) or {}
    for name in roles:
        if not is_role_name(name):
            return (
                f"role name {name!r} must be an ASCII identifier of at most "
                f"{ROLE_ID_MAX_LENGTH} characters"
            )
    for state in getattr(definition, "states", {}).values():
        problem = _branch_role_problem(state, roles)
        if problem is not None:
            return problem
        name = getattr(state, "role", None)
        if name is None:
            continue
        where = f"State '{state.id}'"
        role = roles.get(name)
        if role is None:
            return f"{where}: role {name!r} is not defined in roles"
        spec = kind_of(state)
        if not spec.role_fields:
            return f"{where}: a {spec.name} state cannot wear a role (role {name!r})"
        refused = [
            field
            for field in type(role).model_fields
            if getattr(role, field) is not None and field not in spec.role_fields
        ]
        if refused:
            return (
                f"{where}: role {name!r} sets {refused}, which a {spec.name} state does "
                f"not take (it takes {list(spec.role_fields)})"
            )
    return None


def role_digest(name: str, role: Role) -> str:
    """The 64-hex content digest of the role *name* (see the module contract).

    Contract: deterministic and one-way; reads only the loaded model, never a context, a record
    or a catalog.
    """
    # lazy: `executable_instance` is a lazy module that `import fsm_llm` never loads
    from .executable_instance import canonical_digest

    return canonical_digest(
        {"name": name, "role": role.model_dump(mode="json", exclude_none=True)}
    )
