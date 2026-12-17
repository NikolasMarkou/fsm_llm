"""The role operations of the op lane (``docs/agents_in_fsm.md`` "The builders").

With the operator's names-only ``RoleFacts`` the closed list of ``ops.py`` grows by four
operations on the spec's ``roles`` list, and ``add_state`` takes an optional ``role``. With
``roles=None`` NONE of this exists: ``OPS``, ``RESPONSE_FORMAT``, the edit prompt and every refusal
line are byte for byte those of the six-op lane (``test_builder_prompt_bytes.py``). The gate is the
constructor argument that carries the facts (``DesignSession(roles=)``, ``EditLane(roles=)``),
never a reply or a request field. No model call, no state.

Interface contract:

- ``RolesDialect(facts)``: the ``ops_fsm.OpDialect`` of an FSM edit under ``facts``, made of the
  functions below; the six ops themselves are those of ``ops_fsm.FsmDialect``.
- The operations: ``add_role(name, persona?, instructions?, model?, context_scope?)``,
  ``update_role(name, <same fields>)``, ``remove_role(name)`` (every state that wore it stops
  wearing it) and ``set_state_role(state_id, role)`` (``""`` takes the role off the state).
- ``op_args(facts)``: the (required, optional) argument table of the roles mode, the six ops with
  ``add_state`` gaining ``role`` and then the four; ``model`` is offered only when the facts hold a
  connection. ``arg_schemas(facts)`` and ``response_format(facts)`` are its structured response
  (``model`` an ``enum`` of the connections).
- ``apply_role_op(work, op, label, facts)``: one checked role op applied in place to ``work``, the
  working copy of ``ops.apply_ops``: ``None`` when it changed the spec, else the refusal line (the
  whole list is then void, as for any op). Role text, ``model`` and ``read_keys`` are judged by
  ``meta.builder.roles.compile_role``, the ONE rule of a model-written role; at most ``MAX_ROLES``
  roles; the spec keeps ``roles`` only while it holds one.
- ``wear_role(work, state, value, label)``: the ``role`` of ``add_state`` and ``set_state_role``;
  ``value`` must name a role of ``work`` or be empty. ``bad_arg(arg, value)``: why a role argument
  is refused by type and size. ``instructions(facts)``: the lines the edit prompt gains.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from fsm_llm.core.definitions.limits import ASCII_IDENTIFIER_PATTERN
from fsm_llm.core.verify.roles import RoleFacts
from fsm_llm.meta.builder.roles import check_role_name, compile_role
from fsm_llm.meta.builders.executables import DESCRIPTION_CHARS, Target
from fsm_llm.meta.constants import MetaDefaults
from fsm_llm.meta.exceptions import BuilderError
from fsm_llm.text import safe_text

from .ops_fsm import (
    _ARG_SCHEMAS,
    _ARGS,
    _STRING,
    MAX_TEXT_CHARS,
    OPS,
    FsmDialect,
    _Added,
    _ArgTable,
    _fsm_rules,
    _is_object_list,
    _plain,
    _response_format,
)

__all__ = [
    "ROLE_ARG_NAMES",
    "RolesDialect",
    "apply_role_op",
    "arg_schemas",
    "bad_arg",
    "instructions",
    "op_args",
    "response_format",
    "wear_role",
]

_ROLE_FIELDS = ("persona", "instructions", "model", "context_scope")
ROLE_ARG_NAMES = frozenset({"name", "role", *_ROLE_FIELDS})


def op_args(facts: RoleFacts) -> dict[str, tuple[tuple[str, ...], tuple[str, ...]]]:
    """The argument table of the roles mode; see the module contract."""
    fields = tuple(f for f in _ROLE_FIELDS if f != "model" or facts.connections)
    required, optional = _ARGS["add_state"]
    return {
        **_ARGS,
        "add_state": (required, (*optional, "role")),
        "add_role": (("name",), fields),
        "update_role": (("name",), fields),
        "remove_role": (("name",), ()),
        "set_state_role": (("state_id", "role"), ()),
    }


def arg_schemas(facts: RoleFacts) -> dict[str, dict[str, Any]]:
    """The schema of every argument of the roles mode (``model`` an enum of the connections)."""
    schemas = {
        **_ARG_SCHEMAS,
        "name": {"type": "string", "pattern": ASCII_IDENTIFIER_PATTERN},
        # a name from roles, or "" for none: membership is checked by code
        "role": {"type": "string"},
        "persona": _STRING,
        "instructions": _STRING,
        "context_scope": {
            "type": "object",
            "properties": {"read_keys": {"type": "array", "items": _STRING}},
        },
    }
    if facts.connections:
        schemas["model"] = {"type": "string", "enum": list(facts.connections)}
    return schemas


def response_format(facts: RoleFacts) -> dict[str, Any]:
    """The structured response of the edit call in the roles mode."""
    return _response_format(op_args(facts), arg_schemas(facts))


def bad_arg(arg: str, value: Any) -> str | None:
    """Why the role argument ``arg`` is refused (the ending of 'argument X ...'), or None."""
    if arg == "context_scope":
        return None if isinstance(value, dict) else "has the wrong type"
    if not isinstance(value, str):
        return "has the wrong type"
    if len(value) > MAX_TEXT_CHARS:
        return f"is {len(value)} characters; at most {MAX_TEXT_CHARS}"
    return None


def _names(work: dict[str, Any]) -> list[str]:
    return [r.get("name") for r in work.get("roles") or []]


def _put(work: dict[str, Any], table: list[dict[str, Any]]) -> None:
    """Set ``roles`` of ``work`` (dropped when empty, so a spec with no role has no key)."""
    if table:
        work["roles"] = table
    else:
        work.pop("roles", None)


def wear_role(
    work: dict[str, Any], state: dict[str, Any], value: str, label: str
) -> str | None:
    """Make ``state`` wear the role ``value`` of ``work`` (empty: none); the refusal, or None."""
    name = value.strip()
    if not name:
        state.pop("role", None)
        return None
    try:
        name = check_role_name(name)
    except BuilderError as e:
        return f"{label}: {e}"
    if name not in _names(work):
        known = ", ".join(_plain(n) for n in _names(work)) or "none"
        return (
            f"{label}: role '{_plain(name)}' is not one of the roles of the FSM ({known}); "
            "add_role it first"
        )
    state["role"] = name
    return None


def _compiled(
    label: str, spec: dict[str, Any], facts: RoleFacts
) -> tuple[dict[str, Any] | None, str | None]:
    """``compile_role`` of one role spec: ``(role dict, None)`` or ``(None, the refusal line)``."""
    role, errors = compile_role(spec, facts)
    if errors or role is None:
        return None, f"{label}: " + "; ".join(_plain(e, 200) for e in errors)
    return role, None


def apply_role_op(
    work: dict[str, Any], op: dict[str, Any], label: str, facts: RoleFacts
) -> str | None:
    """Apply one checked role op to ``work`` in place; see the module contract."""
    if op["op"] == "set_state_role":
        state_id = op["state_id"].strip()
        state = next((s for s in work["states"] if s.get("state_id") == state_id), None)
        if state is None:
            return f"{label}: state '{_plain(state_id)}' does not exist"
        return wear_role(work, state, op["role"], label)
    try:
        name = check_role_name(op["name"])
    except BuilderError as e:
        return f"{label}: {e}"
    table: list[dict[str, Any]] = list(work.get("roles") or [])
    at = next((i for i, r in enumerate(table) if r.get("name") == name), None)
    if op["op"] == "add_role":
        if at is not None:
            return f"{label}: role '{name}' already exists"
        if len(table) >= MetaDefaults.MAX_ROLES:
            return (
                f"{label}: the FSM already has {len(table)} roles, the most allowed "
                f"({MetaDefaults.MAX_ROLES}); remove_role one first"
            )
        role, problem = _compiled(
            label, {k: v for k, v in op.items() if k != "op"}, facts
        )
        if role is None:
            return problem
        _put(work, [*table, {"name": name, **role}])
    elif at is None:
        return f"{label}: role '{name}' does not exist"
    elif op["op"] == "update_role":
        changes = {k: op[k] for k in _ROLE_FIELDS if k in op}
        if not changes:
            return f"{label}: no field to change"
        role, problem = _compiled(label, {**table[at], **changes}, facts)
        if role is None:
            return problem
        table[at] = {"name": name, **role}
        _put(work, table)
    else:  # remove_role
        _put(work, [r for i, r in enumerate(table) if i != at])
        for state in work["states"]:
            if state.get("role") == name:
                del state["role"]
    return None


def instructions(facts: RoleFacts) -> str:
    """The prompt lines of the roles mode: the four role ops, ``add_state``'s ``role`` and the
    allowed ``model`` names (operator data, defanged)."""
    model = (
        " model is ONE of: "
        + ", ".join(safe_text(c, DESCRIPTION_CHARS) for c in facts.connections)
        + ", exactly, or left out for the default."
        if facts.connections
        else " No model list is given, so leave model out."
    )
    return (
        "- add_role: name (a short lower_snake_case word) and, if the phase needs them, persona "
        "(who it speaks as), instructions (how it works), model, context_scope {read_keys} (the "
        f"keys it may see). At most {MetaDefaults.MAX_ROLES} roles.{model}\n"
        "- update_role: name and only the fields to change.\n"
        "- remove_role: name (every state that wore it stops wearing it).\n"
        '- set_state_role: state_id and role, a name from roles ("" takes the role off the '
        "state). add_state also takes an optional role. A role must exist (add_role) before a "
        "state wears it.\n"
    )


class RolesDialect(FsmDialect):
    """The ten ops of an FSM edit under the operator's ``facts``."""

    def __init__(self, facts: RoleFacts) -> None:
        self._facts = facts
        self._table = op_args(facts)
        self._format = response_format(facts)

    @property
    def args(self) -> _ArgTable:
        return self._table

    def check_spec(self, spec: Any) -> None:
        super().check_spec(spec)
        if not _is_object_list(spec.get("roles", [])):
            raise ValueError(
                "spec must be a compact FSM spec with states and transitions"
            )

    def bad_arg(self, arg: str, value: Any) -> str | None:
        if arg in ROLE_ARG_NAMES:
            return bad_arg(arg, value)
        return super().bad_arg(arg, value)

    def apply(
        self, work: dict[str, Any], op: dict[str, Any], i: int, added: _Added
    ) -> str | None:
        if op["op"] not in OPS:
            return apply_role_op(work, op, self.label(i, op), self._facts)
        return super().apply(work, op, i, added)

    def _dress(
        self,
        work: dict[str, Any],
        state: dict[str, Any],
        op: dict[str, Any],
        label: str,
    ) -> str | None:
        if not op.get("role"):
            return None
        return wear_role(work, state, op["role"], label)

    def rules(self, targets: Sequence[Target]) -> str:
        return _fsm_rules(instructions(self._facts))

    def response_format(self, targets: Sequence[Target]) -> dict[str, Any]:
        return self._format
