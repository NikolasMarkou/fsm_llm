"""The role rules of ``check_fsm``: a role no state uses, and what the host catalog cannot back.

The loader refuses a role that is WRONG; these rules report one that is PROBABLY a
mistake or that the host cannot serve. They sit beside ``check.py``, never inside
``FSMValidator.validate()``. The facts are the host's own, read duck-typed; a role
is NEVER judged by what it claims.

The facts shape is ``{"connections": [...], "tools": {name: {"requires_approval",
"read_only", "open_world"}}, "approvals": {name: "flagged" | "policy" | "none"}}``.
A malformed catalog is a host bug: a ``ValueError``, never a finding.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from fsm_llm.core.definitions.role import (
    ROLE_APPROVAL_MODE_FLAGGED,
    ROLE_APPROVAL_MODE_NONE,
    ROLE_APPROVAL_MODE_POLICY,
    ROLE_NAME_PATTERN,
    ROLE_TOOL_NAME_PATTERN,
    worn_roles,
)
from fsm_llm.core.state_kinds import kind_of

from .check import CheckFinding

__all__ = [
    "RoleFacts",
    "ToolFacts",
    "catalog_findings",
    "read_facts",
    "unused_role_findings",
]

_FACT_KEYS = ("connections", "tools", "approvals")
_TOOL_FLAGS = ("requires_approval", "read_only", "open_world")
_APPROVAL_MODES = (
    ROLE_APPROVAL_MODE_FLAGGED,
    ROLE_APPROVAL_MODE_POLICY,
    ROLE_APPROVAL_MODE_NONE,
)
_NAMES_SHOWN = 8  # how many catalog names a fix lists
_NAME = re.compile(
    ROLE_NAME_PATTERN
)  # a connection or an approval name, as a role carries it
_TOOL_NAME = re.compile(ROLE_TOOL_NAME_PATTERN)


def unused_role_findings(definition: Any) -> list[CheckFinding]:
    """``unused-role``: an entry of ``roles`` that no state names with ``role``.

    Takes a LOADED definition. One repairable warning per entry, never an error:
    the loader accepts the table (a role may be written ahead of the state that
    will wear it). ``[]`` with no table.
    """
    roles = getattr(definition, "roles", None) or {}
    if not roles:
        return []
    states = list(getattr(definition, "states", {}).values())
    named = {getattr(state, "role", None) for state in states}
    named.update(name for state in states for name, _ in worn_roles(state))
    return [
        CheckFinding(
            "warning",
            "unused-role",
            "",
            f"role '{name}' is defined in roles and no state names it, so it changes nothing",
            f"set role to '{name}' on the state that should wear it, or delete '{name}' "
            "from roles",
        )
        for name in roles
        if name not in named
    ]


@dataclass(frozen=True)
class ToolFacts:
    """The three flags of one tool of a catalog (``None``: the host did not annotate it)."""

    requires_approval: bool
    read_only: bool | None
    open_world: bool | None


@dataclass(frozen=True)
class RoleFacts:
    """What the host catalog can back, as names-only plain data.

    It stands wherever a catalog does, for a caller that holds no live one. Build
    it with ``from_catalog``, ``from_dict`` or ``from_json``, which fail closed
    with ``ValueError``. ``read_facts`` reads a hand-built instance again, so it
    cannot smuggle a malformed shape past the checker.

    ``host`` is ``False`` only for ``allow_list()``: what a BUILDER may write with
    no host catalog behind it. The catalog rules give ``[]`` for it.
    """

    connections: tuple[str, ...]
    tools: Mapping[str, ToolFacts]
    approvals: Mapping[str, str]
    host: bool = True

    def facts(self) -> dict[str, Any]:
        """The frozen facts dict (JSON-serializable, a fresh copy on every call)."""
        return {
            "connections": list(self.connections),
            "tools": {
                name: {
                    "requires_approval": tool.requires_approval,
                    "read_only": tool.read_only,
                    "open_world": tool.open_world,
                }
                for name, tool in self.tools.items()
            },
            "approvals": dict(self.approvals),
        }

    @classmethod
    def from_catalog(cls, catalog: object) -> RoleFacts:
        """The facts of an object with ``facts()``; ``ValueError`` if it has none or
        the facts are malformed."""
        if isinstance(catalog, Mapping):
            raise _bad(
                "source", "must be an object with a facts() method, not a mapping"
            )
        return read_facts(catalog)

    @classmethod
    # Builder facts with no host catalog carry `host=False` so the catalog rules skip them; never return empty facts with `host=True`.
    def allow_list(cls) -> RoleFacts:
        """Facts with no connection, tool or approval and NO host behind them.

        For a builder that may write persona, instructions and context scope only.
        """
        return cls((), MappingProxyType({}), MappingProxyType({}), host=False)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RoleFacts:
        """The facts of a mapping of the frozen shape; ``ValueError`` if malformed."""
        if not isinstance(data, Mapping):
            raise _bad("source", "must be a mapping of facts")
        return read_facts(data)

    @classmethod
    def from_json(cls, path: str | os.PathLike[str]) -> RoleFacts:
        """The names of a data-only role file (format and refusals: ``role_file``).

        ``ValueError`` for a file that cannot be read or is not valid.
        """
        from .role_file import read_role_file  # lazy: role_file imports this module

        return read_role_file(path).facts


def _bad(what: str, problem: str) -> ValueError:
    return ValueError(f"role catalog facts: {what} {problem}")


def _flag(where: str, name: str, value: object, *, nullable: bool) -> Any:
    if value is None and nullable:
        return None
    if not isinstance(value, bool):
        allowed = "a boolean or null" if nullable else "a boolean"
        raise _bad(f"{where} flag {name!r}", f"must be {allowed}")
    return value


def read_facts(source: object) -> RoleFacts:
    """The one normaliser of catalog facts.

    ``source`` is an object with ``facts()`` (a ``RoleCatalog``, a ``RoleFacts``) or
    a mapping of the facts shape. Fails closed with ``ValueError`` naming the part.
    """
    host = True
    if isinstance(source, RoleFacts):
        # read again, never trusted as built: a hand-made instance is as untrusted as a
        # host's dict (the result is an equal, validated, read-only copy)
        host = source.host
        if not isinstance(host, bool):
            raise _bad("RoleFacts", "is malformed")
        try:
            source = source.facts()
        except (AttributeError, TypeError):
            raise _bad("RoleFacts", "is malformed") from None
    raw = source
    if not isinstance(source, Mapping):
        facts = getattr(source, "facts", None)
        if not callable(facts):
            raise _bad(
                "source",
                "must be an object with a facts() method or a mapping of facts",
            )
        raw = facts()
    if not isinstance(raw, Mapping):
        raise _bad("facts()", "must return a mapping")
    missing = [key for key in _FACT_KEYS if key not in raw]
    if missing:
        raise _bad("top-level key", f"{missing[0]!r} is missing")
    unknown = sorted(str(key) for key in raw if key not in _FACT_KEYS)
    if unknown:
        raise _bad("top-level key", f"{unknown[0]!r} is not part of the shape")
    connections = raw["connections"]
    if isinstance(connections, str) or not isinstance(connections, Iterable):
        raise _bad("'connections'", "must be a list of names")
    names = tuple(connections)
    if not all(isinstance(name, str) for name in names):
        raise _bad("'connections'", "must hold only strings")
    for position, name in enumerate(names, 1):
        _check_name(_NAME, "connection", position, name)
    tools_in, approvals_in = raw["tools"], raw["approvals"]
    if not isinstance(tools_in, Mapping):
        raise _bad("'tools'", "must be a mapping of tool name to flags")
    if not isinstance(approvals_in, Mapping):
        raise _bad("'approvals'", "must be a mapping of approval name to mode")
    tools: dict[str, ToolFacts] = {}
    for position, (tool, flags) in enumerate(tools_in.items(), 1):
        if not isinstance(tool, str) or not isinstance(flags, Mapping):
            raise _bad("'tools'", "must map a string name to a mapping of flags")
        _check_name(_TOOL_NAME, "tool", position, tool)
        where = f"tool {tool!r}"
        lacking = [name for name in _TOOL_FLAGS if name not in flags]
        if lacking:
            raise _bad(where, f"lacks the flag {lacking[0]!r}")
        extra = sorted(str(name) for name in flags if name not in _TOOL_FLAGS)
        if extra:
            raise _bad(where, f"has the unknown flag {extra[0]!r}")
        tools[tool] = ToolFacts(
            _flag(
                where, "requires_approval", flags["requires_approval"], nullable=False
            ),
            _flag(where, "read_only", flags["read_only"], nullable=True),
            _flag(where, "open_world", flags["open_world"], nullable=True),
        )
    approvals: dict[str, str] = {}
    for position, (name, mode) in enumerate(approvals_in.items(), 1):
        if not isinstance(name, str) or mode not in _APPROVAL_MODES:
            raise _bad(f"approval {name!r}", f"must have a mode of {_APPROVAL_MODES}")
        _check_name(_NAME, "approval", position, name)
        approvals[name] = mode
    return RoleFacts(
        names, MappingProxyType(tools), MappingProxyType(approvals), host=host
    )


def _check_name(rule: re.Pattern[str], kind: str, position: int, name: str) -> None:
    """``ValueError`` unless *name* is one a role can carry (the loader's pattern).

    The refusal names the kind and the 1-based position and never quotes the name,
    which failed the character set it would have to be quoted from.
    """
    if not rule.fullmatch(name):
        raise _bad(
            f"{kind} name no. {position}",
            f"must match {rule.pattern} (as a role's name does)",
        )


def _listed(names: Iterable[str]) -> str:
    """Up to ``_NAMES_SHOWN`` names, sorted and quoted, for a fix."""
    shown = sorted(set(names))
    text = ", ".join(f"'{name}'" for name in shown[:_NAMES_SHOWN])
    if len(shown) > _NAMES_SHOWN:
        text += f" and {len(shown) - _NAMES_SHOWN} more"
    return text or "none"


def _nature(tool: ToolFacts) -> str:
    """How a tool that is not read-only is worded: side-effecting, or only unannotated."""
    if tool.read_only is False:
        return "side-effecting (not read-only)"
    return "unannotated (it does not say whether it only reads)"


def _role_findings(name: str, role: Any, facts: RoleFacts) -> list[CheckFinding]:
    found: list[CheckFinding] = []
    model = getattr(role, "model", None)
    if model is not None and model not in facts.connections:
        found.append(
            CheckFinding(
                "error",
                "role-connection-unknown",
                "",
                f"role '{name}' names connection '{model}', which the host catalog "
                "does not have",
                f"set model to a connection of the catalog ({_listed(facts.connections)}) "
                "or remove it",
                name,
                model,
            )
        )
    approval = getattr(role, "approval", None)
    mode: str | None = None
    approval_unknown = approval is not None and approval not in facts.approvals
    if approval_unknown:
        found.append(
            CheckFinding(
                "error",
                "role-approval-unknown",
                "",
                f"role '{name}' names approval '{approval}', which the host catalog "
                "does not have",
                f"set approval to an approval of the catalog ({_listed(facts.approvals)}) "
                "or remove it",
                name,
                str(approval),
            )
        )
    elif approval is not None:
        mode = facts.approvals[approval]
        if getattr(role, "tools", None) is None:
            found.append(
                CheckFinding(
                    "error",
                    "role-approval-without-tools",
                    "",
                    f"role '{name}' names approval '{approval}' and lists no tools, so "
                    "the approval would replace the host's own for every tool the host holds",
                    "list the tools the approval is for in tools (it gates only those), or "
                    "remove approval from the role",
                    name,
                    str(approval),
                )
            )
    for tool_name in getattr(role, "tools", None) or ():
        tool = facts.tools.get(tool_name)
        if tool is None:
            found.append(
                CheckFinding(
                    "error",
                    "role-tool-unknown",
                    "",
                    f"role '{name}' lists tool '{tool_name}', which the host catalog "
                    "does not have",
                    f"remove '{tool_name}' from tools or register it in the host's tool "
                    f"registry (the catalog has {_listed(facts.tools)})",
                    name,
                    tool_name,
                )
            )
            continue
        if approval_unknown:
            continue  # what the approval would cover cannot be known: said once, above
        if tool.requires_approval and mode in (None, ROLE_APPROVAL_MODE_NONE):
            found.append(
                CheckFinding(
                    "error",
                    "role-flagged-tool-no-approval",
                    "",
                    f"role '{name}' holds tool '{tool_name}', which requires approval, and "
                    + (
                        "the role names no approval"
                        if mode is None
                        else f"approval '{approval}' has mode none and approves nothing"
                    ),
                    "set approval to a catalog approval that asks for flagged tools "
                    f"({_listed(n for n, m in facts.approvals.items() if m != ROLE_APPROVAL_MODE_NONE)}), "
                    f"or remove '{tool_name}' from tools",
                    name,
                    tool_name,
                )
            )
            continue
        if tool.read_only is True or (
            mode == ROLE_APPROVAL_MODE_FLAGGED and tool.requires_approval
        ):
            continue
        if mode is None:
            gate = "no approval gates it"
        elif mode == ROLE_APPROVAL_MODE_NONE:
            gate = f"approval '{approval}' has mode none and approves nothing"
        # A `policy` approval is host-decided and never proof of cover, so this stays a warning; the mode is derived from the object, never declared.
        elif mode == ROLE_APPROVAL_MODE_POLICY:
            gate = (
                f"approval '{approval}' is a policy, so whether it asks is host-decided "
                "and this check cannot prove it covers the tool"
            )
        else:
            gate = (
                f"approval '{approval}' asks only for tools that require approval, and "
                f"'{tool_name}' does not"
            )
        found.append(
            CheckFinding(
                "warning",
                "role-side-effect-unapproved",
                "",
                f"role '{name}' holds tool '{tool_name}', which is {_nature(tool)}, and "
                f"{gate}",
                f"name an approval for the role that asks before '{tool_name}' runs, or "
                f"remove '{tool_name}' from tools"
                + (
                    ""
                    if tool.read_only is False
                    else f"; if '{tool_name}' only reads, annotate it read_only in the "
                    "host registry"
                ),
            )
        )
    return found


def _call_states(
    definition: Any, roles: Mapping[str, Any]
) -> dict[str, tuple[Any, Any]]:
    """``{state id: (role, call config)}`` of the call states that wear a role of the table."""
    calls: dict[str, tuple[Any, Any]] = {}
    for sid, state in getattr(definition, "states", {}).items():
        name = getattr(state, "role", None)
        spec = kind_of(state)
        if name is not None and name in roles and spec.name == "call":
            calls[sid] = (roles[name], getattr(state, str(spec.config_field)))
    return calls


def _held(role: Any, facts: RoleFacts) -> list[tuple[str, ToolFacts]]:
    """The tools of ``role`` the catalog knows (an unknown name is another finding)."""
    return [
        (name, facts.tools[name])
        for name in getattr(role, "tools", None) or ()
        if name in facts.tools
    ]


def _taint_sources(
    definition: Any, roles: Mapping[str, Any], facts: RoleFacts
) -> dict[str, tuple[str, Any]]:
    """``{state id: (open-world tool, call config)}`` of the call states whose returns
    are text from outside: the state applies such a tool or wears a role that holds one."""
    sources: dict[str, tuple[str, Any]] = {}
    worn = _call_states(definition, roles)
    for sid, state in getattr(definition, "states", {}).items():
        spec = kind_of(state)
        if spec.name != "call":
            continue
        config = getattr(state, str(spec.config_field))
        own = facts.tools.get(config.target) if config.target else None
        if own is not None and own.open_world is True:
            sources[sid] = (config.target, config)
        elif sid in worn:
            reaching = [
                n for n, t in _held(worn[sid][0], facts) if t.open_world is True
            ]
            if reaching:
                sources[sid] = (reaching[0], config)
    return sources


def _taint_findings(definition: Any, facts: RoleFacts) -> list[CheckFinding]:
    roles = getattr(definition, "roles", None) or {}
    calls = _call_states(definition, roles)
    states = getattr(definition, "states", {})
    found: list[CheckFinding] = []
    for source, (reaching, source_call) in _taint_sources(
        definition, roles, facts
    ).items():
        targets = dict.fromkeys(
            edge.target_state
            for edge in getattr(states[source], "transitions", None) or []
        )
        for target in targets:
            if target not in calls:
                continue
            target_role, target_call = calls[target]
            acting = [
                (n, t) for n, t in _held(target_role, facts) if t.read_only is not True
            ]
            shared = sorted(set(source_call.returns) & set(target_call.input_reads))
            if not acting or not shared:
                continue
            keys = ", ".join(f"'{key}'" for key in shared)
            held = " and ".join(f"tool '{n}', which is {_nature(t)}" for n, t in acting)
            names = ", ".join(f"'{n}'" for n, _ in acting)
            unannotated = [f"'{n}'" for n, t in acting if t.read_only is None]
            found.append(
                CheckFinding(
                    "warning",
                    "role-taint",
                    target,
                    f"state '{source}' runs with open-world tool '{reaching}' and "
                    f"returns {keys}, which state '{target}' takes as input while its role "
                    f"holds {held}: text from outside can steer "
                    "that tool (direct edges only, a longer path is not checked)",
                    f"do not hand {keys} to state '{target}', or remove {names} from the "
                    "tools of its role (an approval on that role does not clear this note)"
                    + (
                        f"; if {', '.join(unannotated)} only reads, annotate "
                        f"{'it' if len(unannotated) == 1 else 'each'} read_only in the host "
                        "registry"
                        if unannotated
                        else ""
                    ),
                )
            )
    return found


def catalog_findings(definition: Any, facts: object) -> list[CheckFinding]:
    """The catalog rules over every role of a LOADED definition, in table order.

    ``facts`` is any source ``read_facts`` accepts (``ValueError`` when malformed).
    A ``None`` field of a role names nothing, and ``tools`` ``None`` keeps the
    host's binding and is not judged. ``[]`` with no ``roles`` table.

    Errors: ``role-connection-unknown``, ``role-tool-unknown``,
    ``role-approval-unknown``, ``role-flagged-tool-no-approval`` and
    ``role-approval-without-tools`` (an approval gates only the tools the role
    LISTS). They set ``CheckFinding.role`` and ``.subject``, which the engine
    reads to refuse the same defect. Warnings: ``role-side-effect-unapproved`` and
    ``role-taint`` (an open-world call state hands a key to a call state whose
    role holds a tool that is not read-only; DIRECT edges only, so its absence is
    no proof).
    """
    catalog = read_facts(facts)
    roles = getattr(definition, "roles", None) or {}
    if not roles or not catalog.host:  # no host catalog: nothing the host could lack
        return []
    found: list[CheckFinding] = []
    for name, role in roles.items():
        found += _role_findings(name, role, catalog)
    found += _taint_findings(definition, catalog)
    return list(dict.fromkeys(found))
