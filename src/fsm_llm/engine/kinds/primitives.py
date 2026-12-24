"""The primitive seam of the engine: a ``ToolRegistry`` as targets of the ``call`` kind.

Tools and executables are ONE namespace: a tool is a primitive, and a ``call`` state names it
by id like an executable. ``import fsm_llm`` loads this module, so it imports neither
``fsm_llm.tools`` nor ``fsm_llm.policy``: a tool source is reached through the duck-typed
``ToolSource`` Protocol.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from fsm_llm.core.definitions.limits import (
    EXECUTABLE_ID_MAX_LENGTH,
    EXECUTABLE_ID_PATTERN,
)
from fsm_llm.core.names import NameCollisionError
from fsm_llm.engine.kinds.targets import (
    ResolvedPrimitive,
    ResolvedTarget,
    TargetResolver,
    non_frame_kind,
)

__all__ = [
    "ToolShape",
    "ToolSource",
    "check_approver",
    "check_tools",
    "describe_tool",
    "NoTargets",
    "narrow_scope",
    "needs_approval",
    "primitive_input_problem",
    "primitive_of",
    "primitive_or_none",
    "resolve_primitive",
    "targets_with_tools",
    "tool_id_problem",
    "tools_for",
    "with_private_tools",
]

#: The kind and the one version in the identity of a tool (a digest: never change them).
_IDENTITY_KIND = "primitive"
_IDENTITY_VERSION = "1"

_ID_RULE = re.compile(EXECUTABLE_ID_PATTERN)
_SOURCE_MEMBERS = ("get", "list_tools", "subset", "execute", "__contains__")


@runtime_checkable
class ToolSource(Protocol):
    """The part of a ``ToolRegistry`` the engine reads; ``get`` raises for an unknown name."""

    def get(self, name: str) -> Any: ...

    def list_tools(self) -> list[Any]: ...

    def subset(self, names: Iterable[str]) -> Any: ...

    def execute(self, tool_call: Any, *, gated: bool = False) -> Any: ...

    def __contains__(self, name: str) -> bool: ...


def check_tools(tools: Any) -> ToolSource | None:
    """Return *tools* when it is ``None`` or a tool source, else raise ``TypeError``.

    The one check of ``tools=`` on ``API``, ``FSMManager``, ``MessagePipeline`` and
    ``RunContext``.
    """
    if tools is None:
        return None
    if not all(callable(getattr(tools, name, None)) for name in _SOURCE_MEMBERS):
        raise TypeError(
            "tools must be a ToolRegistry or provide get, list_tools, subset, execute and "
            f"`in`, got {type(tools).__name__}"
        )
    source: ToolSource = tools
    return source


_APPROVER_CALLABLES = ("requires_approval", "request_approval")
_APPROVER_FLAGS = ("has_approval_policy", "has_approval_callback")


def check_approver(approver: Any) -> Any:
    """Return *approver* when it is ``None`` or a ``HumanInTheLoop``-shaped object, else raise
    ``TypeError``.

    The one check of ``API(approver=)``. The approver is host authority: never a context
    value and deliberately not a ``RunContext`` field.
    """
    if approver is None:
        return None
    if not all(callable(getattr(approver, name, None)) for name in _APPROVER_CALLABLES):
        raise TypeError(
            "approver must be a HumanInTheLoop or provide requires_approval and "
            f"request_approval, got {type(approver).__name__}"
        )
    if not all(hasattr(approver, name) for name in _APPROVER_FLAGS):
        raise TypeError(
            "approver must provide has_approval_policy and has_approval_callback, got "
            f"{type(approver).__name__}"
        )
    return approver


def tools_for(tools: Any, roles: Any) -> ToolSource | None:
    """The one tool source of a pipeline: *tools*, else the catalog's registry; two objects refuse."""
    source = check_tools(tools)
    from_catalog = check_tools(getattr(roles, "tools", None))
    if source is not None and from_catalog is not None and source is not from_catalog:
        raise ValueError(
            "tools= and the RoleCatalog's tools are two different registries: give one "
            "source (pass tools=catalog.tools, or leave tools unset)"
        )
    return source if source is not None else from_catalog


def tool_id_problem(name: str) -> str | None:
    """The sentence that says why the tool *name* cannot be an executable id, or ``None``."""
    if not isinstance(name, str) or not name:
        return f"tool name {name!r} is not a name"
    if len(name) > EXECUTABLE_ID_MAX_LENGTH:
        return (
            f"tool {name!r} is longer than the executable id limit "
            f"({EXECUTABLE_ID_MAX_LENGTH} characters)"
        )
    if not _ID_RULE.fullmatch(name):
        return (
            f"tool {name!r} is not a valid executable id (an id starts with a letter or a "
            "digit, never an underscore or a hyphen; rename the tool)"
        )
    return None


@dataclass(frozen=True)
class ToolShape:
    """A ``ToolDefinition`` read as an executable contract (``describe_tool``)."""

    name: str
    inputs: tuple[str, ...]
    optional_inputs: tuple[str, ...]
    requires_approval: bool
    template_identity: str


def _jsonable(value: Any) -> Any:
    return json.loads(json.dumps(value, default=str))


def describe_tool(definition: Any) -> ToolShape:
    """The ONE reading of a ``ToolDefinition`` as an executable contract.

    The template identity is the ``canonical_digest`` of the definition's claims and the
    fixed ``IDENTITY_FORMAT``, never of the function or the package version.
    """
    # the digest recipe is a lazy core module: nothing at `import fsm_llm` loads it
    from fsm_llm.core.definitions.executable_instance import (
        IDENTITY_FORMAT,
        canonical_digest,
    )

    schema = definition.parameter_schema
    properties = schema.get("properties") if isinstance(schema, Mapping) else None
    names = (
        tuple(n for n in properties if isinstance(n, str))
        if isinstance(properties, Mapping)
        else ()
    )
    required_raw = schema.get("required") if isinstance(schema, Mapping) else None
    required = set(required_raw) if isinstance(required_raw, list | tuple) else set()
    annotations = getattr(definition, "annotations", None)
    dump: Callable[..., Any] | None = getattr(annotations, "model_dump", None)
    identity = canonical_digest(
        {
            "kind": _IDENTITY_KIND,
            "id": definition.name,
            "version": _IDENTITY_VERSION,
            "description": definition.description,
            "parameters": _jsonable(schema),
            "annotations": dump(mode="json") if dump is not None else {},
            "requires_approval": bool(definition.requires_approval),
            "timeout_seconds": definition.timeout_seconds,
            "fsm_llm": IDENTITY_FORMAT,
        }
    )
    return ToolShape(
        name=definition.name,
        inputs=tuple(n for n in names if n in required),
        optional_inputs=tuple(n for n in names if n not in required),
        requires_approval=bool(definition.requires_approval),
        template_identity=identity,
    )


def primitive_of(tools: ToolSource, name: str) -> ResolvedPrimitive | None:
    """The primitive answer for the tool *name* of *tools*, or ``None`` (never raises for a miss)."""
    if not isinstance(name, str) or tool_id_problem(name) is not None:
        return None
    try:
        definition = tools.get(name)
    except Exception:  # ToolNotFoundError of a ToolRegistry: not a tool of this source
        return None
    shape = describe_tool(definition)
    return ResolvedPrimitive(
        name=shape.name,
        template_identity=shape.template_identity,
        inputs=shape.inputs,
        optional_inputs=shape.optional_inputs,
        requires_approval=shape.requires_approval,
    )


class NoTargets:
    """The resolver of a bare ``API(tools=)`` and of a frame that names its own tools: no
    executable at all, and a tool is never a frame."""

    def resolve_target(
        self, target_id: str, *, conversation_id: str | None = None
    ) -> ResolvedTarget | None:
        return None


class _NarrowedTargets:
    """A resolver that answers only the frames of *allow*."""

    def __init__(self, inner: TargetResolver | None, allow: frozenset[str]) -> None:
        self._inner = inner
        self._allow = allow

    def resolve_target(
        self, target_id: str, *, conversation_id: str | None = None
    ) -> ResolvedTarget | None:
        if self._inner is None or target_id not in self._allow:
            return None
        return self._inner.resolve_target(target_id, conversation_id=conversation_id)

    def non_frame_kind(self, target_id: str) -> str | None:
        method = getattr(type(self._inner), "non_frame_kind", None)
        return method(self._inner, target_id) if callable(method) else None


def narrow_scope(
    resolver: TargetResolver | None,
    tools: ToolSource | None,
    allow: frozenset[str],
    *,
    frames: bool = False,
) -> tuple[TargetResolver | None, ToolSource | None]:
    """The resolver and tool source of a frame narrowed to the names of *allow*.

    The source holds only the names of *allow* it already held, so the result is never wider than what it narrows (an empty
    *allow* gives no tool). Frame targets are narrowed too only with ``frames``: an
    evaluated graph's allow-list bounds executables, a role's ``tools`` do not.
    """
    narrowed = (
        None
        if tools is None
        else tools.subset([n for n in sorted(allow) if n in tools])
    )
    return (_NarrowedTargets(resolver, allow) if frames else resolver), narrowed


def targets_with_tools(
    targets: TargetResolver | None, tools: ToolSource | None
) -> TargetResolver | None:
    """*targets* when set, else ``NoTargets`` when *tools* is set, else ``None``."""
    return NoTargets() if targets is None and tools is not None else targets


def resolve_primitive(
    resolver: TargetResolver | None,
    tools: ToolSource | None,
    name: str,
    *,
    conversation_id: str | None = None,
) -> ResolvedPrimitive | None:
    """The tool *name* of *tools* as a primitive, or ``None``.

    Raises ``NameCollisionError`` (namespace ``executables``) when the tool name is also an
    executable *resolver* knows.
    """
    if tools is None:
        return None
    found = primitive_of(tools, name)
    if found is None:
        return None
    if resolver is not None and (
        resolver.resolve_target(name, conversation_id=conversation_id) is not None
        or non_frame_kind(resolver, name) is not None
    ):
        raise NameCollisionError(
            f"{name!r} is both a tool and an executable: one name, one thing",
            namespace="executables",
            name=name,
        )
    return found


def primitive_or_none(
    resolver: TargetResolver | None,
    tools: ToolSource | None,
    name: str,
    *,
    conversation_id: str | None = None,
) -> ResolvedPrimitive | None:
    """``resolve_primitive``, with a name that is both a tool and an executable read as none."""
    try:
        return resolve_primitive(resolver, tools, name, conversation_id=conversation_id)
    except NameCollisionError:  # fail closed: one name, one thing
        return None


# The approval flag is judged on the source a tool runs on AND on the resolved primitive; neither side clears the other, and an unreadable source counts as flagged.
def needs_approval(source: ToolSource, name: str, primitive: ResolvedPrimitive) -> bool:
    """Whether the tool *name* is flagged on *source* (what runs) or on *primitive* (what resolved).

    ``True`` when the resolved primitive is flagged, when *source* holds the name and its
    definition is flagged, and when *source* cannot say (``in`` or ``get`` raises: fail closed).
    ``False`` for a name *source* does not hold."""
    if primitive.requires_approval:
        return True
    try:
        if name not in source:
            return False  # not a tool of this source: the run fails by itself
        return bool(getattr(source.get(name), "requires_approval", False))
    except Exception:  # unreadable: treat it as flagged
        return True


_JSON_TYPES: dict[str, Callable[[Any], bool]] = {
    "string": lambda v: isinstance(v, str),
    # JSON Schema: a number with no fractional part is an integer (JsonLogic arithmetic yields 15.0)
    "integer": lambda v: (
        (isinstance(v, int) and not isinstance(v, bool))
        or (isinstance(v, float) and v.is_integer())
    ),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "array": lambda v: isinstance(v, (list, tuple)),
    "object": lambda v: isinstance(v, Mapping),
    "null": lambda v: v is None,
}


def primitive_input_problem(
    tools: ToolSource | None, name: str, values: Mapping[str, Any]
) -> str | None:
    """Why *values* do not fit the parameter schema of the tool *name*, or ``None``.

    Checked: required parameters, unknown parameters (when the schema lists properties) and
    the declared JSON ``type`` and ``enum`` of each value. The sentence names the parameter
    and never the value. ``None`` for a source that does not hold the tool: the run then
    fails closed by itself.
    """
    if tools is None:
        return None
    try:
        schema = tools.get(name).parameter_schema
    except Exception:  # not a tool of this source: the run fails closed by itself
        return None
    if not isinstance(schema, Mapping):
        return None
    properties = schema.get("properties")
    properties = properties if isinstance(properties, Mapping) else {}
    required = schema.get("required")
    for parameter in required if isinstance(required, list | tuple) else ():
        if parameter not in values:
            return f"the required parameter {parameter!r} of tool {name!r} is not given"
    for parameter, value in values.items():
        if not properties:
            continue
        declared = properties.get(parameter)
        if declared is None:
            return f"tool {name!r} has no parameter {parameter!r}"
        if not isinstance(declared, Mapping):
            continue
        kind = declared.get("type")
        if (
            isinstance(kind, str)
            and kind in _JSON_TYPES
            and not _JSON_TYPES[kind](value)
        ):
            return f"parameter {parameter!r} of tool {name!r} must be of type {kind}"
        options = declared.get("enum")
        if isinstance(options, list | tuple) and value not in options:
            return f"parameter {parameter!r} of tool {name!r} is not one of its options"
    return None


# A private tool stays in its own registry and wins by name in the union: never copy both sides into one registry, never let a shared name win or merely warn.
class _PrivateTools:
    """The union ``with_private_tools`` returns: a private name never leaves its own registry."""

    def __init__(self, private: ToolSource, shared: ToolSource) -> None:
        self._private = private
        self._shared = shared

    def _owner(self, name: str) -> ToolSource:
        return self._private if name in self._private else self._shared

    def get(self, name: str) -> Any:
        return self._owner(name).get(name)

    def list_tools(self) -> list[Any]:
        shared = self._shared.list_tools()
        return [
            *self._private.list_tools(),
            *(tool for tool in shared if tool.name not in self._private),
        ]

    def subset(self, names: Iterable[str]) -> _PrivateTools:
        wanted = list(names)
        return _PrivateTools(
            self._private.subset([n for n in wanted if n in self._private]),
            self._shared.subset([n for n in wanted if n not in self._private]),
        )

    def execute(self, tool_call: Any, *, gated: bool = False) -> Any:
        owner = self._owner(tool_call.tool_name)
        if gated:
            return owner.execute(tool_call, gated=True)
        return owner.execute(tool_call)

    def __contains__(self, name: str) -> bool:
        return name in self._private or name in self._shared


def with_private_tools(
    private: ToolSource | None,
    resolver: TargetResolver | None,
    tools: ToolSource | None,
) -> ToolSource | None:
    """The tool source of a run whose CODE owns *private* primitives.

    ``private`` ``None`` returns *tools* unchanged. Else each private name is answered from
    *private* and every other name from the shared side; a call goes to the registry that
    owns the name. Raises ``NameCollisionError`` when a private name is already a shared
    tool or an executable *resolver* knows.
    """
    if private is None:
        return tools
    for definition in private.list_tools():
        name = definition.name
        resolve_primitive(resolver, private, name)  # raises for an executable's name
        if tools is not None and name in tools:
            raise NameCollisionError(
                f"{name!r} is a private primitive of this run and also a tool or an "
                "executable given to it: one name, one thing",
                namespace="executables",
                name=name,
            )
    return private if tools is None else _PrivateTools(private, tools)
