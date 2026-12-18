"""The primitive seam of the engine: a ``ToolRegistry`` as targets of the ``call`` kind.

Tools and executables are ONE namespace: a tool is a primitive, and a ``call`` state names it
by id like an executable. ``import fsm_llm`` loads this module, so it imports neither
``fsm_llm.tools`` nor ``fsm_llm.policy`` (``test_import_laziness.py``): a tool source is
reached through the duck-typed ``ToolSource`` Protocol. The mounting side (``ToolExecutable``
and the overlay of ``ExecutableRegistry``) lives in ``engine.executables``, which the engine
peers below it may not import.

Interface contract:

- ``ToolSource`` (a Protocol): the five members of a ``ToolRegistry`` this seam uses:
  ``get(name)`` (raises for an unknown name), ``list_tools()``, ``subset(names)``,
  ``execute(tool_call)`` and ``name in source``. ``check_tools(value)``: ``None`` or an object
  with those callables, returned as is, else ``TypeError``; the one check of ``tools=`` on
  ``API``, ``FSMManager``, ``MessagePipeline`` and ``RunContext``.
- ``check_approver(value)``: ``None`` or an object with the four members of a
  ``fsm_llm.policy.HumanInTheLoop`` the call form reads (``requires_approval`` and
  ``request_approval`` callables, ``has_approval_policy`` and ``has_approval_callback``),
  returned as is, else ``TypeError``; the one check of ``API(approver=)``. The approver is host
  authority, never a context value and deliberately not a ``RunContext`` field (an
  executable's context carries no approver); see ``engine/api/primitive_approval.py``.
- ``tools_for(tools, roles)``: the ONE source of a pipeline: ``tools``, else the catalog's own
  registry (``roles.tools``); two DIFFERENT objects raise ``ValueError``.
- ``tool_id_problem(name)``: ``None`` for a tool name that is also a valid executable id, else
  the sentence that says why not. ``mount_problems(tools)``: one sentence per tool that cannot
  be an executable id, plus one per pair that differs only in case (the namespace is
  case-insensitive).
- ``describe_tool(definition) -> ToolShape``: the ONE reading of a ``ToolDefinition`` as an
  executable contract. The template identity is the ``canonical_digest`` of the definition's
  claims and the fixed ``IDENTITY_FORMAT``, never of the function or the package version.
- ``primitive_of(tools, name) -> ResolvedPrimitive | None``: ``None`` for a name the source
  lacks or a tool that cannot be an id; never raises for a miss.
- ``ToolTargets(tools)``: the resolver of a bare ``API(tools=)``. ``resolve_target`` is always
  ``None`` (a tool is never a frame), ``resolve_primitive`` answers from the LIVE source (a
  tool registered after construction is found), ``subset(names)`` is a new ``ToolTargets``
  over ``tools.subset``.
- ``with_private_tools(private, resolver, tools) -> ToolSource | None``: the source of a run
  whose CODE owns private primitives (``GraphExecutable(tools=)``, the reasoning host).
  ``private`` ``None`` returns *tools* unchanged. Else the shared side is
  ``tool_source(resolver, tools)``, and the result answers each private name from *private* and
  every other name from the shared side (``private`` itself when there is none); a call goes to
  the registry that owns the name, so its own ``execute`` rules apply. ``NameCollisionError``
  (namespace ``executables``) when a private name is already a shared tool, a mounted tool or a
  frame target of *resolver*. A tool registered LATER under a private name never takes its
  place.
- ``frame_targets(tools)``: the resolver of a program frame (``kinds/frames.py``): its own
  tools are its only targets.
- ``narrow_scope(resolver, tools, allow, *, frames=False)``: the ``(resolver, tools)`` of a frame
  bound to the names of *allow*: primitives outside *allow* resolve to nothing and the source
  holds only the names of *allow* it already held, so the result is never wider than what it
  narrows (an empty *allow* gives no tool). Frame targets are narrowed too only with ``frames``:
  an evaluated graph's allow-list bounds executables, a role's ``tools`` do not.
- ``targets_with_tools(targets, tools)``: ``targets`` when set, else ``ToolTargets(tools)``
  when *tools* is set, else ``None``.
- ``resolve_primitive(resolver, tools, name, *, conversation_id=None)``: the answer of the
  resolver when it is a ``PrimitiveResolver`` and has one, else of the source; ``None`` for no
  such tool; ``NameCollisionError`` (namespace ``executables``) when the source's tool name is
  also a target the resolver resolves. A mounted ``ExecutableRegistry`` additionally refuses an
  id that differs only in case.
- ``primitive_or_none(resolver, tools, name, *, conversation_id=None)``: ``resolve_primitive``
  with a ``NameCollisionError`` read as no primitive (the one fail-closed reading of a name that
  is both a tool and an executable, shared by the ``call`` and ``parallel`` kinds).
- ``needs_approval(source, name, primitive)``: whether the tool *name* is flagged
  (``requires_approval``) on the tool *source* it will RUN on or on the resolved *primitive*:
  either one says so (fail closed). A resolver's mount and ``tools=`` can hold two different
  tools of one name, and the flag of the one that does not run must never clear the one that does.
- ``tool_source(resolver, tools)``: the source a primitive is RUN on: *tools*, else the tools a
  mounted ``ExecutableRegistry`` resolver holds (``mounted_tools``), else ``None``.
- ``primitive_input_problem(tools, name, values) -> str | None``: ``None`` when the input
  *values* fit the parameter schema of the tool *name* (every required parameter present; no
  parameter outside the listed properties, when it lists any; each value of the declared JSON
  ``type`` and ``enum``), else one sentence naming the parameter and never the value. ``None``
  for a source that does not hold the tool (the run then fails closed by itself). Checked at
  the decision, so a value that cannot fit never reaches the tool.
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
    is_primitive_resolver,
)
from fsm_llm.logging import logger

__all__ = [
    "PRIMITIVE_KIND",
    "PRIMITIVE_VERSION",
    "ToolShape",
    "ToolSource",
    "ToolTargets",
    "check_approver",
    "check_tools",
    "describe_tool",
    "frame_targets",
    "mount_problems",
    "mount_tools_into",
    "narrow_scope",
    "needs_approval",
    "primitive_input_problem",
    "primitive_of",
    "primitive_or_none",
    "resolve_primitive",
    "targets_with_tools",
    "tool_id_problem",
    "tool_source",
    "tools_for",
    "with_private_tools",
]

#: The executable kind of a mounted tool, and its one version.
PRIMITIVE_KIND = "primitive"
PRIMITIVE_VERSION = "1"

_ID_RULE = re.compile(EXECUTABLE_ID_PATTERN)
_SOURCE_MEMBERS = ("get", "list_tools", "subset", "execute", "__contains__")


@runtime_checkable
class ToolSource(Protocol):
    """The part of a ``ToolRegistry`` the engine reads. See the module docstring."""

    def get(self, name: str) -> Any: ...

    def list_tools(self) -> list[Any]: ...

    def subset(self, names: Iterable[str]) -> Any: ...

    def execute(self, tool_call: Any, *, gated: bool = False) -> Any: ...

    def __contains__(self, name: str) -> bool: ...


def check_tools(tools: Any) -> ToolSource | None:
    """Return *tools* when it is ``None`` or a tool source, else raise ``TypeError``."""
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
    """Return *approver* when it is ``None`` or a ``HumanInTheLoop``-shaped object, else raise ``TypeError``."""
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
    """Why *name* cannot be an executable id, or ``None`` (see the module docstring)."""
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
            "digit: a leading underscore or hyphen cannot be mounted; rename the tool)"
        )
    return None


def mount_problems(tools: ToolSource) -> list[str]:
    """One sentence per tool of *tools* that cannot be mounted (see the module docstring)."""
    problems: list[str] = []
    cased: dict[str, str] = {}
    for definition in tools.list_tools():
        name = definition.name
        if (problem := tool_id_problem(name)) is not None:
            problems.append(problem)
            continue
        first = cased.setdefault(name.casefold(), name)
        if first != name:
            problems.append(
                f"tool {name!r} differs only in case from tool {first!r}: executable ids "
                "are case-insensitive, rename one"
            )
    return problems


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
    """The contract and identity of a tool definition (the one reading, see the module docstring)."""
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
            "kind": PRIMITIVE_KIND,
            "id": definition.name,
            "version": PRIMITIVE_VERSION,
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


class ToolTargets:
    """A resolver whose only targets are the tools of a source. See the module docstring."""

    def __init__(self, tools: ToolSource) -> None:
        self.tools = tools

    def resolve_target(
        self, target_id: str, *, conversation_id: str | None = None
    ) -> ResolvedTarget | None:
        """Always ``None``: a tool is never a frame."""
        return None

    def resolve_primitive(
        self, target_id: str, *, conversation_id: str | None = None
    ) -> ResolvedPrimitive | None:
        """The primitive of the live source for *target_id*, or ``None``."""
        return primitive_of(self.tools, target_id)

    def subset(self, names: Iterable[str]) -> ToolTargets:
        """A narrowed resolver over ``tools.subset(names)``; an unknown name raises."""
        return ToolTargets(self.tools.subset(names))


class _NoTargets:
    """A resolver that resolves nothing."""

    def resolve_target(
        self, target_id: str, *, conversation_id: str | None = None
    ) -> ResolvedTarget | None:
        return None

    def resolve_primitive(
        self, target_id: str, *, conversation_id: str | None = None
    ) -> ResolvedPrimitive | None:
        return None


def frame_targets(tools: ToolSource | None) -> TargetResolver:
    """The resolver of a frame that names its own *tools* and nothing else."""
    resolver: TargetResolver = _NoTargets() if tools is None else ToolTargets(tools)
    return resolver


class _NarrowedTargets:
    """A resolver that answers only the primitives of *allow*; frames pass through unless it
    narrows them too."""

    def __init__(
        self, inner: TargetResolver | None, allow: frozenset[str], frames: bool
    ) -> None:
        self._inner = inner
        self._allow = allow
        self._frames = frames

    def resolve_target(
        self, target_id: str, *, conversation_id: str | None = None
    ) -> ResolvedTarget | None:
        if self._inner is None or (self._frames and target_id not in self._allow):
            return None
        return self._inner.resolve_target(target_id, conversation_id=conversation_id)

    def resolve_primitive(
        self, target_id: str, *, conversation_id: str | None = None
    ) -> ResolvedPrimitive | None:
        if target_id not in self._allow or not is_primitive_resolver(self._inner):
            return None
        return self._inner.resolve_primitive(target_id, conversation_id=conversation_id)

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
    """The resolver and tool source of a frame narrowed to the names of *allow*."""
    source = tool_source(resolver, tools)
    narrowed = (
        None
        if source is None
        else source.subset([n for n in sorted(allow) if n in source])
    )
    return _NarrowedTargets(resolver, allow, frames), narrowed


def targets_with_tools(
    targets: TargetResolver | None, tools: ToolSource | None
) -> TargetResolver | None:
    """*targets* when set, else a ``ToolTargets`` over *tools* when set, else ``None``."""
    if targets is not None or tools is None:
        return targets
    resolver: TargetResolver = ToolTargets(tools)
    return resolver


def mount_tools_into(
    resolver: TargetResolver | None, tools: ToolSource | None
) -> TargetResolver | None:
    """Mount *tools* into *resolver* when it can hold them, and return the resolver.

    The one-namespace step (plan 2026-12-18 D-008): a resolver that owns tools (an
    ``ExecutableRegistry``, through ``mount_tools``) then CARRIES them, so the resolver a ``call``
    state reads and a run's ``RunContext.registry`` are one object and a name resolves and runs
    through one source. *tools* ``None`` returns *resolver*; a resolver with no ``mount_tools``
    (a plain ``TargetResolver``) is returned unchanged and keeps its tool source beside it, as
    before. A tool set the resolver cannot mount (a name that cannot be an executable id, a name
    that is both a tool and an executable) is NOT mounted: the resolver is returned unchanged and
    the tool source stays beside it, exactly as before, with one WARNING. Never mounts ``None``.
    """
    if tools is None or resolver is None:
        return resolver
    mount = getattr(resolver, "mount_tools", None)
    if not callable(mount):
        return resolver
    try:
        mount(tools)
    except (NameCollisionError, ValueError) as error:
        logger.warning(
            f"tools are not mounted into the resolver (kept beside it): "
            f"{type(error).__name__}: {error}"
        )
        return resolver
    return resolver


def resolve_primitive(
    resolver: TargetResolver | None,
    tools: ToolSource | None,
    name: str,
    *,
    conversation_id: str | None = None,
) -> ResolvedPrimitive | None:
    """The primitive *name* resolves to through *resolver* or *tools*, or ``None``."""
    if is_primitive_resolver(resolver):
        found = resolver.resolve_primitive(name, conversation_id=conversation_id)
        if found is not None:
            return found
    if tools is None:
        return None
    found = primitive_of(tools, name)
    if found is None:
        return None
    if (
        resolver is not None
        and resolver.resolve_target(name, conversation_id=conversation_id) is not None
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


# DECISION plan-2026-12-08T223831-e2f26d0e/D-050
# The approval flag is judged on the source a tool RUNS on as well as on the resolved primitive.
# Do NOT read it from the resolver's answer alone (a mount of `targets=` and `tools=` can hold two
# tools of one name, and the unflagged one cleared the flagged one that ran), do NOT let a flag on
# either side be cleared by the other, and do NOT refuse the two-registry configuration at
# construction (hosts mount the registry they also pass). A source that cannot answer (`in` or `get`
# raises) counts as FLAGGED: a lazy source may raise for a tool it can still run, so an unreadable
# flag is a refusal, never a pass (D-054). See decisions.md D-050 and D-054.
def needs_approval(source: ToolSource, name: str, primitive: ResolvedPrimitive) -> bool:
    """Whether the tool *name* is flagged on *source* (what runs) or on *primitive* (what resolved).

    Contract: ``True`` when the resolved primitive is flagged, when *source* holds the name and its
    definition is flagged, and when *source* cannot say (``in`` or ``get`` raises: fail closed).
    ``False`` for a name *source* does not hold. Never raises."""
    if primitive.requires_approval:
        return True
    try:
        if name not in source:
            return False  # not a tool of this source: the run fails by itself
        return bool(getattr(source.get(name), "requires_approval", False))
    except Exception:  # unreadable: treat it as flagged
        return True


def tool_source(
    resolver: TargetResolver | None, tools: ToolSource | None
) -> ToolSource | None:
    """The source a primitive is run on (see the module docstring)."""
    if tools is not None:
        return tools
    # a class-level property, as `is_primitive_resolver` reads a method: a mock has none
    if isinstance(getattr(type(resolver), "mounted_tools", None), property):
        mounted: ToolSource | None = getattr(resolver, "mounted_tools", None)
        return mounted
    return None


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
    """Why *values* do not fit the parameter schema of the tool *name*, or ``None``."""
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


# DECISION plan-2026-12-08T223831-e2f26d0e/D-014
# A private primitive stays in its own registry and the run's source is a union that dispatches by
# name, private first. Do NOT copy both sides into one new ToolRegistry (the shared side's own
# `execute` rules, retry, cache and cut, would be lost), do NOT let a shared or mounted tool or an
# executable of the same name win or merely warn (the body's step would run someone else's code),
# and do NOT take the private names from the document. See decisions.md D-014.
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
    """The tool source of a run with *private* primitives (see the module docstring)."""
    if private is None:
        return tools
    shared = tool_source(resolver, tools)
    for definition in private.list_tools():
        name = definition.name
        taken = shared is not None and name in shared
        if not taken and resolver is not None:
            taken = (
                resolve_primitive(resolver, None, name) is not None
                or resolver.resolve_target(name) is not None
            )
        if taken:
            raise NameCollisionError(
                f"{name!r} is a private primitive of this run and also a tool or an "
                "executable given to it: one name, one thing",
                namespace="executables",
                name=name,
            )
    return private if shared is None else _PrivateTools(private, shared)
