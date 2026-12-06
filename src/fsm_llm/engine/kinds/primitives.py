"""The primitive seam of the engine: a ``ToolRegistry`` as targets of the ``call`` kind.

Layer ``engine`` (plan 31d45e86, step 6, D-003: tools and executables are ONE namespace). A tool
is a primitive: a ``call`` state may name it by id like an executable. ``import fsm_llm`` loads
this module, and it imports neither ``fsm_llm.tools`` nor ``fsm_llm.policy`` (the laziness pin of
``tests/test_fsm_llm_regression/test_import_laziness.py``): a tool source is reached through the
duck-typed ``ToolSource`` Protocol, the same seam as ``check_targets``. The mounting side (the
``ToolExecutable`` and the overlay of ``ExecutableRegistry``) lives in ``engine.executables``,
which the engine peers below it may not import.

Interface contract:

- ``ToolSource`` (a Protocol): the five members of a ``ToolRegistry`` this seam uses: ``get(name)``
  (raises for an unknown name), ``list_tools()``, ``subset(names)``, ``execute(tool_call)`` and
  ``name in source``. ``check_tools(value)``: ``None`` or an object with those callables, returned
  as is; anything else raises ``TypeError``. The one check of ``API(tools=)``,
  ``FSMManager(tools=)``, ``MessagePipeline(tools=)`` and ``RunContext(tools=)``.
- ``check_approver(value)``: ``None`` or an object that provides the four members of a
  ``fsm_llm.policy.HumanInTheLoop`` the call form reads (``requires_approval`` and
  ``request_approval`` callables, ``has_approval_policy`` and ``has_approval_callback``), returned
  as is; anything else raises ``TypeError``. The one check of ``API(approver=)`` (plan 31d45e86
  step 8; deliberately not a ``RunContext`` field: an executable's context carries no approver): duck-typed, so ``import fsm_llm`` loads no
  policy layer. The approver is host authority and never a context value: see
  ``engine/api/primitive_approval.py``.
- ``tools_for(tools, roles)``: the ONE source of a pipeline. ``tools`` checked; the catalog's own
  registry (``roles.tools``) is the default when ``tools`` is ``None``; two DIFFERENT objects raise
  ``ValueError`` (one source).
- ``tool_id_problem(name)``: ``None`` for a tool name that is also a valid executable id, else
  the sentence that says why not (a leading ``_`` or ``-``, a character the id rule refuses, a
  name over ``EXECUTABLE_ID_MAX_LENGTH``). ``mount_problems(tools)``: one sentence per tool of the
  source that cannot be an executable id, plus one per pair that differs only in case (the
  namespace is case-insensitive). ``describe_tool(definition) -> ToolShape`` (frozen: ``name``,
  ``inputs``, ``optional_inputs``, ``requires_approval``, ``template_identity``) is the ONE reading
  of a ``ToolDefinition`` as an executable contract; the template identity is the
  ``canonical_digest`` of the definition's claims and ``fsm_llm`` version, never of the function.
- ``primitive_of(tools, name) -> ResolvedPrimitive | None``: ``None`` for a name the source lacks
  or a tool that cannot be an id; never raises for a miss.
- ``ToolTargets(tools)``: a one-purpose resolver for a bare ``API(tools=)``. ``resolve_target`` is
  always ``None`` (a tool is never a frame), ``resolve_primitive`` answers from the LIVE source (a
  tool registered after construction is found), ``subset(names)`` is the narrowing op (a new
  ``ToolTargets`` over ``ToolRegistry.subset``), ``tools`` the source.
- ``targets_with_tools(targets, tools)``: ``targets`` when set, else ``ToolTargets(tools)`` when
  *tools* is set, else ``None``. ``resolve_primitive(resolver, tools, name, *,
  conversation_id=None)``: the answer of the resolver when it is a ``PrimitiveResolver`` and has
  one, else of the source; ``None`` for no such tool; ``NameCollisionError`` (namespace
  ``executables``) when the name is a tool AND the resolver also resolves it as a target. A
  mounted ``ExecutableRegistry`` additionally refuses an id that differs only in case.
- ``tool_source(resolver, tools)``: the source a primitive is RUN on: *tools* when set, else the
  tools a mounted ``ExecutableRegistry`` resolver holds (``mounted_tools``), else ``None``.
- ``primitive_input_problem(tools, name, values) -> str | None``: ``None`` when the input *values*
  (parameter name to value) fit the parameter schema of the tool *name* (every required parameter
  present; when the schema lists properties, no parameter outside them; each value of the declared
  JSON ``type`` and, when listed, ``enum``), else one sentence naming the parameter and never the
  value. ``None`` for a source that does not hold the tool (the run then fails closed by itself).
  The check is made at the decision, so a value that cannot fit never reaches the tool.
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

__all__ = [
    "PRIMITIVE_KIND",
    "PRIMITIVE_VERSION",
    "ToolShape",
    "ToolSource",
    "ToolTargets",
    "check_approver",
    "check_tools",
    "describe_tool",
    "mount_problems",
    "primitive_input_problem",
    "primitive_of",
    "resolve_primitive",
    "targets_with_tools",
    "tool_id_problem",
    "tool_source",
    "tools_for",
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
    from fsm_llm.__version__ import __version__
    from fsm_llm.core.definitions.executable_instance import canonical_digest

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
            "fsm_llm": __version__,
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


def targets_with_tools(
    targets: TargetResolver | None, tools: ToolSource | None
) -> TargetResolver | None:
    """*targets* when set, else a ``ToolTargets`` over *tools* when set, else ``None``."""
    if targets is not None or tools is None:
        return targets
    resolver: TargetResolver = ToolTargets(tools)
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
