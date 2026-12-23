"""The target resolver of the ``call`` kind: how a state names something to run by id.

The engine layers below ``engine.executables`` and ``engine.context`` import neither, so the
call executor and ``settle`` reach a registry only through the ``TargetResolver`` Protocol
defined here, injected as ``API(targets=)`` or ``RunContext.registry``.

A primitive target (a tool) is a SEPARATE answer, ``ResolvedPrimitive``, not a second mode of
``ResolvedTarget``, so no frame consumer ever holds a target with nothing to push. A
code-backed ``pattern`` has no FSM body to push, so a ``call`` state naming one ends
``failed/push_failed``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Protocol, TypeGuard, runtime_checkable

from fsm_llm.core.definitions import FSMDefinition, FSMError, Role, State

if TYPE_CHECKING:  # `frames` imports this module through `primitives`
    from .frames import FrameProgram

__all__ = [
    "EvalScope",
    "TARGET_MODE_FRAME",
    "TARGET_MODE_PRIMITIVE",
    "TARGET_MODE_SPAWN",
    "PrimitiveResolver",
    "ResolvedPrimitive",
    "ResolvedTarget",
    "RoleBinding",
    "TargetResolver",
    "check_targets",
    "is_primitive_resolver",
    "non_frame_kind",
    "role_binding",
    "tighter",
]

#: The one mode of a resolved target: a child FSM pushed as a frame of the parent's stack.
TARGET_MODE_FRAME = "frame"
#: The mode of a primitive target: a tool applied in place, with no frame and no run.
TARGET_MODE_PRIMITIVE = "primitive"
#: The mode of a spawning call (``call.spawn``): the target runs as a run of its own under the
#: ``Runner`` and the parent moves on; ``spawn_run.py`` applies it.
TARGET_MODE_SPAWN = "spawn"


@dataclass(frozen=True)
class ResolvedTarget:
    """What a resolver answers for a target id: the definition to push and its identities.

    - ``definition``: the ``FSMDefinition`` the stack pushes, unchanged (its ``fsm_id`` is the
      digest a restore checks).
    - ``template_identity``, ``instance_identity``: the digest of the executable (``None``
      when the resolver has none) and of this instantiation.
    - ``returns``: the target's OWN output map, parent key to child key, kept as a read-only
      copy. A call that declares no ``returns`` merges every non-None child value of this
      map; a declared ``returns`` is the whole rule.
    - ``inputs``, ``outputs``: the names the target's contract declares. An output, or a child
      key of ``returns``, that is not in ``inputs`` is not handed to the child.
    - ``program``: what a code-bound target adds to its frame. With one, ``definition`` only
      names the target and the program builds what is pushed.
    - ``answer_key``: the child key the output ``answer`` of a ``returns`` reads.
    """

    definition: FSMDefinition
    template_identity: str | None
    instance_identity: str | None
    mode: str = TARGET_MODE_FRAME
    returns: Mapping[str, str] | None = None
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    program: FrameProgram | None = None
    answer_key: str | None = None

    def __post_init__(self) -> None:
        if self.mode != TARGET_MODE_FRAME:
            raise ValueError(
                f"a resolved target has the one mode {TARGET_MODE_FRAME!r}, got {self.mode!r}"
            )
        if self.returns is not None:
            if not all(
                isinstance(parent, str) and isinstance(child, str)
                for parent, child in self.returns.items()
            ):
                raise TypeError("ResolvedTarget.returns must map str keys to str keys")
            object.__setattr__(self, "returns", MappingProxyType(dict(self.returns)))


@runtime_checkable
class TargetResolver(Protocol):
    """Resolves a target id to the definition a call pushes.

    ``None`` means "resolves to nothing a frame can push" (an unknown id, a kind that is never
    a frame, a body that does not instantiate). An implementation never raises for a miss,
    never loads a module by the id and keeps no instance. ``conversation_id`` is the
    conversation of the frame that asks, for a resolver that routes per conversation.
    """

    def resolve_target(
        self, target_id: str, *, conversation_id: str | None = None
    ) -> ResolvedTarget | None: ...


# Do NOT widen `resolve_target` to answer a primitive and do NOT put a placeholder definition in
# one: every frame consumer would hold a value with no `definition`. A consumer picks the
# primitive branch by asking `resolve_primitive`, and the frame answer of a tool is always `None`.
@dataclass(frozen=True)
class ResolvedPrimitive:
    """What a primitive resolver answers for a tool name: its identity and its input names.

    ``inputs`` are the REQUIRED parameter names of the tool's schema, ``optional_inputs`` the
    others. ``requires_approval`` is read from the tool definition. ``executable`` is the
    ``ToolExecutable`` a mounted registry answers with (``None`` from ``ToolTargets``).
    ``mode`` is the constant ``TARGET_MODE_PRIMITIVE``.
    """

    name: str
    template_identity: str
    inputs: tuple[str, ...] = ()
    optional_inputs: tuple[str, ...] = ()
    requires_approval: bool = False
    executable: Any = None
    mode: str = field(default=TARGET_MODE_PRIMITIVE, init=False)


@runtime_checkable
class PrimitiveResolver(Protocol):
    """Resolves a tool name to a ``ResolvedPrimitive``.

    ``None`` is "no such tool" (never raises for a miss); ``NameCollisionError`` for a name
    that is both a tool and an executable.
    """

    def resolve_primitive(
        self, target_id: str, *, conversation_id: str | None = None
    ) -> ResolvedPrimitive | None: ...


def is_primitive_resolver(obj: object) -> TypeGuard[PrimitiveResolver]:
    """Whether *obj* is a ``PrimitiveResolver``: ``resolve_primitive`` is defined on its CLASS.

    ``False`` for ``None``, a mock (its methods live on the instance) and an object that
    forwards names through ``__getattr__`` (define the method on the class)."""
    return callable(getattr(type(obj), "resolve_primitive", None))


def non_frame_kind(resolver: object, target_id: str) -> str | None:
    """The kind (``"pattern"``) of an executable *resolver* knows under
    *target_id* that is never a frame, else ``None``.

    Reads ``non_frame_kind`` off the CLASS of *resolver*; never raises, a failing resolver
    answers ``None``. Used only to name the refusal of a ``call`` to such a target."""
    method = getattr(type(resolver), "non_frame_kind", None)
    if not callable(method):
        return None
    try:
        kind = method(resolver, target_id)
    except Exception:
        return None
    return kind if isinstance(kind, str) else None


def check_targets(targets: Any) -> TargetResolver | None:
    """Return *targets* when it is ``None`` or a resolver, else raise ``TypeError``.

    The one check of ``targets=`` on ``API``, ``FSMManager`` and ``MessagePipeline`` and of
    ``RunContext(registry=)``.
    """
    if targets is None:
        return None
    if not callable(getattr(targets, "resolve_target", None)):
        raise TypeError(
            "targets must provide resolve_target(target_id, *, conversation_id=None) "
            f"(a TargetResolver, for example an ExecutableRegistry), got {type(targets).__name__}"
        )
    resolver: TargetResolver = targets
    return resolver


@dataclass(frozen=True)
class EvalScope:
    """What a frame under an evaluated graph may reach (``engine/api/eval_run.py``).

    The pipeline narrows the frame's resolver and tool source to ``allow`` (tool and
    executable names); every frame pushed from inside inherits it. ``depth`` counts the
    evaluated graphs nested around and including it. ``digest`` is the digest of the graph
    value for the evaluated frame itself and ``None`` for a frame pushed from inside one.
    ``lost`` marks a frame a restore rebuilt that the value in the parent's context no longer
    proves: it resolves nothing and ``settle`` pops it ``failed/run_lost``.
    """

    allow: frozenset[str]
    depth: int
    digest: str | None = None
    lost: bool = False

    def inherited(self) -> EvalScope:
        """The scope of a frame pushed from inside this one: the same bound, no digest."""
        return replace(self, digest=None)


@dataclass(frozen=True)
class RoleBinding:
    """The role a ``call`` state wears: its name in the roles table and the ``Role`` itself."""

    name: str
    role: Role


def role_binding(state: State, roles: Mapping[str, Role]) -> RoleBinding | None:
    """The role *state* wears, read from *roles* (the table of the PARENT's own definition).

    ``None`` when ``state.role`` is ``None``. A name the table lacks raises ``FSMError`` naming
    the state and the role; nothing falls back silently. Never reads a record or a context, so
    a forged ``call_result`` selects nothing.
    """
    name = state.role
    if name is None:
        return None
    role = roles.get(name)
    if role is None:
        raise FSMError(
            f"state '{state.id}' names role '{name}', which the roles table does not hold",
            {"state_id": state.id, "role": name},
        )
    return RoleBinding(name, role)


def tighter(own: Any, other: Any) -> Any:
    """The smaller of two optional limits; ``None`` is no limit (so one set value wins, and two
    ``None`` stay ``None``). A role may only make a budget smaller, never larger."""
    limits = [limit for limit in (own, other) if limit is not None]
    return min(limits) if limits else None
