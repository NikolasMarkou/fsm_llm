"""The target resolver of the ``call`` kind: how a state names something to run by id.

Layer ``engine`` (plan baa37f40, step 10, D-021, roadmap E3.2). The engine layers below
``engine.executables`` and ``engine.context`` import neither (contract ``engine peers import no
executables or run context`` of ``.importlinter``), so the call executor and settle reach a
registry only through the ``TargetResolver`` Protocol defined here and injected as
``API(targets=)`` (or, for the nested ``API`` of ``FsmInstance.arun``, as
``RunContext.registry``). This module imports ``fsm_llm.core.definitions`` only.

Interface contract:

- ``TargetResolver`` (a runtime-checkable Protocol): ``resolve_target(target_id, *,
  conversation_id=None) -> ResolvedTarget | None``. ``None`` means "resolves to nothing" (an
  unknown id, a kind the frame mode cannot push, a body that does not instantiate): the one
  answer a caller maps to ``failed/unknown_target``. An implementation never raises for a
  miss, never loads a module by the id, and keeps no instance. ``conversation_id`` is the
  root conversation that asks, for a resolver that routes per conversation (the registry
  does not yet).
- ``ResolvedTarget(definition, template_identity, instance_identity, mode="frame", returns=None,
  inputs=(), outputs=())``: frozen. ``definition`` is the ``FSMDefinition`` the stack pushes, unchanged (so its ``fsm_id``
  is the recomputed digest a restore checks). ``template_identity`` is the digest of the
  executable (``None`` when the resolver has none) and ``instance_identity`` the digest of this
  instantiation. ``mode`` has ONE value, ``TARGET_MODE_FRAME``; any other raises ``ValueError``.
  ``returns`` is the target's OWN output map (plan baa37f40 D-030): parent key to child key, the
  shape of ``CallStateConfig.returns``; a strategy's ``results``. ``None`` when the target
  declares none. A call that declares no ``returns`` merges every non-None child value of this
  map; a declared ``returns`` is the whole rule. Stored as a read-only copy; a map that is not
  ``str`` to ``str`` raises ``TypeError``. ``inputs`` and ``outputs`` are the
  names the target's contract declares; one of ``outputs`` or of the child keys of ``returns`` that
  is not in ``inputs`` is not handed to the child.
- ``check_targets(value)``: ``None`` or an object with a callable ``resolve_target``, returned
  as is; anything else raises ``TypeError``. The one check of ``API(targets=)``,
  ``FSMManager(targets=)``, ``MessagePipeline(targets=)`` and ``RunContext(registry=)``.

Primitive mode (plan 31d45e86, step 6, D-018; the one namespace, D-003): a tool of a ``ToolRegistry`` is
a target too. It is a SEPARATE answer, not a second mode of ``ResolvedTarget`` and not a wider
return of ``resolve_target`` (the D-049 reasoning below: no existing ``TargetResolver`` is
widened, no frame consumer ever holds a target with nothing to push).

- ``ResolvedPrimitive(name, template_identity, inputs, optional_inputs, requires_approval,
  executable)``: frozen, the mode is the constant ``TARGET_MODE_PRIMITIVE``. ``inputs`` are the
  REQUIRED parameter names of the tool's schema, ``optional_inputs`` the others,
  ``requires_approval`` is read from the tool definition (a claim here: the gate comes with the
  call kind, steps 7 and 8), ``executable`` is the ``ToolExecutable`` that a mounted registry
  answers with (``None`` from ``ToolTargets``, which has no registry).
- ``PrimitiveResolver`` (a Protocol, one method): ``resolve_primitive(target_id, *,
  conversation_id=None) -> ResolvedPrimitive | None``; ``None`` is "no such tool", never raises for
  a miss, raises ``NameCollisionError`` for a name that is both a tool and an executable.
  ``is_primitive_resolver(obj)`` is the class-level test (a mock is none).
  ``engine.kinds.primitives`` holds the rest of the seam (``ToolSource``, ``ToolTargets``,
  ``resolve_primitive``).

Delegated mode is gone (plan 984b4c50 step 4, D-003): a code-backed ``pattern`` or ``workflow``
has no FSM body to push, so a ``call`` state naming one is refused (``non_frame_kind`` names its kind,
the call ends ``failed/push_failed``). Run such an executable through ``Executable.run``,
``fsm-llm-run`` or the agents.

- ``non_frame_kind(resolver, target_id) -> str | None``: ``"pattern"`` or ``"workflow"`` when the
  resolver knows an executable of that id that is never a frame, else ``None``. Asked only when no
  frame and no tool answered. The method is looked up on the CLASS of the resolver (a mock or a
  ``__getattr__`` proxy answers ``None``) and a raising resolver answers ``None``: it never raises.

- ``RoleBinding(name, role)``: frozen; the role a ``call`` state wears, with its name in the
  definition's table. ``role_binding(state, table)`` is the one place a binding is made: it reads
  ``state.role`` and looks the name up in the roles table of the PARENT's own definition, never in a
  record; ``None`` for a state with no role, ``FSMError`` for a name the table lacks (cannot occur
  after load). No target kind serves a role since delegated mode was removed (Tier B is gone until
  role frames exist): a call that wears one is refused (``failed/push_failed``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Protocol, TypeGuard, runtime_checkable

from fsm_llm.core.definitions import FSMDefinition, FSMError, Role, State

__all__ = [
    "TARGET_MODE_FRAME",
    "TARGET_MODE_PRIMITIVE",
    "PrimitiveResolver",
    "ResolvedPrimitive",
    "ResolvedTarget",
    "RoleBinding",
    "TargetResolver",
    "check_targets",
    "is_primitive_resolver",
    "non_frame_kind",
    "role_binding",
]

#: The one mode of a resolved target: a child FSM pushed as a frame of the parent's stack.
TARGET_MODE_FRAME = "frame"
#: The mode of a primitive target: a tool applied in place, with no frame and no run (plan 31d45e86).
TARGET_MODE_PRIMITIVE = "primitive"


@dataclass(frozen=True)
class ResolvedTarget:
    """What a resolver answers for a target id: the definition to push and its identities."""

    definition: FSMDefinition
    template_identity: str | None
    instance_identity: str | None
    mode: str = TARGET_MODE_FRAME
    returns: Mapping[str, str] | None = None
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()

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
    """Resolves a target id to the definition a call pushes. See the module docstring."""

    def resolve_target(
        self, target_id: str, *, conversation_id: str | None = None
    ) -> ResolvedTarget | None: ...


# Plan 31d45e86 D-018: a primitive (a tool) is a SEPARATE answer with its own one-method Protocol.
# Widening `resolve_target` to `ResolvedTarget | ResolvedPrimitive | None` would hand every frame
# consumer (the call executor, settle, the pop outcome) a value with no `definition`. Do NOT widen
# it, and do NOT put a placeholder definition in a primitive: a consumer picks the primitive branch
# by asking `resolve_primitive`, and the frame answer of a tool is always `None`.
@dataclass(frozen=True)
class ResolvedPrimitive:
    """What a primitive resolver answers for a tool name: its identity and its input names."""

    name: str
    template_identity: str
    inputs: tuple[str, ...] = ()
    optional_inputs: tuple[str, ...] = ()
    requires_approval: bool = False
    executable: Any = None
    mode: str = field(default=TARGET_MODE_PRIMITIVE, init=False)


@runtime_checkable
class PrimitiveResolver(Protocol):
    """Resolves a tool name to a ``ResolvedPrimitive``. See the module docstring."""

    def resolve_primitive(
        self, target_id: str, *, conversation_id: str | None = None
    ) -> ResolvedPrimitive | None: ...


def is_primitive_resolver(obj: object) -> TypeGuard[PrimitiveResolver]:
    """Whether *obj* is a ``PrimitiveResolver``: ``resolve_primitive`` is defined on its CLASS.

    Contract: never raises; ``False`` for ``None``, a mock (its methods live on the instance) and
    an object that forwards names through ``__getattr__`` (define the method on the class)."""
    return callable(getattr(type(obj), "resolve_primitive", None))


def non_frame_kind(resolver: object, target_id: str) -> str | None:
    """The kind (``"pattern"`` or ``"workflow"``) of an executable *resolver* knows under
    *target_id* that is never a frame, else ``None``.

    Contract: reads ``non_frame_kind`` off the CLASS of *resolver* (a mock, a ``__getattr__``
    proxy and a resolver without the method answer ``None``); never raises, a failing resolver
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
    """Return *targets* when it is ``None`` or a resolver, else raise ``TypeError``."""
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
class RoleBinding:
    """The role a ``call`` state wears: its name in the roles table and the ``Role`` itself."""

    name: str
    role: Role


def role_binding(state: State, roles: Mapping[str, Role]) -> RoleBinding | None:
    """The role *state* wears, read from *roles* (the table of the PARENT's own definition).

    Contract: ``None`` when ``state.role`` is ``None`` (one attribute test, nothing read). A name
    the table lacks raises ``FSMError`` naming the state and the role (the loader refuses it, so
    this cannot occur for a loaded definition); nothing falls back silently. Never reads a
    record or a context, so a forged ``call_result`` selects nothing.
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
