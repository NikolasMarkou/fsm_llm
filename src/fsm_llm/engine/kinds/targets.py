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
- ``ResolvedTarget(definition, template_identity, instance_identity, mode="frame", returns=None)``:
  frozen. ``definition`` is the ``FSMDefinition`` the stack pushes, unchanged (so its ``fsm_id``
  is the recomputed digest a restore checks). ``template_identity`` is the digest of the
  executable (``None`` when the resolver has none) and ``instance_identity`` the digest of this
  instantiation. ``mode`` has ONE value, ``TARGET_MODE_FRAME``; any other raises ``ValueError``.
  ``returns`` is the target's OWN output map (plan baa37f40 D-030): parent key to child key, the
  shape of ``CallStateConfig.returns``; a strategy's ``results``. ``None`` when the target
  declares none. A call that declares no ``returns`` merges every non-None child value of this
  map; a declared ``returns`` is the whole rule. Stored as a read-only copy; a map that is not
  ``str`` to ``str`` raises ``TypeError``.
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
  ``is_primitive_resolver(obj)`` is the class-level test (a mock is none), as ``is_run_launcher``.
  ``engine.kinds.primitives`` holds the rest of the seam (``ToolSource``, ``ToolTargets``,
  ``resolve_primitive``).

Delegated mode (plan baa37f40 phase K7, D-049, roadmap E3.2 second half): a code-backed
``pattern`` has no FSM body to push, so it is not a ``ResolvedTarget``.

- ``DelegatedTarget(target_id, kind, executable, template_identity, instance_identity, outputs)``:
  frozen, the mode is the constant ``TARGET_MODE_DELEGATED`` (not a parameter). ``executable`` is
  the code-backed executable (typed ``Any``: this layer imports no ``engine.executables``),
  ``instance_identity`` is ``None`` (a code-backed body has no static instance) and ``outputs``
  the output names its contract declares.
- ``RunLauncher`` (a runtime-checkable Protocol, six methods; one object may be a
  ``TargetResolver`` too, behind the one ``API(targets=)``): ``resolve_run(target_id, *,
  input_keys=(), max_steps=None, conversation_id=None) -> DelegatedTarget | None`` (``None``
  is every refusal, mapped to ``failed/unknown_target``); ``claim(handle, *, conversation_id)
  -> bool`` reserves a minted handle for a conversation in a bounded set (``False``: the host is
  full, mapped to ``failed/push_failed``); ``start(handle, target, inputs, *, conversation_id,
  max_seconds=None, max_steps=None, announce=None) -> bool`` consumes the reservation, calls
  ``announce()`` (the ``run/start`` write) and only then starts the run, returning ``False`` when the
  handle holds no reservation of that conversation (a forged record starts nothing); ``max_steps`` is
  the call's step budget, which the run must honour (an executable that cannot names it in
  ``refused_budgets`` and is refused at resolution, D-055); ``poll(handle, *,
  conversation_id) -> RunPoll | None`` (``None``: the host never saw the handle for that
  conversation); ``cancel(handle, *, conversation_id=None) -> bool``; ``cancel_for(conversation_id)
  -> int`` (every run and reservation of one conversation). A launcher never raises for an
  unknown handle, never nests a manager lock and never calls back into the ``API`` it serves.
- ``RunPoll(finished, result, template_identity=None, instance_identity=None)``: frozen;
  ``result`` is the ``RunResult`` of a finished run, else ``None``; the two identities are those
  the host STARTED the run with (a custom launcher may leave them ``None``), the source of the
  identities of the final record and of ``run/end``, never the public record (D-058).
- ``is_run_launcher(obj)``: the one test of "this resolver is also a launcher": the six methods
  found on the CLASS of ``obj``, so a ``MagicMock`` (whose attributes exist only on the
  instance) is none, while any real implementer is. A proxy that forwards names through
  ``__getattr__`` is no launcher: define the methods on the class (D-058).
- ``DEFAULT_DELEGATED_MAX_SECONDS`` (600.0), ``MAX_DELEGATED_MAX_SECONDS`` (3600.0) and
  ``delegated_seconds(max_seconds)``: the wall-clock bound of a delegated call (the default when the
  call declares none, cut to the cap), the one rule of the executor's ``deadline`` and of the limit
  settle hands the launcher. ``MAX_DELEGATED_RETURN_CHARS`` (8000): the most characters of one value a
  finished run merges into the parent (D-051).

Roles on a delegated call (plan 32019baf, step 15, D-013; design record ``docs/agents_in_fsm.md``,
Tier B): a ``call`` state may wear a role, and the call is then run AS that role.

- ``RoleBinding(name, role)``: frozen; the role a call wears, with its name in the definition's
  table (the name is the label the run's worker logs under). ``role_binding(state, table)`` is the
  one place a binding is made: it reads ``state.role`` and looks the name up in the roles table of
  the PARENT's own definition, never in a record (a forged ``call_result`` selects nothing);
  ``None`` for a state with no role, ``FSMError`` for a name the table lacks (cannot occur after
  load).
- ``RoleRunLauncher`` (a Protocol, ``RunLauncher`` plus two optional keywords): a launcher that
  SERVES roles takes ``role=<RoleBinding>`` and ``roles=<RoleCatalog | None>`` on ``resolve_run``
  and on ``start``, and carries the class attribute ``serves_roles = True``. ``serves_roles(obj)``
  is the one test (the marker on the CLASS, like ``is_run_launcher``, so a mock or a ``__getattr__``
  proxy serves none). The keywords are passed ONLY for a call state that wears a role
  (``role_kwargs``), so a launcher written before roles is called exactly as before; a role call on a
  launcher without the marker ends ``failed/push_failed`` and starts nothing: a role is never
  dropped silently.
- ``ROLE_TARGET_KIND``: the one kind of delegated target a role call serves (``pattern``); a
  frame or a ``workflow`` target under a role is ``push_failed`` at run time (a static one is
  refused at ``API`` construction). ``role_seconds(max_seconds, role)``: the narrower of a call's
  wall-clock bound and the role's ``max_seconds`` (narrow only, never wider).
  ``role_deadline_seconds(max_seconds, binding)``: the ONE order of the wall-clock bound of a role
  call, ``delegated_seconds`` first (the default and the cap), then the narrower of that and the
  role's: the limit settle hands the launcher and the deadline Pass 1 writes into the record, so a
  role can only narrow what a call with no role would get (600 seconds by default), never widen it.
- ``role_refusal(binding, roles) -> Reason | None`` (plan 32019baf step 16): the run-time judgement of
  a role call, asked by Pass 1 and by ``settle`` BEFORE ``resolve_run``. It reads the catalog's
  facts NOW (``roles.facts()``, the live registry: a tool registered after construction counts)
  through the construction rules of ``core.verify.roles.role_errors``, so ``API(roles=)`` and the
  run agree. ``Reason.APPROVAL_REQUIRED`` when the role holds a tool that requires approval and
  names no approval (or one of mode ``none``); ``Reason.PUSH_FAILED`` for any other error (a
  connection, tool or approval the catalog lost) and for facts it cannot read; ``None`` for no
  role, no catalog (the launcher judges that: a role that needs one raises there) or no defect.
  Never raises. The call then ends ``failed`` with that reason, the worker never starts and the
  same turn takes ``on_failure``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Protocol, TypeGuard, runtime_checkable

from fsm_llm.core.codes import Reason
from fsm_llm.core.definitions import FSMDefinition, FSMError, Role, State

if TYPE_CHECKING:  # the result envelope loads on request, never with `import fsm_llm`
    from fsm_llm.core.results import RunResult
    from fsm_llm.engine.roles import RoleCatalog

__all__ = [
    "DEFAULT_DELEGATED_MAX_SECONDS",
    "MAX_DELEGATED_MAX_SECONDS",
    "MAX_DELEGATED_RETURN_CHARS",
    "ROLE_TARGET_KIND",
    "TARGET_MODE_DELEGATED",
    "TARGET_MODE_FRAME",
    "TARGET_MODE_PRIMITIVE",
    "DelegatedTarget",
    "PrimitiveResolver",
    "ResolvedPrimitive",
    "ResolvedTarget",
    "RoleBinding",
    "RoleRunLauncher",
    "RunLauncher",
    "RunPoll",
    "TargetResolver",
    "check_targets",
    "delegated_seconds",
    "is_primitive_resolver",
    "is_run_launcher",
    "role_binding",
    "role_deadline_seconds",
    "role_kwargs",
    "role_refusal",
    "role_seconds",
    "serves_roles",
]

#: The one mode of a resolved target: a child FSM pushed as a frame of the parent's stack.
TARGET_MODE_FRAME = "frame"
#: The mode of a delegated target: a code-backed run on a host thread, polled by the parent.
TARGET_MODE_DELEGATED = "delegated"
#: The mode of a primitive target: a tool applied in place, with no frame and no run (plan 31d45e86).
TARGET_MODE_PRIMITIVE = "primitive"

#: The wall-clock bound of a delegated call that declares no ``max_seconds`` (owner-visible; plan
#: baa37f40 D-051): a delegated call is always bounded, because the parent polls a run it cannot
#: interrupt.
DEFAULT_DELEGATED_MAX_SECONDS = 600.0
#: The cap of ANY delegated ``max_seconds``: a longer one is cut to this (owner-visible, D-051).
MAX_DELEGATED_MAX_SECONDS = 3600.0
#: The most characters of one value a finished delegated run merges into the parent: a text is
#: cut at it (and ends with a marker), a container over it becomes a one-line marker (D-051).
MAX_DELEGATED_RETURN_CHARS = 8_000
#: The one kind of delegated target a role call serves (Tier B, plan 32019baf D-013): a pattern.
#: Spelled here because the engine layers below ``engine.executables`` may not import its kind enum.
ROLE_TARGET_KIND = "pattern"


def delegated_seconds(max_seconds: float | None) -> float:
    """The wall-clock bound of a delegated call: ``max_seconds`` or the default, cut to the cap.

    Contract: ``None`` gives ``DEFAULT_DELEGATED_MAX_SECONDS``; a number above
    ``MAX_DELEGATED_MAX_SECONDS`` gives the cap. The one rule of the executor (the ``deadline``
    of the record) and of settle (the limit handed to the launcher). Never raises for a number.
    """
    seconds = DEFAULT_DELEGATED_MAX_SECONDS if max_seconds is None else max_seconds
    return min(float(seconds), MAX_DELEGATED_MAX_SECONDS)


@dataclass(frozen=True)
class ResolvedTarget:
    """What a resolver answers for a target id: the definition to push and its identities."""

    definition: FSMDefinition
    template_identity: str | None
    instance_identity: str | None
    mode: str = TARGET_MODE_FRAME
    returns: Mapping[str, str] | None = None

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


# DECISION plan-2026-11-23T122249-baa37f40/D-049
# A delegated target is a SEPARATE value type, not a second mode of `ResolvedTarget`. A code-backed
# pattern has no `FSMDefinition` to push, and `ResolvedTarget.definition` is read
# without a guard at every frame site (the push plan of settle, the synthesis executor): do NOT make
# it Optional and do NOT put a placeholder definition in it, a frame consumer must never hold a
# target with nothing to push. The one answer of the frame resolver stays `ResolvedTarget | None`;
# `RunLauncher.resolve_run` is the delegated twin, so no existing `TargetResolver` is widened.
@dataclass(frozen=True)
class DelegatedTarget:
    """What a launcher answers for a target id: the executable to run and its identities."""

    target_id: str
    kind: str
    executable: Any
    template_identity: str
    instance_identity: str | None
    outputs: tuple[str, ...] = ()
    mode: str = field(default=TARGET_MODE_DELEGATED, init=False)


# Plan 31d45e86 D-018: a primitive (a tool) is a SEPARATE answer with its own one-method Protocol,
# as a delegated target is (D-049 above). Widening `resolve_target` to `ResolvedTarget |
# ResolvedPrimitive | None` would hand every frame consumer (the call executor, settle, the
# pop outcome, the role check, `ExecutableTargets`) a value with no `definition`. Do NOT widen it,
# and do NOT put a placeholder definition in a primitive: a consumer picks the primitive branch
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


@dataclass(frozen=True)
class RunPoll:
    """What a poll of a launched run reports: finished or not, and the result once it is."""

    finished: bool
    result: RunResult | None = None
    template_identity: str | None = None
    instance_identity: str | None = None


@runtime_checkable
class RunLauncher(Protocol):
    """Starts and watches delegated runs. See the module docstring."""

    def resolve_run(
        self,
        target_id: str,
        *,
        input_keys: Sequence[str] = (),
        max_steps: int | None = None,
        conversation_id: str | None = None,
    ) -> DelegatedTarget | None: ...

    def claim(self, handle: str, *, conversation_id: str) -> bool: ...

    def start(
        self,
        handle: str,
        target: DelegatedTarget,
        inputs: Mapping[str, Any],
        *,
        conversation_id: str,
        max_seconds: float | None = None,
        max_steps: int | None = None,
        announce: Callable[[], None] | None = None,
    ) -> bool: ...

    def poll(self, handle: str, *, conversation_id: str) -> RunPoll | None: ...

    def cancel(self, handle: str, *, conversation_id: str | None = None) -> bool: ...

    def cancel_for(self, conversation_id: str) -> int: ...


_LAUNCHER_METHODS = ("resolve_run", "claim", "start", "poll", "cancel", "cancel_for")


def is_run_launcher(obj: object) -> TypeGuard[RunLauncher]:
    """Whether *obj* is a ``RunLauncher``: the six methods are defined on its CLASS.

    Contract: never raises; ``False`` for ``None``, for a mock (``MagicMock()``, ``Mock()``,
    ``Mock(spec=...)``: their methods live on the instance) and for an object that forwards names
    through ``__getattr__``. The runtime Protocol check only asks that the attributes exist, which
    every mock satisfies, so every site that takes the delegated branch uses this function."""
    kind = type(obj)
    return all(callable(getattr(kind, name, None)) for name in _LAUNCHER_METHODS)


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
    record or a context: the one source of the role of a delegated call, so a forged
    ``call_result`` selects nothing.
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


@runtime_checkable
class RoleRunLauncher(RunLauncher, Protocol):
    """A ``RunLauncher`` that serves roles: ``role`` and ``roles`` ride ``resolve_run`` and ``start``.

    ``role`` is the ``RoleBinding`` of the call state; ``roles`` is the host's ``RoleCatalog`` (``None``
    when the ``API`` has none: a persona-only role needs none). ``resolve_run`` judges the target
    against the context the role overlays, ``start`` runs it as the role. The class carries
    ``serves_roles = True`` (see ``serves_roles``)."""

    def resolve_run(
        self,
        target_id: str,
        *,
        input_keys: Sequence[str] = (),
        max_steps: int | None = None,
        conversation_id: str | None = None,
        role: RoleBinding | None = None,
        roles: RoleCatalog | None = None,
    ) -> DelegatedTarget | None: ...

    def start(
        self,
        handle: str,
        target: DelegatedTarget,
        inputs: Mapping[str, Any],
        *,
        conversation_id: str,
        max_seconds: float | None = None,
        max_steps: int | None = None,
        announce: Callable[[], None] | None = None,
        role: RoleBinding | None = None,
        roles: RoleCatalog | None = None,
    ) -> bool: ...


# DECISION plan-2026-12-04T145454-32019baf/D-013
# a launcher serves a role only when its CLASS says `serves_roles = True`
# and it is a full launcher; one written before roles, a mock or a `__getattr__` proxy ends the
# call `push_failed` and nothing starts. Do NOT read the marker off the instance and do NOT pass
# `role=` to a launcher without it: a role silently ignored is a claim that does nothing.
def serves_roles(obj: object) -> TypeGuard[RoleRunLauncher]:
    """Whether *obj* is a launcher that serves roles: ``serves_roles`` is ``True`` on its CLASS.

    Contract: never raises; ``False`` for ``None``, a mock, a ``__getattr__`` proxy and any
    launcher written before roles (it needs the marker and the six launcher methods)."""
    return is_run_launcher(obj) and getattr(type(obj), "serves_roles", False) is True


def role_kwargs(
    binding: RoleBinding | None, roles: RoleCatalog | None
) -> dict[str, Any]:
    """The keywords of a role call for ``resolve_run`` and ``start``: ``{}`` with no binding, so
    a call with no role reaches a launcher with exactly the arguments it always had."""
    return {} if binding is None else {"role": binding, "roles": roles}


def role_seconds(
    max_seconds: float | None, binding: RoleBinding | None
) -> float | None:
    """The wall-clock bound of a call under a role: the narrower of *max_seconds* and the role's.

    Contract: narrow only. No binding or a role with no ``max_seconds`` returns *max_seconds*
    unchanged (``None`` stays ``None``); otherwise the smaller of the two numbers present."""
    limit = None if binding is None else binding.role.max_seconds
    if limit is None:
        return max_seconds
    return limit if max_seconds is None else min(max_seconds, limit)


# DECISION plan-2026-12-04T145454-32019baf/D-030
# ONE order for the wall-clock bound of a delegated role call (B-01):
# `delegated_seconds` (default and cap) first, THEN the role narrows it; `settle`, the call
# executor and the launcher all read it here. Do NOT apply the role before the cap, spell a
# second order in a consumer, or let a role widen the call's own `max_seconds`: a role only narrows.
def role_deadline_seconds(
    max_seconds: float | None, binding: RoleBinding | None
) -> float:
    """The wall-clock bound of a delegated call under a role, in ONE order.

    Contract: ``delegated_seconds(max_seconds)`` first (``None`` is the default, a large number
    is cut to the cap), then ``role_seconds`` of that: the role can only NARROW. With no binding
    or a role with no ``max_seconds`` it is exactly ``delegated_seconds(max_seconds)``, so a call
    with no role gets the bound it always had. Never raises for a number.
    """
    seconds = delegated_seconds(max_seconds)
    narrowed = role_seconds(seconds, binding)
    return seconds if narrowed is None else narrowed


def role_refusal(
    binding: RoleBinding | None, roles: RoleCatalog | None
) -> Reason | None:
    """Why a role call must not start, or ``None`` (see the module contract)."""
    if binding is None or roles is None:
        return None
    from fsm_llm.core.verify.roles import role_errors  # lazy: loads the checker once

    try:
        errors = role_errors(binding.name, binding.role, roles.facts())
    except (
        Exception
    ):  # facts the checker cannot read: fail closed, never raise in a turn
        return Reason.PUSH_FAILED
    if not errors:
        return None
    if errors[0].code == "role-flagged-tool-no-approval":
        return Reason.APPROVAL_REQUIRED
    return Reason.PUSH_FAILED
