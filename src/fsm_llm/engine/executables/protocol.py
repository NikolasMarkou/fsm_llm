"""The executable protocol and its errors.

An *executable* is anything that can be run by id under a ``RunContext``: an FSM-body
document (``GraphExecutable``) or code (``CodeBackedExecutable`` and the adapters of
other packages). ``check_input_keys`` and ``require_callables`` are the one copy of the
two checks every adapter makes before a model call.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any, NoReturn, Protocol, cast, runtime_checkable

from fsm_llm.constants import has_internal_prefix
from fsm_llm.core.codes import Lifecycle
from fsm_llm.core.definitions.executable import (
    Capability,
    Contract,
    ExecutableError,
    Requires,
)
from fsm_llm.core.names import NameRegistry
from fsm_llm.core.results import RunResult
from fsm_llm.engine.context import RunContext

__all__ = [
    "DEFAULT_EXECUTABLE_MAX_STEPS",
    "Executable",
    "ExecutableCollisionError",
    "ExecutableError",
    "ExecutableEvictedError",
    "ExecutableKindError",
    "ExecutableNotFoundError",
    "Instance",
    "check_input_keys",
    "refuse_resume",
    "require_callables",
]

#: The step budget of a run whose ``RunContext`` sets no ``max_steps``: a run is always bounded.
DEFAULT_EXECUTABLE_MAX_STEPS = 100


class ExecutableNotFoundError(ExecutableError):
    """No executable has the id (or the id has no such version)."""


class ExecutableCollisionError(ExecutableError):
    """A second executable claims an ``(id, version)`` that is taken."""


class ExecutableKindError(ExecutableError):
    """The ``kind`` of a document has no adapter in the ``executable_kinds`` namespace."""


class ExecutableEvictedError(ExecutableError):
    """A template identity is neither current nor retained (never loaded, or evicted)."""


@runtime_checkable
class Instance(Protocol):
    """One instantiated executable: a body with its variables filled, runnable.

    ``record`` is the instantiation record ``{"options", "variables"}``;
    ``instance_identity`` is ``None`` when the body has no static instance. Built per
    run, never retained by a registry.
    """

    record: Mapping[str, Any]
    instance_identity: str | None

    def run(
        self, inputs: Mapping[str, Any], *, context: RunContext | None = None
    ) -> RunResult: ...

    async def arun(
        self, inputs: Mapping[str, Any], *, context: RunContext | None = None
    ) -> RunResult: ...


@runtime_checkable
class Executable(Protocol):
    """Something a registry can serve and a runner can run.

    ``template_identity`` is the digest of the canonical envelope, never ``None``.
    ``run`` and ``arun`` return a ``RunResult`` and raise ``ValueError`` for an
    undeclared input key, before any model call. ``resume`` and ``aresume`` continue an
    OPEN run from the event log of *context*; only an FSM-body executable holds a
    continuation, every other kind raises ``ExecutableError``.
    """

    id: str
    kind: str
    version: str
    contract: Contract
    requires: Requires
    capabilities: Sequence[Capability]
    lifecycle: Lifecycle
    template_identity: str

    def instantiate(
        self,
        options: Mapping[str, Any] | None = None,
        variables: Mapping[str, str] | None = None,
    ) -> Instance: ...

    def run(
        self, inputs: Mapping[str, Any], *, context: RunContext | None = None
    ) -> RunResult: ...

    async def arun(
        self, inputs: Mapping[str, Any], *, context: RunContext | None = None
    ) -> RunResult: ...

    def resume(
        self,
        handle: str,
        *,
        context: RunContext | None = None,
        message: str | None = None,
    ) -> RunResult: ...

    async def aresume(
        self,
        handle: str,
        *,
        context: RunContext | None = None,
        message: str | None = None,
    ) -> RunResult: ...


def refuse_resume(executable_id: str, kind: str) -> NoReturn:
    """Raise the ``ExecutableError`` of a kind that holds no continuation."""
    raise ExecutableError(
        f"executable {executable_id!r} (kind {kind!r}) holds no continuation: only a run of an "
        "FSM-body executable that stopped to wait can be resumed",
        details={"executable": executable_id, "kind": kind},
    )


class NonResumableMixin:
    """``arun``, ``resume`` and ``aresume`` of an executable that holds no continuation.

    Listed before any base that can resume, so that these are the ones found.
    """

    async def arun(
        self, inputs: Mapping[str, Any], *, context: RunContext | None = None
    ) -> RunResult:
        """The default instance's run."""
        result: RunResult = (
            await cast(Any, self).instantiate().arun(inputs, context=context)
        )
        return result

    def resume(
        self,
        handle: str,
        *,
        context: RunContext | None = None,
        message: str | None = None,
    ) -> RunResult:
        """Refused: the executable holds no continuation (``ExecutableError``)."""
        refuse_resume(cast(Any, self).id, cast(Any, self).kind)

    async def aresume(
        self,
        handle: str,
        *,
        context: RunContext | None = None,
        message: str | None = None,
    ) -> RunResult:
        """Refused: the executable holds no continuation (``ExecutableError``)."""
        refuse_resume(cast(Any, self).id, cast(Any, self).kind)


def check_input_keys(
    executable_id: str, inputs: Mapping[str, Any], allowed: Collection[str]
) -> None:
    """``ValueError`` for an input key not in *allowed* or with an internal prefix."""
    if undeclared := sorted(str(k) for k in inputs if k not in allowed):
        raise ValueError(
            f"executable {executable_id!r} declares no input {undeclared}; "
            f"declared: {sorted(allowed)}"
        )
    if internal := sorted(str(k) for k in inputs if has_internal_prefix(str(k))):
        raise ValueError(
            f"inputs {internal} use a reserved prefix: a caller input is data, "
            "never an engine key"
        )


def require_callables(
    executable_id: str, required: Sequence[str], registry: NameRegistry[Any] | None
) -> None:
    """``ExecutableError`` naming the *required* names that *registry* (or ``None``) lacks."""
    absent = [n for n in required if registry is None or n not in registry]
    if absent:
        raise ExecutableError(
            f"executable {executable_id!r} needs the callables {absent}, which the run "
            "context does not supply (RunContext.callables)",
            details={"executable": executable_id, "unresolved": absent},
        )
