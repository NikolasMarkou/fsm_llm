"""``CodeBackedExecutable``: the base of an executable whose body is code, not a file.

The package that owns the code subclasses this base, implements ``execute`` and
registers its instances through the ``executable_sources`` namespace, so the engine
imports no extension package. ``STOP_ERRORS`` and ``stop_of`` are the one rule for what
a stopped run reports, read by the FSM-body run too.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from fsm_llm.aio import run_sync
from fsm_llm.core.codes import Lifecycle, Reason, Status
from fsm_llm.core.definitions import LLMResponseError, RunBudgetExceededError
from fsm_llm.core.definitions.executable import (
    Capability,
    Contract,
    InstantiationError,
    Requires,
)
from fsm_llm.core.definitions.executable_instance import (
    IDENTITY_FORMAT,
    canonical_digest,
    render_inputs,
)
from fsm_llm.core.results import Identity, RunResult
from fsm_llm.engine.context import RunCancelledError, RunContext
from fsm_llm.llm.failures import reason_of_llm_error

from .protocol import NonResumableMixin, check_input_keys, require_callables

__all__ = [
    "STOP_ERRORS",
    "CodeBackedExecutable",
    "CodeBackedInstance",
    "cause_chain",
    "stop_of",
]

_CAUSE_HOPS = 8

#: The errors that stop a run with a result instead of raising out of it.
STOP_ERRORS = (RunCancelledError, RunBudgetExceededError, LLMResponseError)


def stop_of(
    error: RunCancelledError | RunBudgetExceededError | LLMResponseError,
    context: RunContext,
) -> tuple[Status, Reason, dict[str, Any]]:
    """The status, reason and ``detail`` facts of a run that *error* stopped.

    *error* is one of ``STOP_ERRORS`` itself (a caller that reads causes walks
    ``cause_chain``). A provider failure gives the error's type only: a provider message
    can carry text a log should not.
    """
    if isinstance(error, RunCancelledError):
        return Status.ABORTED, Reason.CANCELLED, {}
    if isinstance(error, RunBudgetExceededError):
        facts = {
            "budget": error.budget,
            "limit": error.limit,
            "steps_done": error.steps_done,
            **context.ledger_detail(error),
        }
        return Status.ABORTED, Reason.BUDGET_SPENT, facts
    return Status.FAILED, reason_of_llm_error(error), {"error": type(error).__name__}


def cause_chain(error: BaseException) -> Iterator[BaseException]:
    """``error`` then its ``__cause__`` chain, outermost first, at most eight deep. For
    an executable that maps a stop wrapped by the code it runs; never reads
    ``__context__``."""
    current: BaseException | None = error
    for _ in range(_CAUSE_HOPS + 1):
        if current is None:
            return
        yield current
        current = current.__cause__


class CodeBackedExecutable(NonResumableMixin, ABC):
    """A template whose body is code.

    ``impl`` is the dotted name of the code (a claim of the code revision, never of
    behaviour). ``template_identity`` is a digest of kind, id, version, impl, contract
    and requires: it never depends on a caller's task or the package version.
    ``requires.callables`` names the host objects a run REQUIRES and
    ``optional_callables`` those it reads when present, both looked up in
    ``RunContext.callables``; ``optional_inputs`` are input keys a caller may give
    beside the declared ones. A subclass maps its own errors to results (``stopped``);
    what ``execute`` raises propagates.
    """

    def __init__(
        self,
        *,
        id: str,
        kind: str,
        impl: str,
        contract: Contract,
        requires: Requires | None = None,
        capabilities: Sequence[Capability] = (),
        optional_inputs: Sequence[str] = (),
        optional_callables: Sequence[str] = (),
        version: str = "1",
    ) -> None:
        self.id = id
        self.kind = kind
        self.version = version
        self.impl = impl
        self.contract = contract
        self.requires = requires if requires is not None else Requires()
        self.capabilities: list[Capability] = list(capabilities)
        self.lifecycle = Lifecycle.BUILTIN
        self.optional_inputs = tuple(optional_inputs)
        self.optional_callables = tuple(optional_callables)
        self.template_identity: str = canonical_digest(
            {
                "kind": kind,
                "id": id,
                "version": version,
                "impl": impl,
                "contract": contract.model_dump(mode="json"),
                "fsm_llm": IDENTITY_FORMAT,
                "requires": self.requires.model_dump(mode="json"),
            }
        )

    @abstractmethod
    async def execute(
        self,
        inputs: Mapping[str, Any],
        objects: Mapping[str, Any],
        context: RunContext,
        identity: Identity,
    ) -> RunResult:
        """Run the code once. The checks of ``CodeBackedInstance.arun`` have passed."""

    def instantiate(
        self,
        options: Mapping[str, Any] | None = None,
        variables: Mapping[str, str] | None = None,
    ) -> CodeBackedInstance:
        """The runnable instance; a code-backed body takes no option and no variable."""
        if options or variables:
            raise InstantiationError(
                f"executable {self.id!r} is code-backed and takes no options or "
                "variables (a pattern file declares them)"
            )
        return CodeBackedInstance(self, {"options": {}, "variables": {}}, None)

    def run(
        self, inputs: Mapping[str, Any], *, context: RunContext | None = None
    ) -> RunResult:
        """The default instance's run, driven with no event loop."""
        return run_sync(self.arun(inputs, context=context))

    def stopped(
        self,
        status: Status,
        reason: Reason | None,
        identity: Identity,
        **detail: Any,
    ) -> RunResult:
        """A result for a run that did not finish ``ok`` (``detail`` gains the kind)."""
        return RunResult(
            status=status,
            reason=reason,
            detail={"kind": self.kind, **detail},
            identity=identity,
        )

    def _resolve_objects(self, context: RunContext) -> dict[str, Any]:
        registry = context.callables
        required = list(self.requires.callables)
        require_callables(self.id, required, registry)
        if registry is None:
            return {}
        objects = {name: registry.resolve(name) for name in required}
        for name in self.optional_callables:
            if name not in objects and name in registry:
                objects[name] = registry.resolve(name)
        return objects


@dataclass(frozen=True, eq=False)
class CodeBackedInstance:
    """One run's view of a code-backed executable. Never retained by a registry."""

    executable: CodeBackedExecutable
    record: Mapping[str, Any]
    instance_identity: str | None

    def run(
        self, inputs: Mapping[str, Any], *, context: RunContext | None = None
    ) -> RunResult:
        """The sync name of ``arun``, driven with no event loop."""
        return run_sync(self.arun(inputs, context=context))

    async def arun(
        self, inputs: Mapping[str, Any], *, context: RunContext | None = None
    ) -> RunResult:
        """Check, resolve, then await the hook ``execute``.

        In order, before any model call: an undeclared or internal-prefixed input key is
        a ``ValueError``; a missing declared input is ``failed/inputs_missing``; an
        unresolved ``requires.callables`` name raises ``ExecutableError``; a set cancel
        token is ``aborted/cancelled``; a spent ``context.budget`` is
        ``aborted/budget_spent``.
        """
        owner = self.executable
        context = RunContext() if context is None else context
        inputs = render_inputs(owner.contract, inputs, optional=owner.optional_inputs)
        check_input_keys(
            owner.id, inputs, {*owner.contract.inputs, *owner.optional_inputs}
        )
        identity = Identity(
            template_identity=owner.template_identity,
            instance_identity=self.instance_identity,
        )
        missing = [key for key in owner.contract.inputs if key not in inputs]
        if missing:
            return owner.stopped(
                Status.FAILED, Reason.INPUTS_MISSING, identity, missing=missing
            )
        objects = owner._resolve_objects(context)
        try:
            context.cancel.raise_if_cancelled()
        except RunCancelledError:
            return owner.stopped(Status.ABORTED, Reason.CANCELLED, identity)
        # a spent shared ledger refuses the run before any model call
        if spent := context.ledger_detail():
            return owner.stopped(Status.ABORTED, Reason.BUDGET_SPENT, identity, **spent)
        return await owner.execute(inputs, objects, context, identity)
