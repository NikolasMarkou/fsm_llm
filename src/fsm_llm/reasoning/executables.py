"""The reasoning strategies and ``reasoning.solve`` as executables (roadmap E2.4).

``builtin_executables()`` returns ten executables, each a document of ``reasoning/strategies/``:
the nine strategies (ids ``reasoning.<name>``) run by the engine's ``GraphExecutable``, and
``reasoning.solve``, the orchestrator document, run by ``solving.asolve``. ``strategy_registry()``
is a registry of the nine strategies alone: what a solve chooses from. ``fsm_llm.reasoning``
registers ``builtin_executables`` as the ``reasoning`` source of the ``executable_sources``
namespace, so ``ExecutableRegistry().load_sources()`` serves them without the engine importing
this package.

Interface contract:

- ``reasoning.<name>`` (kind ``strategy``, capability ``strategy``, lifecycle ``builtin``): the body
  is ``body.fsm`` of the file, the very FSM a solve pushes (``strategy_files.load_fsm(name)``); the
  declaration is its ``body.strategy`` (aliases, results, solution key). The contract is ONE
  input, ``problem_statement`` (the problem arrives through context, never definition text, so
  the template AND the instance identity do not depend on it), and NO declared output (plan
  baa37f40 D-030): a run returns every non-None key of ``results``, so a refused calculator
  expression returns ``calculation_error_details`` instead of failing the run, and a caller with
  no ``constraints`` runs. The orchestrator hands a pushed strategy its own ``call`` inputs (the
  four problem keys); the contract's inputs do not limit them. All nine run standalone and none
  needs a handler: ``simple_calculator`` carries the private primitive its ``call`` state applies
  (``primitives.private_primitives``, named in ``requires.tools``). The result carries both
  identities.
- ``reasoning.solve`` (kind ``fsm``): inputs ``problem``,
  ``context`` (a mapping, optional) and ``preferred_reasoning_type`` (optional). A run is
  ``solving.asolve`` with the run context (its interface or ``LLM_MODEL``, log, cancel token,
  ledger, limits and tools) over the built-in strategies: ``outputs["final_solution"]`` and
  ``answer`` the same text, ``detail`` with ``reasoning_trace`` and ``summary`` and never the
  context. A ``call`` state of another graph that pushes this document serves the classifier
  and the private primitives itself; without them the solve ends ``failed``.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any, cast

from fsm_llm.core.definitions.executable import ExecutableError
from fsm_llm.core.results import Identity, RunResult
from fsm_llm.core.verify.executable import load_executable
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.executables import Executable, ExecutableRegistry
from fsm_llm.engine.executables.adapters import FsmInstance, GraphExecutable
from fsm_llm.engine.executables.protocol import check_input_keys, refuse_resume

from .constants import SOLVE_ID, ContextKeys
from .primitives import private_primitives
from .solving import asolve
from .strategy_files import STRATEGY_ORDER, load_document, strategy_id

__all__ = [
    "SOLVE_ID",
    "builtin_executables",
    "strategy_builtins",
    "strategy_id",
    "strategy_registry",
]


def _envelope(name: str) -> Any:
    envelope, report = load_executable(load_document(name))
    if envelope is None or not report.is_valid:
        raise ExecutableError(
            f"built-in reasoning document {name!r} is not a valid executable: "
            + "; ".join(report.errors[:5])
        )
    return envelope


def _strategy_executable(name: str) -> GraphExecutable:
    envelope = _envelope(name)
    return GraphExecutable(
        envelope, tools=private_primitives() if envelope.requires.tools else None
    )


#: What ``reasoning.solve`` takes beside the ``problem`` of its input template.
_OPTIONAL = ("context", "preferred_reasoning_type")
#: ``detail`` keys of a solve an executable result does not carry: context and error text.
_PRIVATE_DETAIL = ("final_context", "all_responses", "partial_context", "message")


class _SolveRun(FsmInstance):
    """A run of ``reasoning.solve``: ``asolve``, which fits the graph and keeps its rules."""

    async def arun(
        self,
        inputs: Mapping[str, Any],
        *,
        context: RunContext | None = None,
        seed: Mapping[str, Any] | None = None,
        setup: Any = None,
        finish: Any = None,
        seconds_exempt_states: Collection[str] = (),
        resumable: bool = False,
        handle: str | None = None,
        on_start: Any = None,
    ) -> RunResult:
        if (
            seed is not None
            or setup is not None
            or finish is not None
            or seconds_exempt_states
            or resumable
            or handle is not None
            or on_start is not None
        ):
            raise TypeError(
                "reasoning.solve runs through asolve and takes no seed, setup or finish seam, "
                "no seconds_exempt_states, no handle or on_start and is never resumable (it "
                "owns no continuation)"
            )
        owner = self.executable
        check_input_keys(owner.id, inputs, (*owner.contract.inputs, *_OPTIONAL))
        if "problem" not in inputs:
            raise ValueError(f"executable {owner.id!r} needs the input 'problem'")
        seed = inputs.get("context") or {}
        if not isinstance(seed, Mapping):
            raise ValueError("input 'context' must be a mapping")
        seed = dict(seed)
        preferred = inputs.get("preferred_reasoning_type")
        if preferred is not None:
            if not isinstance(preferred, str):
                raise ValueError("input 'preferred_reasoning_type' must be a str")
            seed[ContextKeys.PREFERRED_REASONING_TYPE] = preferred
        context = RunContext() if context is None else context
        result = await asolve(
            inputs["problem"],
            context=context,
            initial_context=seed,
            max_steps=context.max_steps,
        )
        detail = {
            key: value
            for key, value in result.detail.items()
            if key not in _PRIVATE_DETAIL
        }
        return result.model_copy(
            update={
                "detail": {"kind": owner.kind, **detail},
                "identity": Identity(
                    template_identity=owner.template_identity,
                    instance_identity=self.instance_identity,
                ),
            }
        )


class _SolveDocument(GraphExecutable):
    """``reasoning.solve``: the orchestrator document, run by ``asolve``, never resumable."""

    async def arun(
        self, inputs: Mapping[str, Any], *, context: RunContext | None = None
    ) -> RunResult:
        """The run of ``asolve`` (a solve owns no continuation, plan 9ee64bbc D-004: a stalled
        solve is ``aborted/needs_user_input`` whatever log the context holds)."""
        return await self.instantiate().arun(inputs, context=context)

    def resume(
        self,
        handle: str,
        *,
        context: RunContext | None = None,
        message: str | None = None,
    ) -> RunResult:
        """Refused: a solve holds no continuation (``ExecutableError``)."""
        refuse_resume(self.id, self.kind)

    async def aresume(
        self,
        handle: str,
        *,
        context: RunContext | None = None,
        message: str | None = None,
    ) -> RunResult:
        """Refused: a solve holds no continuation (``ExecutableError``)."""
        refuse_resume(self.id, self.kind)

    def instantiate(
        self,
        options: Mapping[str, Any] | None = None,
        variables: Mapping[str, str] | None = None,
    ) -> FsmInstance:
        run = super().instantiate(options, variables)
        return _SolveRun(self, run.definition, run.record, run.instance_identity)


def builtin_executables() -> list[GraphExecutable]:
    """The nine strategies in ``STRATEGY_ORDER``, then ``reasoning.solve``."""
    envelope = _envelope("orchestrator")
    return [
        *(_strategy_executable(name) for name in STRATEGY_ORDER),
        _SolveDocument(envelope),
    ]


def strategy_registry() -> ExecutableRegistry:
    """A registry holding the nine built-in strategies: the ``TargetResolver`` of the orchestrator.

    Contract: takes nothing and returns a NEW ``ExecutableRegistry`` on every call (the engine
    owns its own), holding exactly the nine ``reasoning.<name>`` strategies of
    ``STRATEGY_ORDER`` and not ``reasoning.solve`` (the engine is not its own target). The
    objects are the ones ``builtin_executables()`` builds, so a strategy resolves with the
    same identities in either place. Never raises for a packaged file.
    """
    return _with_builtins(ExecutableRegistry())


def strategy_builtins() -> list[Executable]:
    """The nine built-in strategy executables in ``STRATEGY_ORDER`` (new objects on every call)."""
    # GraphExecutable satisfies the Executable protocol (its attributes are read-only)
    return [cast("Executable", _strategy_executable(n)) for n in STRATEGY_ORDER]


def _with_builtins(registry: ExecutableRegistry) -> ExecutableRegistry:
    for executable in strategy_builtins():
        registry.register(executable)
    return registry
