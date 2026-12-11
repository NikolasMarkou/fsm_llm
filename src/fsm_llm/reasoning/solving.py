"""A solve: one run of the orchestrator graph over the strategies of one registry.

``strategies/orchestrator.json`` is the whole flow. ``asolve`` fits it to a registry (the
closed target list of ``execute_reasoning`` and the classifier's intents, both from the one
rule of ``selection``), runs it on one ``API`` of its own and returns a core ``RunResult``.

Interface contract:

- ``asolve(problem, *, registry, context, model, llm_interface, initial_context, max_steps,
  max_seconds) -> RunResult`` and ``solve``, the same with no event loop (see the docstring of
  ``asolve`` for the results and errors). No state is shared between two solves.
- ``solve_graph(registry)``: a ``SolveGraph`` with the fitted orchestrator ``definition``,
  the ``targets`` resolver (the registry, plus the fitted classifier), the eligible
  ``choices`` and the derived ``max_steps``. ``ReasoningRegistryError`` for a registry that
  cannot serve a solve.
- ``failed_record(context)``: the call record of a run that ended in ``solve_failed``.
- ``final_solution(context, solution_keys)``: the answer text of a finished context.
- ``reasoning_summary(trace)``: the human-readable lines of a trace.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from fsm_llm import API, FSMDefinition, FSMError, RunBudgetExceededError
from fsm_llm.aio import run_sync
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import LLMResponseError, definition_digest
from fsm_llm.core.results import RunResult
from fsm_llm.engine.context import RunCancelledError, RunContext
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.engine.executables.code_backed import cause_chain
from fsm_llm.engine.kinds.primitives import with_private_tools
from fsm_llm.engine.kinds.targets import ResolvedTarget
from fsm_llm.llm import LLMInterface, implements_complete, resolve_model
from fsm_llm.llm.failures import reason_of_llm_error
from fsm_llm.logging import logger

from .constants import (
    CLASSIFIER_ID,
    SOLVE_DRIVER_KEYS,
    SOLVE_ID,
    ContextKeys,
    ErrorMessages,
    OrchestratorStates,
    solve_step_budget,
)
from .exceptions import ReasoningExecutionError
from .primitives import is_solution, private_primitives
from .selection import StrategyChoice, classification_intents, eligible_choices
from .strategy_files import load_fsm

#: What the classifier hands back: orchestrator key -> classifier key.
_CLASSIFIER_RETURNS = {
    ContextKeys.RECOMMENDED_REASONING_TYPE: ContextKeys.RECOMMENDED_REASONING_TYPE,
    ContextKeys.CLASSIFICATION_JUSTIFICATION: ContextKeys.STRATEGY_JUSTIFICATION,
    ContextKeys.PROBLEM_DOMAIN: ContextKeys.PROBLEM_DOMAIN,
    ContextKeys.ALTERNATIVE_APPROACHES: ContextKeys.ALTERNATIVE_APPROACHES,
}


class _Targets:
    """The resolver of one solve: the registry, plus the classifier fitted to its choices."""

    def __init__(self, registry: ExecutableRegistry, classifier: ResolvedTarget):
        self._registry = registry
        self._classifier = classifier

    def resolve_target(
        self, target_id: str, *, conversation_id: str | None = None
    ) -> ResolvedTarget | None:
        if target_id == CLASSIFIER_ID:
            return self._classifier
        return self._registry.resolve_target(target_id, conversation_id=conversation_id)


@dataclass(frozen=True)
class SolveGraph:
    """The orchestrator fitted to a registry (see the module text)."""

    definition: dict[str, Any]
    targets: _Targets
    choices: list[StrategyChoice]
    max_steps: int


def solve_graph(registry: ExecutableRegistry) -> SolveGraph:
    """Fit the orchestrator and the classifier to the eligible strategies of *registry*."""
    choices, analytical = eligible_choices(registry)
    definition = load_fsm("orchestrator")
    states = definition["states"]
    classify = states[OrchestratorStates.CLASSIFY]["call"]
    execute = states[OrchestratorStates.EXECUTE_REASONING]["call"]
    classifier = load_fsm("classifier")
    (entry,) = classifier["states"]["recommend_strategy"]["classification_extractions"]
    # DECISION plan-2026-11-23T122249-baa37f40/D-034
    # The classifier's closed intents and the targets of the strategy call are derived from
    # the SAME list (`classification_intents(choices)`, at most 15, `analytical` kept): with
    # the built-in registry they equal the two files, so no byte moves. Do NOT build either
    # from another list or filter one of them on this path (the model could pick a strategy
    # the call refuses, or miss one it lists), and do NOT type the strategy names into
    # `extraction_instructions` or `purpose` again.
    execute["choose"]["targets"] = [choice.target_id for choice in choices]
    execute["choose"]["fallback"] = analytical.target_id
    entry["intents"] = classification_intents(choices)
    entry["fallback_intent"] = analytical.name
    fitted = FSMDefinition(**classifier)
    target = ResolvedTarget(
        definition=fitted,
        template_identity=None,
        instance_identity=definition_digest(fitted),
        returns=_CLASSIFIER_RETURNS,
        inputs=tuple(classify["inputs"]),
    )
    return SolveGraph(
        definition=definition,
        targets=_Targets(registry, target),
        choices=choices,
        max_steps=solve_step_budget(execute["max_steps"], classify["max_steps"]),
    )


def failed_record(context: dict[str, Any]) -> dict[str, Any]:
    """The record of the call that ended a run in ``solve_failed`` (``{}`` when none says)."""
    for key in (ContextKeys.VALIDATION_RECORD, ContextKeys.CALL_RESULT):
        record = context.get(key) or {}
        if record.get("status") in (Status.FAILED.value, Status.ABORTED.value):
            return dict(record)
    return {}


def final_solution(context: dict[str, Any], solution_keys: Sequence[str]) -> str:
    """The first of *solution_keys* that holds an answer, else why there is none."""
    for key in solution_keys:
        if is_solution(context.get(key)):
            return str(context[key])
    if context.get(ContextKeys.MAX_RETRIES_REACHED):
        return ErrorMessages.MAX_RETRIES_EXCEEDED
    return "Solution process completed, but no explicit solution found."


def reasoning_summary(trace: dict[str, Any]) -> str:
    """The human-readable lines of a reasoning trace."""
    return "\n".join(
        [
            "Reasoning Summary:",
            f"- Total steps: {trace.get('total_steps', 0)}",
            f"- Reasoning types: {', '.join(trace.get('reasoning_types_used', ['unknown']))}",
            f"- Confidence: {trace.get('final_confidence', 0):.2%}",
        ]
    )


# DECISION plan-2026-11-12T073150-d454fd62/D-005
# The model is resolved through llm.resolve_model only, which raises ModelNotConfiguredError
# when nothing is set. Do NOT give `model` a built-in default and do NOT read the environment
# here by hand. An injected interface (argument or context) needs no model.
#
# DECISION plan-2026-11-26T022222-7efd5cb4/D-009
# A context supplies interface, log, cancel, shared ledger, limits and tools ONLY (`adopt_into`
# BEFORE the model is resolved): never its `callables`, and no grant exists here. Do NOT build
# the step hook anywhere but at the start of the run it counts.
async def asolve(
    problem: str,
    *,
    registry: ExecutableRegistry | None = None,
    context: RunContext | None = None,
    model: str | None = None,
    llm_interface: LLMInterface | None = None,
    initial_context: Mapping[str, Any] | None = None,
    max_steps: int | None = None,
    max_seconds: float | None = None,
) -> RunResult:
    """Solve *problem* with structured reasoning: one run of the orchestrator graph.

    :param registry: The strategies the solve may choose (every eligible one of an
        ``ExecutableRegistry``; it must hold ``analytical`` and one other). ``None`` is the
        nine built-ins. Tools of a user strategy are mounted on it
    :param context: A ``RunContext``: interface, event log, cancel token, shared budget,
        limits and tools (an explicit ``llm_interface`` wins)
    :param model: ``None`` reads env ``LLM_MODEL``; not used with an injected interface
    :param initial_context: Extra context of the orchestrator (copied)
    :param max_steps: Ceiling on the steps of the run, frames included; ``None`` is the derived
        ``solve_step_budget`` (180 for the shipped files), narrowed by the context's
    :param max_seconds: Wall-clock ceiling; ``None`` is the context's, else none
    :return: A ``RunResult``. ``ok``: ``answer`` (also ``outputs["final_solution"]``) and
        ``detail`` with ``reasoning_trace``, ``summary``, ``final_context`` and
        ``all_responses``. Not ``ok`` (``aborted/budget_spent``, ``aborted/cancelled``,
        ``aborted/needs_user_input`` for a solve the run loop's dwell rule stopped, with
        ``detail["suspended"]`` and ``detail["steps_done"]``, ``failed/provider_error``,
        ``failed/prompt_too_large``, or the record of a failed ``classify``, ``select`` or
        ``validate`` call): no answer, ``detail["message"]`` says why and
        ``detail["partial_context"]`` holds what the solve had
    :raises ValueError: A bad limit, one above the context's, an interface without
        ``complete``, or a ``problem`` that is no ``str``; all before any model call
    :raises ReasoningExecutionError: Any other failure of the run, with
        ``details={"conversation_id", "partial_context"}``
    """
    if not isinstance(problem, str):
        raise ValueError(f"problem must be a str, got {type(problem).__name__}")
    if registry is not None and not isinstance(registry, ExecutableRegistry):
        raise TypeError(
            f"registry must be an ExecutableRegistry, got {type(registry).__name__}"
        )
    if context is not None and not isinstance(context, RunContext):
        raise TypeError(f"context must be a RunContext, got {type(context).__name__}")
    context = context or RunContext()
    context = context.derive(  # checks the limits and never widens the context's
        parent=context.parent or SOLVE_ID,
        max_steps=max_steps,
        max_seconds=max_seconds,
    )
    if registry is None:
        from .executables import strategy_registry  # it imports this module

        registry = strategy_registry()
    graph = solve_graph(registry)
    if context.cancel.cancelled:
        return _stopped(
            Status.ABORTED,
            Reason.CANCELLED,
            None,
            "the run was cancelled before the solve started",
        )
    if spent := context.ledger_detail():
        return _stopped(
            Status.ABORTED,
            Reason.BUDGET_SPENT,
            None,
            "the shared run budget was spent before the solve started",
            **spent,
        )
    settings: dict[str, Any] = {}
    if llm_interface is not None:
        settings["llm_interface"] = llm_interface
    context.adopt_into(settings)
    if settings.get("llm_interface") is None:
        settings["model"] = resolve_model(model)

    seed = dict(initial_context or {})
    dropped = [key for key in SOLVE_DRIVER_KEYS if seed.pop(key, None) is not None]
    if dropped:
        logger.warning(
            f"initial_context keys set by the solve only, ignored: {dropped}"
        )
    seed[ContextKeys.PROBLEM_STATEMENT] = problem

    # DECISION plan-2026-12-08T223831-e2f26d0e/D-018: one `API` per solve, built here and
    # closed below. Do NOT cache it or put back a solver object with a lock: a solve keeps
    # nothing between calls, so concurrent solves need no coordination.
    api = API.from_definition(
        graph.definition,
        targets=graph.targets,
        tools=with_private_tools(
            private_primitives(graph.choices), registry, context.tools
        ),
        **settings,
    )
    try:
        # the classifier is pushed in the middle of a run: refuse a useless interface now
        if not implements_complete(api.llm_interface):
            raise ValueError(
                "State 'recommend_strategy' of the classifier needs an interface that "
                "implements complete (LLMInterface.complete)"
            )
        if max_steps is None:
            max_steps = min(graph.max_steps, context.max_steps or graph.max_steps)
        return await _arun(api, graph, seed, context, max_steps)
    finally:
        # ends every conversation, on a result, an error, an interrupt and a cancel
        api.close()


def solve(problem: str, **options: Any) -> RunResult:
    """``asolve`` driven with no event loop (the same keywords)."""
    return run_sync(asolve(problem, **options))


async def _arun(
    api: API,
    graph: SolveGraph,
    seed: dict[str, Any],
    context: RunContext,
    max_steps: int,
) -> RunResult:
    """The run of ``asolve``: start, step to a terminal state, read the answer."""
    started = time.monotonic()
    conversation_id: str | None = None
    # DECISION plan-2026-10-01T093600-944e2692/D-054 (D-014): an unfinished solve is
    # never a result with an answer.
    # DECISION plan-2026-10-01T093600-944e2692/D-058: every failed solve (a spent budget or
    # any error) carries what it had. Read it HERE, before `api.close()` ends the
    # conversation.
    suspended: Reason | None = None
    try:
        conversation_id, greeting = await api.astart_conversation(seed)
        results = await api.arun_until_terminal(
            conversation_id,
            max_steps=max_steps,
            max_seconds=context.max_seconds,
            before_step=context.step_hook(),
        )
        # DECISION plan-2026-12-11T071623-9ee64bbc/D-020: a solve the loop stopped without
        # ending (its dwell rule) is `aborted/<reason>` with `detail["suspended"]` and the
        # partial context. Do NOT map it before `raise_if_stopped` (the loop cannot see the token
        # and ledger carried in `before_step`: a cancel or a spent ledger must still win).
        suspended = results[-1].suspended if results else None
        if suspended is not None:
            context.raise_if_stopped()
    except Exception as error:
        partial = _partial_context(api, conversation_id)
        for cause in cause_chain(error):
            if isinstance(cause, RunCancelledError):
                return _stopped(Status.ABORTED, Reason.CANCELLED, partial, str(cause))
            if isinstance(cause, RunBudgetExceededError):
                return _stopped(
                    Status.ABORTED,
                    Reason.BUDGET_SPENT,
                    partial,
                    str(cause),
                    budget=cause.budget,
                    limit=cause.limit,
                    steps_done=cause.steps_done,
                    **context.ledger_detail(cause),
                )
            if isinstance(cause, LLMResponseError):
                # `error` is the type: the executable result drops `message`, a provider
                # message can carry text a log should not
                return _stopped(
                    Status.FAILED,
                    reason_of_llm_error(cause),
                    partial,
                    str(cause),
                    error=type(cause).__name__,
                )
        raise ReasoningExecutionError(
            f"Reasoning execution failed: {error}",
            details={"conversation_id": conversation_id, "partial_context": partial},
        ) from error

    if suspended is not None:
        return _stopped(
            Status.ABORTED,
            suspended,
            _partial_context(api, conversation_id),
            f"the solve stopped without ending after {len(results)} steps: it stood still "
            f"and needs user input ({suspended.value})",
            suspended=True,
            steps_done=len(results),
        )
    data = api.get_data(conversation_id)
    if api.get_current_state(conversation_id) == OrchestratorStates.SOLVE_FAILED:
        record = failed_record(data)
        status = record.get("status", Status.FAILED.value)
        reason = record.get("reason")
        return _stopped(
            Status(status),
            Reason(reason) if reason else None,
            data,
            f"Reasoning execution failed in state '{record.get('state')}': "
            f"{status}/{reason}",
        )
    steps = data.get(ContextKeys.REASONING_TRACE, [])
    trace = {
        "steps": steps,
        "total_steps": len(steps),
        "reasoning_types_used": [
            data.get(ContextKeys.REASONING_TYPE_SELECTED) or "unknown"
        ],
        "final_confidence": data.get(ContextKeys.SOLUTION_CONFIDENCE, 0.0),
        "execution_time_seconds": time.monotonic() - started,
    }
    answer = final_solution(
        data,
        (
            ContextKeys.FINAL_SOLUTION,
            ContextKeys.PROPOSED_SOLUTION,
            *(choice.solution_key for choice in graph.choices),
        ),
    )
    return RunResult(
        status=Status.OK,
        outputs={ContextKeys.FINAL_SOLUTION: answer},
        answer=answer,
        detail={
            "reasoning_trace": trace,
            "summary": reasoning_summary(trace),
            "final_context": data,
            # a pushed child's greeting rides on the reply of the step that pushed it
            "all_responses": [greeting]
            + [r.response for r in results if r.response is not None],
        },
        handle=conversation_id,
    )


def _stopped(
    status: Status,
    reason: Reason | None,
    partial: dict[str, Any] | None,
    message: str,
    **detail: Any,
) -> RunResult:
    detail.update(message=message, partial_context=partial)
    return RunResult(status=status, reason=reason, detail=detail)


def _partial_context(api: API, conversation_id: str | None) -> dict[str, Any] | None:
    """The context of the frame on top, ``None`` (with a WARNING) when core cannot read it."""
    if conversation_id is None:
        return None
    try:
        data: dict[str, Any] = api.get_data(conversation_id)
        return data
    except (FSMError, ValueError) as error:
        logger.warning(
            f"Could not read the partial context of {conversation_id}: {error}"
        )
        return None
