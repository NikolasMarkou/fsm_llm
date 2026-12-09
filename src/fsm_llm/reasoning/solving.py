"""A solve: the orchestrator graph closed over the strategies of one registry.

``strategies/orchestrator.json`` is the whole flow. This module fits it to a registry (the
closed target list of ``execute_reasoning`` and the classifier's intents, both from the one
rule of ``selection``) and reads the answer of a finished run.

Interface contract:

- ``solve_graph(registry)``: a ``SolveGraph`` with the fitted orchestrator ``definition``,
  the ``targets`` resolver (the registry, plus the fitted classifier), the eligible
  ``choices`` and the derived ``max_steps``. ``ReasoningRegistryError`` for a registry that
  cannot serve a solve.
- ``failed_step(context)``: the message of a run that ended in ``solve_failed``.
- ``final_solution(context, solution_keys)``: the answer text of a finished context.
- ``reasoning_summary(trace)``: the human-readable lines of a trace.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from fsm_llm import FSMDefinition
from fsm_llm.core.definitions import definition_digest
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.engine.kinds.targets import ResolvedTarget

from .constants import (
    CLASSIFIER_ID,
    ContextKeys,
    ErrorMessages,
    OrchestratorStates,
    solve_step_budget,
)
from .primitives import is_solution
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


def failed_step(context: dict[str, Any]) -> str:
    """Why a run that ended in ``solve_failed`` stopped: the step and its call record."""
    for key in (ContextKeys.VALIDATION_RECORD, ContextKeys.CALL_RESULT):
        record = context.get(key) or {}
        if record.get("status") in ("failed", "aborted"):
            return (
                f"Reasoning execution failed in state '{record.get('state')}': "
                f"{record['status']}/{record.get('reason')}"
            )
    return "Reasoning execution failed"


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
