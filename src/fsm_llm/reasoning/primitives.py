"""The private primitives of the reasoning graphs: choose, judge, calculate.

A ``call`` state of ``strategies/orchestrator.json`` and of
``strategies/simple_calculator.json`` applies these; no caller is offered them and no model
names one. Each is a plain function of the values its state hands in, so a verdict or a
choice comes from code and reaches the context only through the handler-only call record.

Interface contract:

- ``private_primitives(choices=None)``: a NEW ``ToolRegistry`` on every call. It always holds
  ``CALCULATE_TOOL``; with *choices* (the eligible strategies of a solve, ``analytical`` among
  them) also ``SELECT_TOOL`` and ``VALIDATE_TOOL``. A host that pushes a built-in graph from
  its own ``call`` state passes it as ``API(tools=)``, else the graph's call does not run.
- ``validate_solution(context)``: the verdict on one attempt; never raises.
- ``execute_calculation(context)``: ``{calculation_result, calculation_error}``; never raises.
- ``strategy_for(recommended, preferred, choices, analytical)``: the strategy a solve runs.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fsm_llm.logging import logger
from fsm_llm.tools import ToolDefinition, ToolRegistry
from fsm_llm.tools.models import handler_tool

from .calculator import calculate
from .constants import (
    CALCULATE_TOOL,
    SELECT_TOOL,
    VALIDATE_TOOL,
    ContextKeys,
    Defaults,
    ReasoningType,
)
from .selection import ANALYTICAL, StrategyChoice, find_choice

# Left out of the "addresses the problem" overlap: common words overlap everywhere.
_STOP_WORDS: frozenset[str] = frozenset(
    "a an the is are was were be been being have has had do does did will would could "
    "should may might can shall to of in for on with at by from as into about and but or "
    "nor not so if it its this that these those i you he she we they me him her us them "
    "my your his our their what which who how when where why".split()
)


def is_solution(value: Any) -> bool:
    """True for anything but ``None`` or ``""``: ``0`` and ``False`` are answers."""
    return value is not None and value != ""


def _content_words(text: str) -> set[str]:
    words = (word.strip(".,;:!?\"'()[]{}/-") for word in text.lower().split())
    return {word for word in words if word and word not in _STOP_WORDS}


def _text(value: Any) -> str:
    # a non-str problem type or statement (a caller's, a model's) reads as "" (D-061)
    return value if isinstance(value, str) else ""


def validate_solution(context: dict[str, Any]) -> dict[str, Any]:
    """Judge ``proposed_solution`` and count a failed attempt, up to ``MAX_RETRIES``.

    Returns ``{retry_count, validation_checks, validation_result, solution_confidence,
    max_retries_reached}``. Arithmetic needs no insights, length or word overlap.
    """
    solution = context.get(ContextKeys.PROPOSED_SOLUTION, "")
    problem_type = _text(context.get(ContextKeys.PROBLEM_TYPE)).lower()
    calculator = ReasoningType.SIMPLE_CALCULATOR.value
    simple = (
        "arithmetic" in problem_type
        or "calculation" in problem_type
        or context.get(ContextKeys.REASONING_STRATEGY) == calculator
        or context.get(ContextKeys.REASONING_TYPE_SELECTED) == calculator
    )
    # a refused calculation is no solution, whatever the model wrote beside it (D-052)
    has_solution = is_solution(solution) and not context.get(
        ContextKeys.CALCULATION_ERROR_DETAILS
    )
    addresses = has_solution
    problem_words = _content_words(_text(context.get(ContextKeys.PROBLEM_STATEMENT)))
    if has_solution and not simple and problem_words:
        addresses = bool(problem_words & _content_words(str(solution)))
    checks = {
        "has_solution": has_solution,
        "has_insights": simple or bool(context.get(ContextKeys.KEY_INSIGHTS)),
        "sufficient_detail": has_solution
        and (simple or len(str(solution).strip()) > Defaults.MIN_SOLUTION_LENGTH),
        "addresses_problem": addresses,
    }
    valid = all(checks.values())
    retries = context.get(ContextKeys.RETRY_COUNT, 0)
    if not valid and retries < Defaults.MAX_RETRIES:
        retries += 1
    confidence = sum(checks.values()) / len(checks)
    logger.info(f"Validation: {valid} (confidence: {confidence}, retries: {retries})")
    return {
        ContextKeys.RETRY_COUNT: retries,
        ContextKeys.VALIDATION_CHECKS: checks,
        ContextKeys.VALIDATION_RESULT: valid,
        ContextKeys.SOLUTION_CONFIDENCE: confidence,
        ContextKeys.MAX_RETRIES_REACHED: retries >= Defaults.MAX_RETRIES,
    }


def execute_calculation(context: dict[str, Any]) -> dict[str, Any]:
    """Evaluate ``calculation_expression``: a result and ``None``, or ``None`` and why not."""
    value, error = calculate(context.get(ContextKeys.CALCULATION_EXPRESSION))
    if error is not None:
        logger.warning(f"Calculator refused the expression: {error}")
    return {
        ContextKeys.CALCULATION_RESULT: value,
        ContextKeys.CALCULATION_ERROR: error,
    }


def strategy_for(
    recommended: object,
    preferred: object,
    choices: list[StrategyChoice],
    analytical: StrategyChoice,
) -> StrategyChoice:
    """The classified strategy, overridden by a preferred one that names a strategy.

    *recommended* is the classifier's value (a name or alias of *choices*; anything else,
    nothing included, is *analytical* with a WARNING). *preferred* is the caller's
    ``preferred_reasoning_type``: any eligible strategy, else one WARNING. Never raises.
    """
    chosen = find_choice(choices, recommended) if isinstance(recommended, str) else None
    if chosen is None:
        logger.warning(
            "No recommended reasoning type was produced (low confidence, a cut reply or "
            "a failed classification call): using analytical"
            if recommended is None
            else f"Unknown reasoning type {recommended!r}, defaulting to analytical"
        )
        chosen = analytical
    if preferred:
        named = find_choice(choices, str(preferred))
        if named is None:
            logger.warning(
                f"preferred_reasoning_type {preferred!r} names no known strategy; ignoring"
            )
        else:
            chosen = named
    return chosen


def _state_tool(
    name: str, body: Callable[[dict[str, Any]], dict[str, Any]], description: str
) -> ToolDefinition:
    """A primitive that takes one argument object, ``state``, and drops its null entries."""
    return ToolDefinition(
        name=name,
        description=description,
        parameter_schema={
            "type": "object",
            "properties": {"state": {"type": "object"}},
            "required": ["state"],
        },
        execute_fn=lambda state: body(
            {key: value for key, value in state.items() if value is not None}
        ),
    )


def private_primitives(choices: list[StrategyChoice] | None = None) -> ToolRegistry:
    """The primitives the reasoning graphs apply (see the module text)."""
    registry = ToolRegistry().register(
        handler_tool(
            CALCULATE_TOOL,
            execute_calculation,
            reads=(ContextKeys.CALCULATION_EXPRESSION,),
            writes=(ContextKeys.CALCULATION_RESULT, ContextKeys.CALCULATION_ERROR),
            description="Evaluate one arithmetic expression",
        )
    )
    if choices is None:
        return registry
    analytical = next(choice for choice in choices if choice.name == ANALYTICAL)

    def select(state: dict[str, Any]) -> dict[str, Any]:
        chosen = strategy_for(
            state.get(ContextKeys.RECOMMENDED_REASONING_TYPE),
            state.get(ContextKeys.PREFERRED_REASONING_TYPE),
            choices,
            analytical,
        )
        return {"target": chosen.target_id, "name": chosen.name}

    registry.register(_state_tool(SELECT_TOOL, select, "Choose the strategy"))
    registry.register(
        _state_tool(VALIDATE_TOOL, validate_solution, "Judge one proposed solution")
    )
    return registry
