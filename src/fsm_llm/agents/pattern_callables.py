"""A host callable as the one tool a graph pattern applies (plan 791517ca step 6, D-001 D2).

A graph document holds no callable: host code enters it as a TOOL that a ``call`` state applies
(``engine/api/primitive_run.py``). This module wraps the host callable of a pattern that names one in
``requires.callables`` (``CALLABLE_TOOLS``: ``evaluation_fn``, the evaluator of
``evaluator_optimizer``) as that tool, in a registry of the run's own ``API`` and of nothing else.

Interface contract (callers: ``pattern_graph``):

- ``wrapped_callables(envelope) -> frozenset[str]``: the names of ``requires.callables`` this module
  wraps. Empty for every other pattern (a graph ``reflexion`` still takes no ``evaluation_fn``).
- ``checked_extra_keys(value) -> list[str]``: the ``evaluation_context_keys`` option, duplicates
  dropped. ``AgentError`` for anything but a list of public names (no internal prefix, no reserved or
  secret-looking name), for ``output``, ``task`` (always passed) and ``call_result``, for a dotted or
  ``$`` name and for more names than a call state has parameters for.
- ``check_wrapped(envelope, options)``: ``AgentError`` for a wrapping pattern that also runs tools
  (the wrapper would sit beside a model-chosen routing) and for a bad ``evaluation_context_keys``.
- ``callable_registry(envelope, options, callables) -> ToolRegistry``: a NEW registry holding one
  tool per wrapped name, never flagged for approval. ``AgentError`` when a wrapped name has no
  callable.

The ``evaluation_fn`` tool takes ``output``, ``task`` and one parameter per extra key (``{"v": value}``,
so that an absent key is a value like any other and never ``inputs_missing``). The callable receives
the output as text and a dict of ``task`` plus the extra keys that have a value, and nothing else of
the context; an internal or secret-looking entry inside such a value is dropped at every depth
(``clean_context_keys``). A callable that raises or returns no ``EvaluationResult`` is a failed verdict
(``run_evaluation_fn``). The tool returns the verdict cut to ``MAX_RETURN_VALUE_CHARS`` of JSON (the
feedback is shortened, never the verdict): a larger value would be replaced by a marker by the
engine, and a pass would read as a failure.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import Any

from fsm_llm.agents.constants import LogMessages
from fsm_llm.agents.definitions import EvaluationResult
from fsm_llm.agents.handlers.recording import artifact_text
from fsm_llm.agents.handlers.run_guards import run_evaluation_fn
from fsm_llm.context import clean_context_keys
from fsm_llm.core.definitions import DEFAULT_CALL_RESULT_KEY, AgentError
from fsm_llm.core.definitions.executable import PatternEnvelope
from fsm_llm.core.definitions.kinds import checked_public_names
from fsm_llm.core.definitions.limits import ARRIVAL_MAX_KEYS
from fsm_llm.engine.kinds.call_records import MAX_RETURN_VALUE_CHARS
from fsm_llm.logging import logger
from fsm_llm.tools import ToolDefinition, ToolRegistry

__all__ = [
    "CALLABLE_TOOLS",
    "EVALUATION_TOOL",
    "EXTRA_KEYS_OPTION",
    "callable_registry",
    "check_wrapped",
    "checked_extra_keys",
    "wrapped_callables",
]

#: The tool (and ``requires.callables``) name of the wrapped evaluator.
EVALUATION_TOOL = "evaluation_fn"
#: The host callables a graph pattern may name in ``requires.callables``.
CALLABLE_TOOLS = frozenset({EVALUATION_TOOL})
#: The option naming the context keys the evaluator is handed beside the task.
EXTRA_KEYS_OPTION = "evaluation_context_keys"

#: The parameters the tool always has; an extra key may not take their place.
_FIXED = ("output", "task")
#: The one key of the wrapper object an extra value travels in.
_VALUE = "v"
_CUT = " [cut]"


def wrapped_callables(envelope: PatternEnvelope) -> frozenset[str]:
    """The callables of *envelope* a graph run offers as tools (see the module text)."""
    return CALLABLE_TOOLS & frozenset(envelope.requires.callables)


def checked_extra_keys(value: object) -> list[str]:
    """The names of ``evaluation_context_keys``, duplicates dropped, or ``AgentError``."""
    try:
        names = checked_public_names(value, argument=EXTRA_KEYS_OPTION)
    except ValueError as error:
        raise AgentError(str(error)) from error
    refused = (*_FIXED, DEFAULT_CALL_RESULT_KEY)
    if bad := [n for n in names if n in refused or "." in n or n.startswith("$")]:
        raise AgentError(
            f"{EXTRA_KEYS_OPTION} may not name {bad}: 'output' and 'task' are always "
            "passed, the call record is the engine's, a dotted name would be read as a "
            "path and a '$' name as template syntax"
        )
    if len(names) > ARRIVAL_MAX_KEYS - len(_FIXED):
        raise AgentError(
            f"{EXTRA_KEYS_OPTION} may name at most {ARRIVAL_MAX_KEYS - len(_FIXED)} keys"
        )
    return list(names)


def _extra_keys(options: Mapping[str, Any]) -> list[str]:
    return checked_extra_keys(options.get(EXTRA_KEYS_OPTION, []))


def check_wrapped(envelope: PatternEnvelope, options: Mapping[str, Any]) -> None:
    """Refuse a wrapping pattern that also runs tools, and a bad extra-keys option."""
    if not wrapped_callables(envelope):
        return
    # DECISION plan-2026-12-07T050529-791517ca/D-011
    # The wrapper lives in a registry of its own. Do NOT register it on the agent's `tools` or on
    # a registry a caller gave, and do NOT allow it in a pattern that also runs tools: a model
    # that names a tool would then reach the host's evaluator. See decisions.md D-011.
    if envelope.requires.tools != "none":
        raise AgentError(
            f"pattern {envelope.id!r} wraps {sorted(wrapped_callables(envelope))} as a tool "
            "and also runs tools: the wrapper must never sit where a model picks a tool"
        )
    _extra_keys(options)


def _bounded_verdict(verdict: EvaluationResult) -> dict[str, Any]:
    """*verdict* as JSON data of at most ``MAX_RETURN_VALUE_CHARS`` characters."""
    data = verdict.model_dump(mode="json")
    feedback, kept = verdict.feedback, len(verdict.feedback)
    while (
        len(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
        > MAX_RETURN_VALUE_CHARS
    ):
        if kept > len(data["criteria_met"]):
            kept //= 2
            data["feedback"] = feedback[:kept] + _CUT
        else:
            data["criteria_met"] = data["criteria_met"][
                : len(data["criteria_met"]) // 2
            ]
    return data


def _evaluation_tool(
    evaluation_fn: Callable[..., Any], extra: list[str]
) -> ToolDefinition:
    def evaluate(**inputs: Any) -> dict[str, Any]:
        context: dict[str, Any] = {"task": inputs["task"]}
        named = {name: inputs[name][_VALUE] for name in extra}
        # a named value may hold secret or internal entries of its own: drop them at every depth
        context.update(
            clean_context_keys(
                {k: v for k, v in named.items() if v is not None},
                EVALUATION_TOOL,
                remove_none_values=False,
                strip_forbidden_keys=True,
            )
        )
        verdict = run_evaluation_fn(
            evaluation_fn, artifact_text(inputs["output"]), context
        )
        logger.info(
            LogMessages.EVALUATION.format(
                result="PASSED" if verdict.passed else "FAILED", score=verdict.score
            )
        )
        return _bounded_verdict(verdict)

    return ToolDefinition(
        name=EVALUATION_TOOL,
        description="The host's evaluation function.",
        parameter_schema={
            "type": "object",
            "properties": {
                **{name: {} for name in _FIXED},
                **{name: {"type": "object"} for name in extra},
            },
            "required": [*_FIXED, *extra],
        },
        execute_fn=evaluate,
    )


def callable_registry(
    envelope: PatternEnvelope,
    options: Mapping[str, Any],
    callables: Mapping[str, Any],
) -> ToolRegistry:
    """A new registry holding the wrapped callables of one run (see the module text)."""
    check_wrapped(envelope, options)
    evaluation_fn = callables.get(EVALUATION_TOOL)
    if not callable(evaluation_fn):
        raise AgentError(
            f"pattern {envelope.id!r} needs the callable {EVALUATION_TOOL!r}"
        )
    return ToolRegistry().register(
        _evaluation_tool(evaluation_fn, _extra_keys(options))
    )
