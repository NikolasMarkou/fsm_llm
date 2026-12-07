"""A host callable as the one tool a graph pattern applies (plan 791517ca step 6, D-001 D2).

A graph document holds no callable: host code enters it as a TOOL that a ``call`` state applies
(``engine/api/primitive_run.py``). This module wraps the host callable of a pattern that names one in
``requires.callables`` (``CALLABLE_TOOLS``: ``evaluation_fn``, the evaluator of
``evaluator_optimizer``; and ``chain``, whose ``validation_fns`` are the gates of ``prompt_chain``,
one tool per gated step) as tools, in a registry of the run's own ``API`` and of nothing else.

Interface contract (callers: ``pattern_graph``):

- ``wrapped_callables(envelope) -> frozenset[str]``: the ``callables=`` names this module wraps
  (``evaluation_fn``, ``validation_fns``). Empty for every other pattern (a graph ``reflexion`` still
  takes no ``evaluation_fn``).
- ``checked_extra_keys(value, *, option, fixed) -> list[str]``: the ``evaluation_context_keys`` (or
  ``validation_context_keys``) option, duplicates dropped. ``AgentError`` for anything but a list of
  public names (no internal prefix, no reserved or secret-looking name), for the *fixed* parameters
  (always passed) and ``call_result``, for a dotted or ``$`` name and for more names than a call state
  has parameters for.
- ``check_wrapped(envelope, options)``: ``AgentError`` for a wrapping pattern that also runs tools
  (the wrapper would sit beside a model-chosen routing) and for a bad extra-keys option.
- ``callable_registry(envelope, options, callables, *, timeout_seconds=None) -> ToolRegistry``: a NEW
  registry of the wrapped callables of one run, never flagged for approval: the evaluator, or one gate
  tool per gated step of ``options["steps"]`` (``validation_fns`` is a list aligned with the steps; a
  function of an ungated step is ignored). *timeout_seconds* bounds a gate (the host's
  ``handler_timeout``). ``AgentError`` for an evaluator or a gated step with no function. Empty for a
  chain with no gate.

The ``evaluation_fn`` tool takes ``output``, ``task`` and one parameter per extra key (``{"v": value}``,
so that an absent key is a value like any other and never ``inputs_missing``). The callable receives
the output as text and a dict of ``task`` plus the extra keys that have a value, and nothing else of
the context; an internal or secret-looking entry inside such a value is dropped at every depth
(``clean_context_keys``). A callable that raises or returns no ``EvaluationResult`` is a failed verdict
(``run_evaluation_fn``). The tool returns the verdict cut to ``MAX_RETURN_VALUE_CHARS`` of JSON (the
feedback is shortened, never the verdict): a larger value would be replaced by a marker by the
engine, and a pass would read as a failure.

A gate tool takes ``chain_step_result`` (``{"v": value}``), ``task`` and one parameter per extra key.
The validation function receives a dict of those that have a value and nothing else of the context; the
step result is passed as the step produced it, an extra value is filtered as the evaluator's are. The
tool returns ``{"ok": bool(verdict), "passed": verdict}`` (``passed`` is what ``gate_passed`` records: the
verdict itself when it is JSON of at most ``_MAX_VERDICT_CHARS``, a longer text cut, else its truth
value). A function that raises (or whose verdict has no truth value) is a failed call: the chain records
nothing for that step and goes on, as the gate handler it replaced did.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping
from typing import Any

from fsm_llm.agents.constants import LogMessages
from fsm_llm.agents.definitions import EvaluationResult
from fsm_llm.agents.handlers.recording import artifact_text
from fsm_llm.agents.handlers.run_guards import run_evaluation_fn
from fsm_llm.agents.pattern_chain import gate_tool_name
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
    "GATE_CALLABLES",
    "GATE_KEYS_OPTION",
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
#: The ``callables=`` name of a chain's gate functions, and the ``requires.callables`` entry
#: (the object a chain's constructor needs) that declares them.
GATE_CALLABLES = "validation_fns"
_CHAIN = "chain"
#: The option naming the context keys a gate is handed beside the step result and the task.
GATE_KEYS_OPTION = "validation_context_keys"

#: The parameters the tool always has; an extra key may not take their place.
_FIXED = ("output", "task")
#: The parameters a gate tool always has.
_GATE_FIXED = ("chain_step_result", "task")
#: The one key of the wrapper object an extra value travels in.
_VALUE = "v"
_CUT = " [cut]"
_MAX_VERDICT_CHARS = 1_000


def wrapped_callables(envelope: PatternEnvelope) -> frozenset[str]:
    """The callables of *envelope* a graph run offers as tools (see the module text)."""
    required = frozenset(envelope.requires.callables)
    gates = {GATE_CALLABLES} if _CHAIN in required else set()
    return frozenset((CALLABLE_TOOLS & required) | gates)


def checked_extra_keys(
    value: object,
    *,
    option: str = EXTRA_KEYS_OPTION,
    fixed: tuple[str, ...] = _FIXED,
) -> list[str]:
    """The names of an extra-keys option, duplicates dropped, or ``AgentError``."""
    try:
        names = checked_public_names(value, argument=option)
    except ValueError as error:
        raise AgentError(str(error)) from error
    refused = (*fixed, DEFAULT_CALL_RESULT_KEY)
    if bad := [n for n in names if n in refused or "." in n or n.startswith("$")]:
        raise AgentError(
            f"{option} may not name {bad}: {' and '.join(map(repr, fixed))} are always "
            "passed, the call record is the engine's, a dotted name would be read as a "
            "path and a '$' name as template syntax"
        )
    if len(names) > ARRIVAL_MAX_KEYS - len(fixed):
        raise AgentError(
            f"{option} may name at most {ARRIVAL_MAX_KEYS - len(fixed)} keys"
        )
    return list(names)


def _extra_keys(options: Mapping[str, Any]) -> list[str]:
    return checked_extra_keys(options.get(EXTRA_KEYS_OPTION, []))


def _gate_keys(options: Mapping[str, Any]) -> list[str]:
    return checked_extra_keys(
        options.get(GATE_KEYS_OPTION, []), option=GATE_KEYS_OPTION, fixed=_GATE_FIXED
    )


def check_wrapped(envelope: PatternEnvelope, options: Mapping[str, Any]) -> None:
    """Refuse a wrapping pattern that also runs tools, and a bad extra-keys option."""
    wrapped = wrapped_callables(envelope)
    if not wrapped:
        return
    # DECISION plan-2026-12-07T050529-791517ca/D-011
    # The wrapper lives in a registry of its own. Do NOT register it on the agent's `tools` or on
    # a registry a caller gave, and do NOT allow it in a pattern that also runs tools: a model
    # that names a tool would then reach the host's evaluator or gate. See decisions.md D-011.
    if envelope.requires.tools != "none":
        raise AgentError(
            f"pattern {envelope.id!r} wraps {sorted(wrapped)} as a tool "
            "and also runs tools: the wrapper must never sit where a model picks a tool"
        )
    if EVALUATION_TOOL in wrapped:
        _extra_keys(options)
    if GATE_CALLABLES in wrapped:
        _gate_keys(options)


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
        context = _named_context(inputs, extra, EVALUATION_TOOL)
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


def _named_context(
    inputs: Mapping[str, Any], extra: list[str], tool: str
) -> dict[str, Any]:
    """``task`` and the extra keys that have a value, as the host callable receives them."""
    context: dict[str, Any] = {"task": inputs["task"]}
    named = {name: inputs[name][_VALUE] for name in extra}
    # a named value may hold secret or internal entries of its own: drop them at every depth
    context.update(
        clean_context_keys(
            {k: v for k, v in named.items() if v is not None},
            tool,
            remove_none_values=False,
            strip_forbidden_keys=True,
        )
    )
    return context


def _recorded_verdict(verdict: Any, ok: bool) -> Any:
    """What ``gate_passed`` records of *verdict* (see the module text)."""
    if isinstance(verdict, str):
        return verdict[:_MAX_VERDICT_CHARS]
    if isinstance(verdict, float) and not math.isfinite(verdict):
        return ok
    try:
        text = json.dumps(verdict, allow_nan=False)
    except (TypeError, ValueError, RecursionError):
        return ok
    return verdict if len(text) <= _MAX_VERDICT_CHARS else ok


def _gate_tool(
    name: str,
    step: str,
    validate: Callable[..., Any],
    extra: list[str],
    timeout_seconds: float | None,
) -> ToolDefinition:
    def gate(**inputs: Any) -> dict[str, Any]:
        context = _named_context(inputs, extra, name)
        if (result := inputs["chain_step_result"][_VALUE]) is not None:
            context["chain_step_result"] = result
        verdict = validate(context)
        ok = bool(verdict)
        if not ok:
            logger.warning(f"Gate failed at step '{step}', terminating chain")
        return {"ok": ok, "passed": _recorded_verdict(verdict, ok)}

    return ToolDefinition(
        name=name,
        description="The host's validation function of one chain step.",
        parameter_schema={
            "type": "object",
            "properties": {
                "chain_step_result": {"type": "object"},
                "task": {},
                **{key: {"type": "object"} for key in extra},
            },
            "required": [*_GATE_FIXED, *extra],
        },
        execute_fn=gate,
        timeout_seconds=timeout_seconds,
    )


def _gate_registry(
    options: Mapping[str, Any],
    callables: Mapping[str, Any],
    timeout_seconds: float | None,
) -> ToolRegistry:
    functions = callables.get(GATE_CALLABLES) or ()
    extra = _gate_keys(options)
    registry = ToolRegistry()
    for index, step in enumerate(options.get("steps") or ()):
        if not step.get("gated"):
            continue  # the topology decides: a function of an ungated step is ignored
        validate = functions[index] if index < len(functions) else None
        if validate is None:
            raise AgentError(
                f"chain step {step.get('name')!r} is gated and has no validation function"
            )
        registry.register(
            _gate_tool(
                gate_tool_name(index),
                str(step.get("name")),
                validate,
                extra,
                timeout_seconds,
            )
        )
    return registry


def callable_registry(
    envelope: PatternEnvelope,
    options: Mapping[str, Any],
    callables: Mapping[str, Any],
    *,
    timeout_seconds: float | None = None,
) -> ToolRegistry:
    """A new registry holding the wrapped callables of one run (see the module text)."""
    check_wrapped(envelope, options)
    if GATE_CALLABLES in wrapped_callables(envelope):
        return _gate_registry(options, callables, timeout_seconds)
    evaluation_fn = callables.get(EVALUATION_TOOL)
    if not callable(evaluation_fn):
        raise AgentError(
            f"pattern {envelope.id!r} needs the callable {EVALUATION_TOOL!r}"
        )
    return ToolRegistry().register(
        _evaluation_tool(evaluation_fn, _extra_keys(options))
    )
