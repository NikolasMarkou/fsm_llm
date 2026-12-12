"""The tools a graph pattern applies that are not the run's own.

A graph document holds no callable: host code enters it as a TOOL that a ``call`` state applies.
This module wraps the host callables of a pattern that names them in ``requires.callables``
(``evaluation_fn``, the evaluator of ``evaluator_optimizer``; and ``chain``, whose
``validation_fns`` are the gates of ``prompt_chain``, one tool per gated step) as tools, in a
registry of the run's own ``API`` and of nothing else. ``debate_position``, a primitive with no host
callable, lives in such a registry too.

Interface contract (callers: ``pattern_graph``):

- ``wrapped_callables(envelope) -> frozenset[str]``: the ``callables=`` names this module wraps
  (``evaluation_fn``, ``validation_fns``). Empty for every other pattern.
- ``checked_extra_keys(value, *, option, fixed) -> list[str]``: the ``evaluation_context_keys`` or
  ``validation_context_keys`` option, duplicates dropped. ``AgentError`` for anything but a list of
  public names (no internal prefix, no reserved or secret-looking name), for the *fixed* parameters
  (always passed) and ``call_result``, for a dotted or ``$`` name and for more names than a call
  state has parameters for.
- ``check_wrapped(envelope, options) -> dict``: ``AgentError`` for a wrapping pattern that also runs
  tools (the wrapper must never sit where a model picks a tool) and for a bad extra-keys option.
  Returns the extra-keys options present in *options* for the template to expand.
- ``tool_timeout(handler_timeout) -> float | None``: the ``timeout_seconds`` of a wrapper tool for
  the host's ``handler_timeout``. ``None``, ``inf`` and any value from ``MAX_TOOL_TIMEOUT_S`` up are
  no limit; ``AgentError`` for anything else that is not a number above 0 (a bool is not one).
- ``callable_registry(envelope, options, callables, *, timeout_seconds=None) -> ToolRegistry``: a
  NEW registry of the wrapped callables of one run, never flagged for approval: the evaluator, or
  one gate tool per gated step of ``options["steps"]`` (``validation_fns`` is a list aligned with
  the steps; a function of an ungated step is ignored). *timeout_seconds* is the host's
  ``handler_timeout`` (``tool_timeout``) and bounds the evaluator and each gate. ``AgentError`` for
  a missing evaluator or a gated step with no function. Empty for a chain with no gate.
- ``applies_position_tool(envelope) -> bool``: the file runs no tool of its own (``requires.tools``
  ``none``) and a ``call`` state of it targets ``debate_position``. Pure, never raises for a loaded
  file.
- ``with_position_tool(envelope, registry) -> ToolRegistry | None``: for such a file a NEW registry
  of *registry*'s tools (none for ``None``) plus ``debate_position``, *registry* itself never
  changed; else *registry* as it is. The tool is pure and read-only:
  ``(proposition={"v": text}, rounds=debate_rounds)`` gives ``0``, or, when the text is empty after
  ``strip()``, the ``round_num`` of the last recorded round whose proposition is not. It returns a
  number and not the text, because the value in a primitive's record is cut at
  ``MAX_RETURN_VALUE_CHARS``.

The ``evaluation_fn`` tool takes ``output``, ``task`` and one parameter per extra key
(``{"v": value}``, so an absent key is a value like any other and never ``inputs_missing``). The
callable receives the output as text and a dict of ``task`` plus the extra keys that have a value,
and nothing else of the context; an internal or secret-looking entry inside such a value is dropped
at every depth (``clean_context_keys``). A callable that raises, returns no ``EvaluationResult`` or
outlives the timeout (the call ends ``failed/tool_timeout``) is a failed verdict. The tool returns
the DECLARED fields of ``EvaluationResult`` alone (a subclass's own fields are dropped) as JSON data
of at most ``MAX_RETURN_VALUE_CHARS`` characters (the feedback is shortened, never the verdict): the
document reads the verdict from the call record, where the engine replaces a larger value by a
marker, and a pass would read as a failure.

A gate tool takes ``chain_step_result`` (``{"v": value}``), ``task`` and one parameter per extra
key. The validation function receives a dict of those that have a value and nothing else of the
context; the step result is passed as the step produced it, an extra value is filtered as the
evaluator's are. The tool returns ``{"ok": bool(verdict), "passed": verdict}`` (``passed`` is what
``gate_passed`` records: the verdict itself when it is JSON of at most ``_MAX_VERDICT_CHARS``, a
longer text cut, else its truth value). A function that raises (or whose verdict has no truth value)
is a failed call: the chain records nothing for that step and goes on.
"""

from __future__ import annotations

import json
import math
import numbers
from collections.abc import Callable, Mapping
from typing import Any

from fsm_llm.agents.constants import Defaults, LogMessages
from fsm_llm.agents.definitions import EvaluationResult
from fsm_llm.agents.pattern_chain import gate_tool_name
from fsm_llm.agents.recording import artifact_text
from fsm_llm.agents.run_guards import run_evaluation_fn
from fsm_llm.context import clean_context_keys
from fsm_llm.core.definitions import DEFAULT_CALL_RESULT_KEY, AgentError
from fsm_llm.core.definitions.executable import ExecutableEnvelope
from fsm_llm.core.definitions.kinds import checked_public_names
from fsm_llm.core.definitions.limits import ARRIVAL_MAX_KEYS
from fsm_llm.engine.kinds.call_records import MAX_RETURN_VALUE_CHARS
from fsm_llm.logging import logger
from fsm_llm.tools import READ_ONLY_ANNOTATIONS, ToolDefinition, ToolRegistry

__all__ = [
    "CALLABLE_TOOLS",
    "EVALUATION_TOOL",
    "EXTRA_KEYS_OPTION",
    "GATE_CALLABLES",
    "GATE_KEYS_OPTION",
    "POSITION_TOOL",
    "applies_position_tool",
    "callable_registry",
    "check_wrapped",
    "checked_extra_keys",
    "tool_timeout",
    "with_position_tool",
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
#: The built-in primitive ``patterns/debate.json`` applies.
POSITION_TOOL = "debate_position"

#: The parameters the tool always has; an extra key may not take their place.
_FIXED = ("output", "task")
#: The parameters a gate tool always has.
_GATE_FIXED = ("chain_step_result", "task")
#: The one key of the wrapper object an extra value travels in.
_VALUE = "v"
_CUT = " [cut]"
_MAX_VERDICT_CHARS = 1_000


def wrapped_callables(envelope: ExecutableEnvelope) -> frozenset[str]:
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


def check_wrapped(
    envelope: ExecutableEnvelope, options: Mapping[str, Any]
) -> dict[str, list[str]]:
    """Refuse a wrapping pattern that also runs tools, and a bad extra-keys option; return the
    extra-keys options present in *options* with duplicates dropped."""
    wrapped = wrapped_callables(envelope)
    if not wrapped:
        return {}
    # DECISION plan-2026-12-07T050529-791517ca/D-011
    # The wrapper lives in a registry of its own. Do NOT register it on the agent's `tools` or on
    # a registry a caller gave, and do NOT allow it in a pattern that also runs tools: a model
    # that names a tool would then reach the host's evaluator or gate. See decisions.md D-011.
    if envelope.requires.tools != "none":
        raise AgentError(
            f"pattern {envelope.id!r} wraps {sorted(wrapped)} as a tool "
            "and also runs tools: the wrapper must never sit where a model picks a tool"
        )
    checked: dict[str, list[str]] = {}
    if EVALUATION_TOOL in wrapped:
        checked[EXTRA_KEYS_OPTION] = _extra_keys(options)
    if GATE_CALLABLES in wrapped:
        checked[GATE_KEYS_OPTION] = _gate_keys(options)
    return {name: keys for name, keys in checked.items() if name in options}


def tool_timeout(handler_timeout: object) -> float | None:
    """The ``timeout_seconds`` of a wrapper tool for the host's ``handler_timeout`` (module text)."""
    if handler_timeout is None:
        return None
    if isinstance(handler_timeout, numbers.Real) and not isinstance(
        handler_timeout, bool
    ):
        value: Any = handler_timeout
        # compared before `float()`: a huge int has no float
        if value >= Defaults.MAX_TOOL_TIMEOUT_S:
            return None
        if value > 0 and (seconds := float(value)) > 0:
            return seconds
    raise AgentError(
        "handler_timeout bounds the host code this pattern runs as a tool: it must "
        "be None or a number of seconds above 0"
    )


def _text(value: object) -> str:
    """*value* as a plain string; ``""`` for ``None`` and for what has no text."""
    if value is None:
        return ""
    try:
        return str.__str__(value) if isinstance(value, str) else str(value)
    except Exception:  # an int past the digit limit, too deep a value, a broken __str__
        return ""


def _score(value: object) -> float:
    """*value* as a finite float, else ``0.0``."""
    if not isinstance(value, numbers.Real):
        return 0.0
    try:
        score = float(value)
    except (ArithmeticError, ValueError):
        return 0.0
    return score if math.isfinite(score) else 0.0


def _bounded_verdict(verdict: EvaluationResult) -> dict[str, Any]:
    """The declared fields of *verdict* as JSON data of at most ``MAX_RETURN_VALUE_CHARS``
    characters; ``passed`` and ``score`` alone when nothing else can be cut. Always returns."""
    criteria = verdict.criteria_met
    feedback = _text(verdict.feedback)
    # Field by field, never `model_dump()`: a subclass's own field is not cut by the loop below,
    # which then never ended. Every pass of the loop makes the data smaller or leaves it.
    data: dict[str, Any] = {
        "passed": verdict.passed is True,
        "score": _score(verdict.score),
        "feedback": feedback,
        "criteria_met": [_text(entry) for entry in criteria]
        if isinstance(criteria, (list, tuple))
        else [],
    }
    kept = len(feedback)
    while (
        len(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
        > MAX_RETURN_VALUE_CHARS
    ):
        if kept > len(data["criteria_met"]):
            kept //= 2
            data["feedback"] = feedback[:kept] + _CUT
        elif data["criteria_met"]:
            data["criteria_met"] = data["criteria_met"][
                : len(data["criteria_met"]) // 2
            ]
        else:
            return {"passed": data["passed"], "score": data["score"]}
    return data


def _evaluation_tool(
    evaluation_fn: Callable[..., Any],
    extra: list[str],
    timeout_seconds: float | None,
) -> ToolDefinition:
    def evaluate(**inputs: Any) -> dict[str, Any]:
        context = _named_context(inputs, extra, EVALUATION_TOOL)
        verdict = _bounded_verdict(
            run_evaluation_fn(evaluation_fn, artifact_text(inputs["output"]), context)
        )
        logger.info(
            LogMessages.EVALUATION.format(
                result="PASSED" if verdict["passed"] else "FAILED",
                score=verdict["score"],
            )
        )
        return verdict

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
        timeout_seconds=timeout_seconds,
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
    envelope: ExecutableEnvelope,
    options: Mapping[str, Any],
    callables: Mapping[str, Any],
    *,
    timeout_seconds: float | None = None,
) -> ToolRegistry:
    """A new registry holding the wrapped callables of one run (see the module text)."""
    check_wrapped(envelope, options)
    # DECISION plan-2026-12-07T050529-791517ca/D-016
    # The host's `handler_timeout` bounds the evaluator as well as a gate, and a timed out
    # evaluation is a FAILING verdict. Do NOT run the evaluator with no limit, and do NOT let a
    # timeout leave no verdict (the old handler shipped such a run as ok). See decisions.md D-016.
    limit = tool_timeout(timeout_seconds)
    if GATE_CALLABLES in wrapped_callables(envelope):
        return _gate_registry(options, callables, limit)
    evaluation_fn = callables.get(EVALUATION_TOOL)
    if not callable(evaluation_fn):
        raise AgentError(
            f"pattern {envelope.id!r} needs the callable {EVALUATION_TOOL!r}"
        )
    return ToolRegistry().register(
        _evaluation_tool(evaluation_fn, _extra_keys(options), limit)
    )


def _position(proposition: Mapping[str, Any], rounds: list[Any]) -> int:
    """The body of ``debate_position`` (see ``with_position_tool`` in the module text)."""
    if artifact_text(proposition[_VALUE]).strip():
        return 0
    for entry in reversed(rounds):
        if artifact_text(entry.get("proposition")).strip():
            return int(entry["round_num"])
    return 0


def position_tool() -> ToolDefinition:
    """A new definition of ``debate_position``."""
    return ToolDefinition(
        name=POSITION_TOOL,
        description="The recorded round that holds the position of a debate.",
        parameter_schema={
            "type": "object",
            "properties": {
                "proposition": {"type": "object"},
                "rounds": {"type": "array"},
            },
            "required": ["proposition", "rounds"],
        },
        execute_fn=_position,
        annotations=READ_ONLY_ANNOTATIONS,
    )


def applies_position_tool(envelope: ExecutableEnvelope) -> bool:
    """Whether a run of this file gets ``debate_position`` (see the module text)."""
    body: Any = envelope.graph.fsm
    return envelope.requires.tools == "none" and any(
        isinstance(state, Mapping)
        and isinstance(call := state.get("call"), Mapping)
        and call.get("target") == POSITION_TOOL
        for state in body.get("states", {}).values()
    )


# DECISION plan-2026-12-08T020008-45124f77/D-002
# `debate_position` goes into a registry of the run's own `API` only. Do NOT register it on a
# registry a caller gave or a model picks tools from (hence `requires.tools` must be "none"), do NOT
# return the proposition text from it (a call record cuts a value at 8,000 characters), and do NOT route its
# `on_failure` back into the debate: a lost restore must end the run failed, never ok. See
# decisions.md D-002.
# DECISION plan-2026-12-08T020008-45124f77/D-003
# Keyed on the call target, not on the id or the class: a host's own copy of the graph with its texts
# written in, run by an `Agent`, needs the tool too (the shipped file runs through `Agent("debate")`,
# which fills its variables). The given registry is copied: do NOT register into it.
# See decisions.md D-003.
def with_position_tool(
    envelope: ExecutableEnvelope, registry: ToolRegistry | None
) -> ToolRegistry | None:
    """A new registry of *registry*'s tools plus ``debate_position`` when the file applies it, else
    *registry* itself (see the module text)."""
    if not applies_position_tool(envelope):
        return registry
    out = ToolRegistry()
    for tool in [] if registry is None else registry.list_tools():
        out.register(tool)
    return out.register(position_tool())


# Moved here with the class that carried it (plan f2de25c6 step 7.1, D-038): the rule binds the file, not a class.
# The rules of `patterns/evaluator_optimizer.json` (a JSON file holds no comment, so they live here):
#
# DECISION plan-2026-09-29T103145-06a5ec0a/D-051: a genuine pass is never forced. Do NOT write
# `forced_stop_reason` anywhere but in `judge`, and there only when the verdict failed: a flag set
# on every transition past the budget made a real pass read as forced_pass.
#
# DECISION plan-2026-09-24T091842-c1d5bfbc/D-022: `judge` honours the turn budget itself (two turns
# a round, `2 * visits.evaluate >= max_iterations`) and forces the output it just judged. Do NOT
# move the budget onto an edge of another state: the run never stopped, or shipped an output no
# evaluation saw.
#
# DECISION plan-2026-09-24T045559-3e4eb3e5/D-013: re-draft every round. Entering `refine` moves the
# output to `previous_output` and clears it, and entering `evaluate` restores it when the refinement
# produced none. Do NOT clear the output without the stash (the refine prompt reads it).
#
# DECISION plan-2026-12-07T050529-791517ca/D-011: the evaluator tool is reached by the literal
# target of `evaluate` only. Do NOT add a tool state to this document that a model's value routes,
# do NOT give `evaluate` a whole-context input, and keep `context_scope` on `output`: without it
# the closing prompt shows the call record, which names the tool. See decisions.md D-011.
#
# DECISION plan-2026-11-05T134105-5ed71cf2/D-010: no `_extract_answer`
# override and no minimum answer length here. The base chain ships the
# judged artifact when it is non-empty ("Paris", "42", "Yes" are
# answers); a `len(x) > 5` floor replaced it with the failure sentence
# under success=True. Do NOT re-add a length test. See decisions.md.
