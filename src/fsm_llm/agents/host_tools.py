"""The host tools a graph pattern applies by NAME.

A graph document holds no callable: host code enters it as a TOOL of the agent's registry and the
document names it: ``evaluator_optimizer`` applies the tool its option ``evaluator`` names (default
``"evaluator"``), ``prompt_chain`` the tool the ``gate`` of each gated ``ChainStep`` names. A ``call``
state targets the name literally, with named inputs. The run's ``API`` gets a NEW registry holding
copies of those tools alone: a model that names a tool must not reach the host's evaluator or gate, and
nothing else of the host's registry is reachable. A copy has the pattern's parameter schema (the host's is
not consulted), the timeout of the tool, else the host's ``handler_timeout`` (``tool_timeout``: ``None``,
``inf`` and a value from ``MAX_TOOL_TIMEOUT_S`` up are no limit, ``AgentError`` for anything else that is
not a number above 0), and the function of the host, called with keywords only:

- the evaluator as ``fn(output=<text>, task=..., <extra key>=<value or None>)``, returning an
  ``EvaluationResult`` or a mapping of its declared fields (typed strictly: only ``True`` passes); a
  raise, a call that outlives the timeout (``failed/tool_timeout``) and any other return is a failed
  verdict. The verdict is cut to ``MAX_RETURN_VALUE_CHARS`` characters (the feedback first), because the
  document reads it from the call record, where the engine replaces a larger value by a marker;
- a gate as ``fn(chain_step_result=<result or None>, task=..., <extra key>=<value or None>)``, returning
  the verdict; the copy returns ``{"ok": bool(verdict), "passed": verdict}`` (``passed`` is what
  ``gate_passed`` records: the verdict itself when it is JSON of at most 1,000 characters, a longer text
  cut, else its truth value). A gate that raises is a failed call: the chain records nothing and goes on.

The extra keys are the option ``evaluation_context_keys`` or ``validation_context_keys``; their values
are cleaned of internal and secret-looking entries at every depth (``clean_context_keys``).

Interface contract (callers: ``Agent``, ``pattern_graph``, ``pattern_inputs``):

- ``applies_host_tools(envelope) -> bool``: the file declares the ``evaluator`` option or is a chain.
- ``host_tools_of(envelope, options) -> HostTools | None``: the tools of one run (``None`` for none, such
  as a chain with no gate). ``AgentError`` for an extra-keys option that is not a list of public names
  (no internal prefix, no reserved or secret-looking name), names a fixed parameter or ``call_result``,
  a dotted or ``$`` name, more names than a call state has parameters for, and for a bad ``evaluator``.
- ``check_host_tools(envelope, options, tools) -> HostTools | None``: that, plus ``AgentError`` for a
  file that also runs tools (``requires.tools`` is not ``"none"``) and for a name *tools* lacks.
- ``host_tool_registry(found, tools, timeout_seconds) -> ToolRegistry``: the NEW registry of the run.
"""

from __future__ import annotations

import json
import numbers
from collections.abc import Mapping
from typing import Any, NamedTuple

from fsm_llm.agents.constants import Defaults
from fsm_llm.agents.definitions import EvaluationResult
from fsm_llm.agents.recording import artifact_text
from fsm_llm.context import clean_context_keys
from fsm_llm.core.definitions import DEFAULT_CALL_RESULT_KEY, AgentError
from fsm_llm.core.definitions.executable import ExecutableEnvelope
from fsm_llm.core.definitions.kinds import checked_public_names
from fsm_llm.core.definitions.limits import ARRIVAL_MAX_KEYS
from fsm_llm.engine.kinds.call_records import MAX_RETURN_VALUE_CHARS
from fsm_llm.tools import ToolDefinition, ToolRegistry

__all__ = [
    "EVALUATOR_OPTION",
    "HostTools",
    "applies_host_tools",
    "check_host_tools",
    "host_tool_registry",
    "host_tools_of",
    "tool_timeout",
]

#: The option naming the evaluator tool of ``evaluator_optimizer``.
EVALUATOR_OPTION = "evaluator"
#: The ``requires.callables`` entry of a chain (the object its constructor needs), which declares the gates.
_CHAIN = "chain"
#: The parameters of each kind of tool, whose names an extra key may not take, and their schemas.
_EVALUATOR_PARAMS: Mapping[str, Any] = {"output": {}, "task": {}}
_GATE_PARAMS: Mapping[str, Any] = {"chain_step_result": {"type": "object"}, "task": {}}
#: The one key of the wrapper object an extra value (and a chain step result) travels in.
_VALUE = "v"
_MAX_VERDICT_CHARS = 1_000


class HostTools(NamedTuple):
    """The host tools one run applies: their names, the extra context keys they are handed and the
    option that names those keys; ``gate`` tells a chain's gates from the evaluator."""

    names: tuple[str, ...]
    extra: tuple[str, ...]
    extra_option: str
    gate: bool

    @property
    def params(self) -> Mapping[str, Any]:
        return _GATE_PARAMS if self.gate else _EVALUATOR_PARAMS


def applies_host_tools(envelope: ExecutableEnvelope) -> bool:
    """Whether *envelope* may apply host tools by name (an ``evaluator`` option or a chain)."""
    return (
        EVALUATOR_OPTION in envelope.body.options_schema.properties
        or _CHAIN in envelope.requires.callables
    )


def _extra_keys(
    value: object, option: str, params: Mapping[str, Any]
) -> tuple[str, ...]:
    try:
        names = checked_public_names(value, argument=option)
    except ValueError as error:
        raise AgentError(str(error)) from error
    refused = (*params, DEFAULT_CALL_RESULT_KEY)
    if bad := [n for n in names if n in refused or "." in n or n.startswith("$")]:
        raise AgentError(
            f"{option} may not name {bad}: {' and '.join(map(repr, params))} are always passed, "
            "the call record is the engine's, a dotted name would be read as a path and a '$' "
            "name as template syntax"
        )
    if len(names) > ARRIVAL_MAX_KEYS - len(params):
        raise AgentError(
            f"{option} may name at most {ARRIVAL_MAX_KEYS - len(params)} keys"
        )
    return tuple(names)


def host_tools_of(
    envelope: ExecutableEnvelope, options: Mapping[str, Any]
) -> HostTools | None:
    """The host tools *envelope* applies for *options* (see the module text)."""
    names: tuple[str, ...]
    if EVALUATOR_OPTION in envelope.body.options_schema.properties:
        name = options.get(EVALUATOR_OPTION)
        if not isinstance(name, str) or not name:
            raise AgentError(
                f"pattern {envelope.id!r} needs the option {EVALUATOR_OPTION!r}: the name of a tool"
            )
        option, names, params = "evaluation_context_keys", (name,), _EVALUATOR_PARAMS
    elif _CHAIN in envelope.requires.callables:
        option, params = "validation_context_keys", _GATE_PARAMS
        names = tuple(
            dict.fromkeys(
                str(step["gate"])
                for step in options.get("steps") or ()
                if step.get("gate")
            )
        )
        if not names:
            return None
    else:
        return None
    keys = _extra_keys(options.get(option, []), option, params)
    return HostTools(names, keys, option, params is _GATE_PARAMS)


def check_host_tools(
    envelope: ExecutableEnvelope,
    options: Mapping[str, Any],
    tools: ToolRegistry | None,
) -> HostTools | None:
    """``host_tools_of``, refused when the file also runs tools or the registry lacks a tool (module text)."""
    if (found := host_tools_of(envelope, options)) is None:
        return None
    # Host tools live in a registry of their own; never on one the model picks from, and never in a pattern that also runs tools (a model could reach the evaluator or gate).
    if envelope.requires.tools != "none":
        raise AgentError(
            f"pattern {envelope.id!r} applies {list(found.names)} as host tools "
            "and also runs tools: they must never sit where a model picks a tool"
        )
    if absent := [n for n in found.names if tools is None or n not in tools]:
        raise AgentError(
            f"pattern {envelope.id!r} applies the tools {absent}, which the registry lacks"
        )
    return found


# The host's `handler_timeout` bounds the evaluator too, and a timed out evaluation is a failing verdict; never run it with no limit or leave no verdict.
def tool_timeout(handler_timeout: object) -> float | None:
    """The ``timeout_seconds`` of a tool for the host's ``handler_timeout`` (module text)."""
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


# A wrong-typed or failed evaluation is a failed verdict, never an unread one (an outage shipped an unverified answer as success) and never an abort: the loop refines on it.
def _verdict(result: object) -> dict[str, Any]:
    """The verdict of an evaluator's return as JSON data of at most ``MAX_RETURN_VALUE_CHARS``
    characters (the feedback is shortened first); a failed verdict for any other return."""
    try:
        data = result.model_dump() if isinstance(result, EvaluationResult) else result
        out = EvaluationResult.model_validate(data, strict=True).model_dump()
    except Exception:  # a return of the wrong type or range, a score no float holds
        out = {
            "passed": False,
            "score": 0.0,
            "feedback": f"Evaluation error: the evaluator returned {type(result).__name__}, no verdict",
            "criteria_met": [],
        }
    # every pass makes the data smaller, and it ends when nothing is left to cut
    while len(
        json.dumps(out, ensure_ascii=False, separators=(",", ":"))
    ) > MAX_RETURN_VALUE_CHARS and (out["criteria_met"] or out["feedback"]):
        if out["criteria_met"]:
            out["criteria_met"] = []
        else:
            out["feedback"] = out["feedback"][: len(out["feedback"]) // 2]
    return out


def _gate_verdict(verdict: Any) -> dict[str, Any]:
    """``{"ok": bool(verdict), "passed": <what gate_passed records>}`` (see the module text)."""
    ok = bool(verdict)
    if isinstance(verdict, str):
        return {"ok": ok, "passed": verdict[:_MAX_VERDICT_CHARS]}
    try:
        fits = len(json.dumps(verdict, allow_nan=False)) <= _MAX_VERDICT_CHARS
    except (TypeError, ValueError, RecursionError):
        fits = False
    return {"ok": ok, "passed": verdict if fits else ok}


def _applied(
    host: ToolDefinition, found: HostTools, timeout_seconds: float | None
) -> ToolDefinition:
    """A copy of *host* the run applies: the pattern's schema, the cleaning and the verdict."""
    inner = host.execute_fn
    if inner is None:
        raise AgentError(f"tool {host.name!r} has no function to apply")

    def apply(**inputs: Any) -> Any:
        named = {name: inputs[name][_VALUE] for name in found.extra}
        # a named value may hold secret or internal entries of its own: drop them at every depth
        cleaned = clean_context_keys(
            {k: v for k, v in named.items() if v is not None},
            host.name,
            remove_none_values=False,
            strip_forbidden_keys=True,
        )
        extra = {name: cleaned.get(name) for name in found.extra}
        if found.gate:
            return _gate_verdict(
                inner(
                    chain_step_result=inputs["chain_step_result"][_VALUE],
                    task=inputs["task"],
                    **extra,
                )
            )
        return _verdict(
            inner(output=artifact_text(inputs["output"]), task=inputs["task"], **extra)
        )

    return host.model_copy(
        update={
            "parameter_schema": {
                "type": "object",
                "properties": {
                    **found.params,
                    **{name: {"type": "object"} for name in found.extra},
                },
                "required": [*found.params, *found.extra],
            },
            "args_model": None,
            "execute_fn": apply,
            "timeout_seconds": host.timeout_seconds
            if host.timeout_seconds is not None
            else timeout_seconds,
        }
    )


def host_tool_registry(
    found: HostTools, tools: ToolRegistry, timeout_seconds: float | None
) -> ToolRegistry:
    """The NEW registry of the host tools of one run (see the module text)."""
    registry = ToolRegistry()
    for name in found.names:
        registry.register(_applied(tools.get(name), found, timeout_seconds))
    return registry


# Moved here with the class that carried it (plan f2de25c6 step 7.1, D-038): the rule binds the file, not a class.
# The rules of `patterns/evaluator_optimizer.json` (a JSON file holds no comment, so they live here):
# A genuine pass is never forced: `forced_stop_reason` is written only in `judge`, and only when the verdict failed.
# `judge` honours the turn budget itself and forces the output it just judged; never move the budget onto an edge of another state.
# Re-draft every round; never clear the output without the `previous_output` stash (the refine prompt reads it).
# The evaluator tool is reached by the literal target of `evaluate` only: no model-routed tool state, no whole-context input, and keep `context_scope` on `output`.
# No `_extract_answer` override and no minimum answer length: "Paris", "42" and "Yes" are answers.
