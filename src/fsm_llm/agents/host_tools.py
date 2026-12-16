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
    # DECISION plan-2026-12-07T050529-791517ca/D-011
    # The host tools live in a registry of their own. Do NOT register them on a registry the model
    # picks tools from, and do NOT allow them in a pattern that also runs tools: a model that names
    # a tool would then reach the host's evaluator or gate. See decisions.md D-011.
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


# DECISION plan-2026-12-07T050529-791517ca/D-016
# The host's `handler_timeout` bounds the evaluator as well as a gate, and a timed out
# evaluation is a FAILING verdict. Do NOT run the evaluator with no limit, and do NOT let a
# timeout leave no verdict (the old handler shipped such a run as ok). See decisions.md D-016.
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


# DECISION plan-2026-11-05T134105-5ed71cf2/D-012
# Do NOT let a wrong-typed return leave the verdict unread: an evaluation that fails any other way
# once left no verdict, and the loop took the model's own (Reflexion) or shipped the first draft
# (EvaluatorOptimizer), so an outage of the caller's verifier shipped an unverified answer as a
# success. A raise is the engine's `failed` call, which the document reads as a failed verdict too.
# Do NOT abort the run instead: the loop refines on a failed verdict. See decisions.md D-012.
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
