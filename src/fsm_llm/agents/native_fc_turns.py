"""The turns of a native function-calling run: the bodies of its three private primitives.

``patterns/native_fc.json`` is the loop: three llm states (``call_model``, ``force_final``,
``repair``), each followed by a ``call`` state that applies one function here through
``pattern_primitives`` after the turn committed. No handler and no model call.

Interface contract (each takes the reads that have a value and returns every key it writes, never
``None``; a body that raises fails the call and ``PatternAgent`` raises it to the caller):

- ``run_turn(context, tools, max_tool_turns, force_final_tool, parse_structured)``: the reply of
  ``call_model``. A ``calls`` reply runs every call through ``tools.execute`` and appends the paired
  exchange to the transcript; ``turns`` (the model turns so far) at ``max_tool_turns`` ends the loop
  ``exhausted``; a final reply ends it ``final``; anything else, or a turn with one unrunnable call,
  ``malformed`` with nothing run. At the end it flags the forced turn (the tool has not run) and the
  repair turn (``parse_structured`` is given and the answer does not parse), builds their
  transcripts and the stop reason.
- ``run_forced(context, tools)``: the calls of the forced reply, traced and not fed back.
- ``check_repair(context, parse_structured)``: the repair text becomes the answer only if it parses.
- ``tools``: ``AgentError`` before a call runs when the registry holds a ``requires_approval`` tool.
- ``native_cut``: the cut-off record of the reply, when that reply can be the run's last word.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fsm_llm.agents.constants import (
    ContextKeys,
    NativeFCContextKeys,
    NativeLoopEnd,
    StopReason,
)
from fsm_llm.agents.definitions import AgentStep
from fsm_llm.agents.handlers.approval import call_label
from fsm_llm.agents.handlers.recording import next_step_number
from fsm_llm.agents.tools import flagged_tool_names
from fsm_llm.core.definitions import CONTEXT_KEY_CUT_OFF, AgentError
from fsm_llm.llm import tool_exchange
from fsm_llm.logging import logger
from fsm_llm.tools import ToolCall, ToolRegistry, ToolResult, redact_secret_entries

__all__ = ["check_repair", "run_forced", "run_turn"]

_K = NativeFCContextKeys
_Parse = Callable[[str], Any]

#: The user turn appended for the post-loop constrained-decoding repair (D-002).
#:
#: It is appended so the schema echo `prepare_ollama_messages` performs lands on
#: the LAST message rather than on the original task, which by then is buried
#: under the assistant/tool round-trips.
_REPAIR_PROMPT = (
    "Stop calling tools now. Using everything established above, give the "
    "final answer as a single JSON object matching the required schema, and "
    "nothing else."
)

#: The user turn appended for the post-loop forced-write finalization (D-003).
#: Appended LAST (like `_REPAIR_PROMPT`) so it is the freshest instruction after
#: the read/tool round-trips: stop reading, commit findings via the forced call.
_FORCE_WRITE_PROMPT = (
    "You have gathered enough context. Stop reading now and record your "
    "findings by calling the required tool with your final content."
)


def _shown_call(call: ToolCall) -> ToolCall:
    """The trace copy of an executed call, secret-looking arguments redacted.

    The tool ran with ``call``; the returned trace (read by the monitor)
    gets this copy.
    """
    # DECISION plan-2026-10-01T093600-944e2692/D-027 (carries
    # 06a5ec0a/D-016): the trace, `agent_trace` and logs hold this redacted
    # copy; the tool gets the real arguments. Do NOT trace `call` itself and
    # do NOT add a second matcher: `redact_secret_entries` is the one rule.
    return call.model_copy(
        update={"parameters": redact_secret_entries(call.parameters)}
    )


def _turn_calls(reply: Any) -> list[dict[str, Any]] | None:
    """The calls of a completion result, or ``None`` when any is unrunnable.

    A runnable call is a dict with a non-empty ``name`` and dict
    ``arguments`` (core's normaliser guarantees it for a ``calls`` reply; a
    result planted or damaged in context is refused here, whole turn).
    """
    # DECISION plan-2026-10-01T093600-944e2692/D-033: a call with an empty
    # tool name is malformed, like one with non-object arguments: the whole
    # turn runs nothing and the loop ends `malformed` (core's normaliser
    # already makes a provider turn with a nameless call `kind="malformed"`,
    # D-027). Do NOT run it as an unknown tool and continue the loop (the
    # e1f63a9 behaviour): a nameless call is a garbled turn, not a choice.
    calls = reply.get("calls") if isinstance(reply, dict) else None
    if not isinstance(calls, list) or not calls:
        return None
    for call in calls:
        if not (
            isinstance(call, dict)
            and isinstance(call.get("name"), str)
            and call["name"]
            and isinstance(call.get("arguments"), dict)
        ):
            return None
    return calls


def _trace_step(trace: list[Any], call: ToolCall, result: ToolResult) -> dict[str, Any]:
    """The ``agent_trace`` entry of one executed call, parameters redacted.

    Same shape as the ReAct executor's entry (``_build_trace`` reads
    ``action`` and ``tool_input``; ``tool_status`` is ``result.status``): the
    call ran with ``call``, the trace holds the ``_shown_call`` copy (D-016 of
    plan 06a5ec0a).
    """
    step = AgentStep(
        iteration=next_step_number(trace),
        action=call_label(call.tool_name, call.parameters),
        observation=result.observation,
    ).model_dump(mode="json")
    step["tool_input"] = _shown_call(call).parameters
    step[ContextKeys.TOOL_STATUS] = result.status
    return step


def _traced_tool_names(trace: Any) -> set[str]:
    """Names of the tools executed so far, read off ``agent_trace``."""
    if not isinstance(trace, list):
        return set()
    return {
        str(step.get("action", "")).split("(")[0]
        for step in trace
        if isinstance(step, dict)
    }


def _execute(tools: ToolRegistry, entry: dict[str, Any], trace: list[Any]) -> str:
    """Run one call through ``tools.execute``; trace it; return its text.

    The text is ``ToolResult.observation`` (the summary, prefixed ``[TOOL FAILED]`` for a failed
    call and ``[TOOL OUTCOME UNKNOWN]`` for a timed-out one).
    """
    # no approval path here: a flagged tool, also one registered since the run began
    if flagged := flagged_tool_names(tools):
        raise AgentError(
            "native function calling has no human-in-the-loop approval, but tools "
            f"{flagged} have requires_approval=True"
        )
    call = ToolCall(tool_name=entry["name"], parameters=entry["arguments"])
    result = tools.execute(call)
    trace.append(_trace_step(trace, call, result))
    return result.observation


def _stop_reason(how: str, answer: str) -> str:
    """The ``forced_stop_reason`` of a loop that ended *how* with *answer*, ``""`` for success."""
    # DECISION plan-2026-10-01T093600-944e2692/D-027 (carries
    # bf7ffe24/D-005): success = the loop reached a tool-call-free final
    # turn AND the answer (after any repair) is not blank. Do NOT count
    # "a tool ran" as success (three live runs that wrote nothing read as
    # success) and do NOT let a repair relabel an exhausted or malformed
    # loop a success. The verdict reaches `success` only through the one
    # seam (`_run_outcome`, D-028). See decisions.md D-027.
    if how == NativeLoopEnd.EXHAUSTED:
        return StopReason.MAX_ITERATIONS.value
    if how != NativeLoopEnd.FINAL or not answer.strip():
        return StopReason.NO_RESULT.value
    return ""


def run_turn(
    context: dict[str, Any],
    *,
    tools: ToolRegistry,
    max_tool_turns: int,
    force_final_tool: str | None,
    parse_structured: _Parse | None,
) -> dict[str, Any]:
    """The reply of one loop turn: run its calls or end the loop (see the module text)."""
    # DECISION plan-2026-10-01T093600-944e2692/D-027 (carries
    # bf7ffe24/D-016): a malformed tool turn ends the LOOP, not the run:
    # the trace and answer gathered so far survive and the post-loop
    # turns still run. Do NOT route it back to `call_model` (the same
    # tools against the same history garbled again on the one measured
    # occurrence) and do NOT raise. A provider outage is not a malformed
    # turn: core raises it and the run fails. See decisions.md D-027.
    reply: Any = context.get(_K.MODEL_REPLY)
    kind = reply.get("kind") if isinstance(reply, dict) else None
    transcript = list(context.get(_K.TRANSCRIPT) or [])
    trace = list(context.get(_K.TRACE) or [])
    calls = _turn_calls(reply) if kind == "calls" else None
    how, answer = "", ""
    if kind == "final":
        how, answer = NativeLoopEnd.FINAL, reply.get("text") or ""
    elif calls is None:
        logger.warning(
            "Native function-calling tool turn was malformed or has a call that "
            "cannot run; running none of its calls and ending the loop with the "
            "trace and answer gathered so far."
        )
        how = NativeLoopEnd.MALFORMED
    else:
        observations = [_execute(tools, entry, trace) for entry in calls]
        transcript.extend(tool_exchange(reply.get("text"), calls, observations))
        if context["turns"] >= max_tool_turns:
            logger.warning(
                "NativeFunctionCallingReactAgent hit max_iterations without a "
                "final answer."
            )
            how = NativeLoopEnd.EXHAUSTED
    force = bool(how and force_final_tool) and (
        force_final_tool not in _traced_tool_names(trace)
    )
    repair = bool(how) and (
        parse_structured is not None and parse_structured(answer) is None
    )
    # DECISION plan-2026-10-01T093600-944e2692/D-009: each post-loop turn sends its OWN copy
    # of the transcript plus one nudge. Do NOT append a nudge to the shared transcript.
    return {
        _K.TRANSCRIPT: transcript,
        _K.FORCE_MESSAGES: [
            *transcript,
            {"role": "user", "content": _FORCE_WRITE_PROMPT},
        ]
        if force
        else [],
        _K.REPAIR_MESSAGES: [*transcript, {"role": "user", "content": _REPAIR_PROMPT}]
        if repair
        else [],
        _K.TRACE: trace,
        _K.ANSWER: answer,
        _K.LOOP_END: how,
        _K.FORCE_PENDING: force,
        _K.REPAIR_PENDING: repair,
        _K.STOP: _stop_reason(how, answer) if how else "",
        _K.CUT: {} if kind == "calls" else context.get(CONTEXT_KEY_CUT_OFF) or {},
    }


def run_forced(context: dict[str, Any], *, tools: ToolRegistry) -> dict[str, Any]:
    """The forced reply: run its calls. A malformed one runs nothing and keeps the rest."""
    # DECISION plan-2026-10-01T093600-944e2692/D-027 (carries
    # bb230f18/D-003): the forced write is the MODEL's call (named
    # `tool_choice`, tools only, never `response_format`), made at most
    # once after the loop, run through `tools.execute` like every
    # other tool call, never around the registry. Do NOT synthesise the call
    # in the driver, do NOT loop, and do NOT let a malformed forced turn
    # touch the answer or success. See decisions.md D-027.
    reply = context.get(_K.FORCED_REPLY)
    kind = reply.get("kind") if isinstance(reply, dict) else None
    calls = _turn_calls(reply) if kind == "calls" else None
    trace = list(context.get(_K.TRACE) or [])
    if calls is None and kind != "final":
        logger.warning(
            "Forced-write turn was malformed; keeping the trace and answer gathered so far."
        )
    for entry in calls or ():
        _execute(tools, entry, trace)
    return {
        _K.TRACE: trace,
        _K.FORCE_PENDING: False,
        _K.CUT: context.get(CONTEXT_KEY_CUT_OFF) or {},
    }


def check_repair(
    context: dict[str, Any], *, parse_structured: _Parse | None
) -> dict[str, Any]:
    """The repair reply: it becomes the answer only if it parses, so a run that had a usable
    answer is never regressed."""
    reply = context.get(_K.REPAIR_REPLY)
    text = (reply.get("text") if isinstance(reply, dict) else None) or ""
    answer = context.get(_K.ANSWER) or ""
    if parse_structured is not None and parse_structured(text) is not None:
        answer = text
    else:
        logger.info("Repair turn did not parse against the output schema; discarded")
    return {
        _K.ANSWER: answer,
        _K.REPAIR_PENDING: False,
        _K.STOP: _stop_reason(context.get(_K.LOOP_END) or "", answer),
        _K.CUT: context.get(CONTEXT_KEY_CUT_OFF) or {},
    }
