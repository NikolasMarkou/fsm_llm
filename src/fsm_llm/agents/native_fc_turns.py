"""The turns of a native function-calling run: the bodies of its three primitives.

Each of the three llm states of ``patterns/native_fc.json`` is followed by a ``call``
state that applies one function here. A body returns every key it writes, never
``None``, and makes no model call. There is no approval path: a registry holding a
``requires_approval`` tool is an ``AgentError`` before a call runs.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from fsm_llm.agents.constants import (
    ContextKeys,
    NativeFCContextKeys,
    NativeLoopEnd,
    StopReason,
)
from fsm_llm.agents.recording import call_label, next_step_number, trace_entry
from fsm_llm.agents.tools import refuse_flagged_tools
from fsm_llm.core.codes import Status
from fsm_llm.core.definitions import CONTEXT_KEY_CUT_OFF
from fsm_llm.core.definitions.results import llm_reply
from fsm_llm.llm import tool_exchange
from fsm_llm.logging import logger
from fsm_llm.tools import ToolCall, ToolRegistry, ToolResult, redact_secret_entries

__all__ = ["check_repair", "run_forced", "run_turn"]

_K = NativeFCContextKeys
_Parse = Callable[[str], Any]

#: The user turn appended for the post-loop constrained-decoding repair.
#:
#: It is appended so the schema echo `prepare_ollama_messages` performs lands on
#: the LAST message rather than on the original task, which by then is buried
#: under the assistant/tool round-trips.
_REPAIR_PROMPT = (
    "Stop calling tools now. Using everything established above, give the "
    "final answer as a single JSON object matching the required schema, and "
    "nothing else."
)

#: The user turn appended for the post-loop forced-write finalization.
#: Appended LAST (like `_REPAIR_PROMPT`) so it is the freshest instruction after
#: the read/tool round-trips: stop reading, commit findings via the forced call.
_FORCE_WRITE_PROMPT = (
    "You have gathered enough context. Stop reading now and record your "
    "findings by calling the required tool with your final content."
)


def _shown_call(call: ToolCall) -> ToolCall:
    """The trace copy of an executed call, secret-looking arguments redacted."""
    # The trace, `agent_trace` and logs hold this redacted copy while the tool gets the real arguments; never trace `call` itself, and `redact_secret_entries` is the one matcher.
    return call.model_copy(
        update={"parameters": redact_secret_entries(call.parameters)}
    )


def _ok_reply(record: Any) -> dict[str, Any]:
    """The ``{text, calls}`` of an llm record, or ``{}`` for a failed or missing one."""
    reply = llm_reply(record)
    return reply if reply and record.get("status") == Status.OK.value else {}


def _turn_calls(calls: Any) -> list[dict[str, Any]] | None:
    """The *calls* of an llm record, or ``None`` when any is unrunnable.

    A runnable call is a dict with a non-empty ``name`` and dict ``arguments``.
    """
    # A call with an empty tool name is malformed: the whole turn runs nothing and the loop ends `malformed`; never run it as an unknown tool and continue.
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
    """The ``agent_trace`` entry of one executed call, parameters redacted."""
    step = trace_entry(
        next_step_number(trace),
        action=call_label(call.tool_name, call.parameters),
        observation=result.observation,
    )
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
    """Run one call through ``tools.execute``; trace it; return its observation text."""
    # no approval path here: a flagged tool, also one registered since the run began
    refuse_flagged_tools(tools, "native function calling")
    call = ToolCall(tool_name=entry["name"], parameters=entry["arguments"])
    result = tools.execute(call)
    trace.append(_trace_step(trace, call, result))
    return result.observation


def _execute_all(
    tools: ToolRegistry,
    calls: list[dict[str, Any]],
    trace: list[Any],
    stopped: Callable[[], bool],
) -> list[str]:
    """``_execute`` of *calls* in order; the ones left when *stopped* turns true do not run."""
    observations: list[str] = []
    for entry in calls:
        if stopped():
            logger.warning("The run was stopped: its remaining tool calls do not run")
            break
        observations.append(_execute(tools, entry, trace))
    return observations


def _stop_reason(how: str, answer: str) -> str:
    """The ``forced_stop_reason`` of a loop that ended *how*, ``""`` for success."""
    # Success is a tool-call-free final turn with a non-blank answer; never count "a tool ran" as success, and a repair never relabels an exhausted or malformed loop.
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
    stopped: Callable[[], bool] = lambda: False,
) -> dict[str, Any]:
    """The reply of ``call_model``: run its calls (none once *stopped*) or end the loop.

    The loop ends ``final`` on a final reply, ``exhausted`` at *max_tool_turns* and
    ``malformed`` (nothing run) on anything else. At the end it flags the forced turn
    and the repair turn and builds their transcripts and the stop reason.
    """
    # A malformed tool turn ends the loop, not the run: the trace and answer so far survive and the post-loop turns still run; never route it back to `call_model`, never raise.
    reply = _ok_reply(context.get(_K.MODEL_REPLY))
    transcript = list(context.get(_K.TRANSCRIPT) or [])
    trace = list(context.get(_K.TRACE) or [])
    asked = bool(reply.get("calls"))
    calls = _turn_calls(reply["calls"]) if asked else None
    how, answer = "", ""
    if reply and not asked:
        how, answer = NativeLoopEnd.FINAL, reply.get("text") or ""
    elif calls is None:
        logger.warning(
            "Native function-calling tool turn was malformed or has a call that "
            "cannot run; running none of its calls and ending the loop with the "
            "trace and answer gathered so far."
        )
        how = NativeLoopEnd.MALFORMED
    else:
        observations = _execute_all(tools, calls, trace, stopped)
        # a stopped run answers only the calls it ran: the exchange stays paired
        if observations:
            transcript.extend(
                tool_exchange(
                    reply.get("text"), calls[: len(observations)], observations
                )
            )
        if context["turns"] >= max_tool_turns:
            logger.warning("native_fc hit max_iterations without a final answer.")
            how = NativeLoopEnd.EXHAUSTED
    force = bool(how and force_final_tool) and (
        force_final_tool not in _traced_tool_names(trace)
    )
    repair = bool(how) and (
        parse_structured is not None and parse_structured(answer) is None
    )
    # Each post-loop turn sends its own copy of the transcript plus one nudge; never append a nudge to the shared transcript.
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
        _K.CUT: not asked and _was_cut(context, _K.MODEL_REPLY),
    }


def _was_cut(context: Mapping[str, Any], reply_key: str) -> bool:
    return reply_key in (context.get(CONTEXT_KEY_CUT_OFF) or {}).get("fields", ())


def run_forced(
    context: dict[str, Any],
    *,
    tools: ToolRegistry,
    stopped: Callable[[], bool] = lambda: False,
) -> dict[str, Any]:
    """The forced reply: run its calls, traced and not fed back.

    A malformed reply runs nothing and keeps the rest.
    """
    # The forced write is the model's call, made at most once after the loop and run through `tools.execute`; never synthesise it or loop, and a malformed forced turn never touches the answer.
    reply = _ok_reply(context.get(_K.FORCED_REPLY))
    asked = bool(reply.get("calls"))
    calls = _turn_calls(reply["calls"]) if asked else None
    trace = list(context.get(_K.TRACE) or [])
    if calls is None and (asked or not reply):
        logger.warning(
            "Forced-write turn was malformed; keeping the trace and answer gathered so far."
        )
    _execute_all(tools, calls or [], trace, stopped)
    return {
        _K.TRACE: trace,
        _K.FORCE_PENDING: False,
        _K.CUT: _was_cut(context, _K.FORCED_REPLY),
    }


def check_repair(
    context: dict[str, Any], *, parse_structured: _Parse | None
) -> dict[str, Any]:
    """The repair reply: it becomes the answer only if it parses.

    A run that had a usable answer is never regressed.
    """
    text = llm_reply(context.get(_K.REPAIR_REPLY)).get("text") or ""
    answer = context.get(_K.ANSWER) or ""
    if parse_structured is not None and parse_structured(text) is not None:
        answer = text
    else:
        logger.info("Repair turn did not parse against the output schema; discarded")
    return {
        _K.ANSWER: answer,
        _K.REPAIR_PENDING: False,
        _K.STOP: _stop_reason(context.get(_K.LOOP_END) or "", answer),
        _K.CUT: _was_cut(context, _K.REPAIR_REPLY),
    }
