"""The turns of a native function-calling run: the bodies of its private primitives.

Each llm state of ``patterns/native_fc.json`` is followed by ``call`` states that apply
one function here. A body returns every key it writes, never ``None``, and makes no model
call. It runs no tool either: a ``parallel`` state of the graph applies the calls of a
turn, one after another, between ``read_calls`` and the body that writes them down.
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
from fsm_llm.agents.recording import (
    call_label,
    call_observation,
    next_step_number,
    trace_entry,
)
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import CONTEXT_KEY_CUT_OFF
from fsm_llm.core.definitions.limits import PARALLEL_MAX_BRANCHES
from fsm_llm.core.definitions.results import llm_reply
from fsm_llm.llm import tool_exchange
from fsm_llm.logging import logger
from fsm_llm.tools import redact_secret_entries

__all__ = ["check_repair", "read_calls", "record_forced", "record_turn"]

_K = NativeFCContextKeys
_Parse = Callable[[str], Any]
_Fit = Callable[[str, Any], dict[str, Any]]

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


def _ok_reply(record: Any) -> dict[str, Any]:
    """The ``{text, calls}`` of an llm record, or ``{}`` for a failed or missing one."""
    reply = llm_reply(record)
    return reply if reply and record.get("status") == Status.OK.value else {}


def _turn_calls(calls: Any) -> list[dict[str, Any]] | None:
    """The *calls* of an llm record, or ``None`` when any is unrunnable.

    A runnable call is a dict with a non-empty ``name`` and dict ``arguments``; a turn
    holds at most ``PARALLEL_MAX_BRANCHES`` of them.
    """
    # A call with an empty tool name is malformed: the whole turn runs nothing and the loop ends `malformed`; never run it as an unknown tool and continue.
    if not isinstance(calls, list) or not 0 < len(calls) <= PARALLEL_MAX_BRANCHES:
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


def read_calls(context: dict[str, Any], *, fit: _Fit) -> dict[str, Any]:
    """The tool calls of the reply, ready for the state that applies them.

    ``[]`` for a reply that asks for none and for a turn with a call that cannot run. *fit*
    makes the argument object the tool declares from the one the model wrote.
    """
    calls = _turn_calls(_ok_reply(context.get("reply")).get("calls")) or []
    return {
        _K.CALLS: [
            {"name": c["name"], "arguments": fit(c["name"], c["arguments"])}
            for c in calls
        ]
    }


#: Why an entry of the ``parallel`` state holds no outcome: its tool was never started.
_NOT_STARTED = {Reason.CANCELLED.value, Reason.BUDGET_SPENT.value}


def _write_down(context: Mapping[str, Any], trace: list[Any]) -> list[str]:
    """The observations of the calls the graph just ran, each added to *trace*.

    The calls a stopped run never started are left out: they are the last ones.
    """
    calls = context.get(_K.CALLS) or []
    results = context.get(_K.RESULTS) or [None] * len(calls)
    observations: list[str] = []
    for call, entry in zip(calls, results, strict=False):
        if isinstance(entry, dict) and entry.get("reason") in _NOT_STARTED:
            logger.warning("The run was stopped: its remaining tool calls did not run")
            break
        name = call["name"]
        # The trace, `agent_trace` and logs hold this redacted copy while the tool got the real arguments; `redact_secret_entries` is the one matcher.
        shown = redact_secret_entries(call["arguments"])
        observation, status = call_observation(name, entry)
        step = trace_entry(
            next_step_number(trace),
            action=call_label(name, shown),
            observation=observation,
        )
        trace.append({**step, "tool_input": shown, ContextKeys.TOOL_STATUS: status})
        observations.append(observation)
    return observations


def _traced_tool_names(trace: Any) -> set[str]:
    """Names of the tools executed so far, read off ``agent_trace``."""
    if not isinstance(trace, list):
        return set()
    return {
        str(step.get("action", "")).split("(")[0]
        for step in trace
        if isinstance(step, dict)
    }


def _stop_reason(how: str, answer: str) -> str:
    """The ``forced_stop_reason`` of a loop that ended *how*, ``""`` for success."""
    # Success is a tool-call-free final turn with a non-blank answer; never count "a tool ran" as success, and a repair never relabels an exhausted or malformed loop.
    if how == NativeLoopEnd.EXHAUSTED:
        return StopReason.MAX_ITERATIONS.value
    if how != NativeLoopEnd.FINAL or not answer.strip():
        return StopReason.NO_RESULT.value
    return ""


def record_turn(
    context: dict[str, Any],
    *,
    max_tool_turns: int,
    force_final_tool: str | None,
    parse_structured: _Parse | None,
) -> dict[str, Any]:
    """The reply of ``call_model``: write down the calls that ran, or end the loop.

    The loop ends ``final`` on a final reply, ``exhausted`` at *max_tool_turns* and
    ``malformed`` (nothing ran) on anything else. At the end it flags the forced turn
    and the repair turn and builds their transcripts and the stop reason.
    """
    # A malformed tool turn ends the loop, not the run: the trace and answer so far survive and the post-loop turns still run; never route it back to `call_model`, never raise.
    reply = _ok_reply(context.get(_K.MODEL_REPLY))
    transcript = list(context.get(_K.TRANSCRIPT) or [])
    trace = list(context.get(_K.TRACE) or [])
    asked = bool(reply.get("calls"))
    how, answer = "", ""
    if reply and not asked:
        how, answer = NativeLoopEnd.FINAL, reply.get("text") or ""
    elif not context.get(_K.CALLS):
        logger.warning(
            "Native function-calling tool turn was malformed or has a call that "
            "cannot run; running none of its calls and ending the loop with the "
            "trace and answer gathered so far."
        )
        how = NativeLoopEnd.MALFORMED
    else:
        observations = _write_down(context, trace)
        # a stopped run answers only the calls it ran: the exchange stays paired
        if observations:
            transcript.extend(
                tool_exchange(
                    reply.get("text"),
                    reply["calls"][: len(observations)],
                    observations,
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


def record_forced(context: dict[str, Any]) -> dict[str, Any]:
    """The forced reply: write down the calls that ran, traced and not fed back.

    A malformed reply ran nothing and keeps the rest.
    """
    # The forced write is the model's call, made at most once after the loop; never synthesise it or loop, and a malformed forced turn never touches the answer.
    reply = _ok_reply(context.get(_K.FORCED_REPLY))
    trace = list(context.get(_K.TRACE) or [])
    if not reply or (reply.get("calls") and not context.get(_K.CALLS)):
        logger.warning(
            "Forced-write turn was malformed; keeping the trace and answer gathered so far."
        )
    _write_down(context, trace)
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
