"""The primitive part of ``settle``: apply a tool in place after the turn committed.

The call executor (``engine/kinds/call.py``) DECIDES in Pass 1 or on arrival: for a target that
is a tool it writes a ``running`` record of ``mode: primitive`` as handler-only turn data,
which rolls back with the turn, and runs nothing. ``settle`` (``calls.py``) hands that record
to this module after the commit. No frame is pushed and nothing is popped.

Interface contract (``api`` is an ``API``, ``root_id`` its root conversation id):

- ``settle_primitive(api, root_id, frames, state, config, data, refuse) -> bool``: applies such
  a record at the top frame. ``True`` when it ended the call with a FINAL record; ``False``
  when the conversation moved on during an approval ask (nothing written, nothing run) or the
  answer is pending (step 3). In this order:

  1. A record that already carries ``started`` is one whose tool was started and whose end
     never landed (a cancel, a crash, a restore of a snapshot taken mid-run): the call ends
     ``failed/run_lost`` and the tool is NEVER run again. The outcome of that run is unknown.
  2. Target, primitive, inputs, role and approval flag are derived again from the PARENT's own
     definition and context, never from the record. A state that wears a role, a name that is
     not a tool now, a missing source, or an input that is missing or does not fit the tool's
     parameter schema ends the call with its reason and runs nothing.
  3. ``review`` (``primitive_approval.py``), the one approval gate, judges the call. A refusal
     ends it ``approval_required``, ``approval_denied`` or ``cancelled`` with no marker; a
     granted call runs with ``gated=True`` on the inputs the grant was bound to. A PENDING
     answer (plan 9ee64bbc D-033) runs nothing and returns ``False``: the record stays
     ``running`` with ``awaiting: "approval"`` (written once) and no marker, so
     ``awaits_approval`` and ``suspension_of`` read it, and the next entry asks again.
  4. The ``started`` marker is written (``update_context``: the record plus ``started: true``),
     the durable fact that the run began. There is no ``await`` between the marker and the
     start of the tool.
  5. The tool runs ONCE through ``ToolSource.execute`` on a worker thread (``aoffload``), under
     the turn scope of the root (``event_scope``), so the tool seam of ``ToolRegistry.execute``
     writes ``tool/call`` and ``tool/result``; there is no second event path. The tool's own
     ``timeout_seconds`` is the only bound (``max_steps`` and ``max_seconds`` of the call do
     not apply).
  6. ONE ``update_context`` writes the declared ``returns`` and the final record. ``returns``
     maps a parent key to an output, and the outputs of a primitive are ``value`` and
     ``value.<field>`` (the rest of the name is one key of a dict result, not a path). A parent
     key may be internal only as the ``messages_key`` of an llm state of the definition: it
     takes a list alone, and the record of such a call holds no ``value``. A declared entry
     naming another output, a tool that returned ``None``, a field of a result that is no dict
     and a field that is absent or ``None`` end ``failed/return_keys_missing`` and merge
     nothing. A declared return takes the WHOLE JSON-safe value; one over
     ``MAX_PRIMITIVE_RETURN_CHARS`` characters of JSON ends the call the same way, with a
     WARNING naming the sizes. The record's ``value`` is cut (``bounded_value``). A failed tool
     ends ``failed`` with ``tool_timeout`` (the engine stopped waiting: the outcome is
     unknown), ``inputs_missing`` (the arguments did not bind) or ``unexpected_error``; the
     exception text never reaches the record.
- A ``CancelledError`` (or any ``BaseException``) while the tool runs propagates and leaves the
  record ``running`` with the marker: the next entry ends it ``failed/run_lost``, the tool
  keeps running on its worker thread and a late result is dropped.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Mapping
from typing import TYPE_CHECKING, Any

from fsm_llm.aio import aoffload
from fsm_llm.constants import has_internal_prefix
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import CallStateConfig, State
from fsm_llm.engine.kinds.call_inputs import call_inputs
from fsm_llm.engine.kinds.call_records import (
    MAX_PRIMITIVE_RETURN_CHARS,
    bounded_value,
    chosen_target,
    final_record,
    is_running_in_mode,
)
from fsm_llm.engine.kinds.primitives import (
    needs_approval,
    primitive_input_problem,
    primitive_or_none,
    tool_source,
)
from fsm_llm.engine.kinds.targets import TARGET_MODE_PRIMITIVE, ResolvedPrimitive
from fsm_llm.logging import logger
from fsm_llm.runtime import to_jsonable

from .events import event_scope
from .primitive_approval import review

if TYPE_CHECKING:
    from .stack import FSMStackFrame
    from .surface import _ApiSurface

__all__ = [
    "AWAITING",
    "PRIMITIVE_OUTPUT",
    "STARTED",
    "awaits_approval",
    "failure_reason",
    "frame_is_top",
    "returned",
    "settle_primitive",
]

#: The one output a primitive has: the value the tool returned (``returns`` maps it to a parent key).
PRIMITIVE_OUTPUT = "value"

#: The marker key of a record whose tool was started.
STARTED = "started"

#: The key a ``running`` record carries, with the value ``"approval"``, while its approver's
#: answer is pending (D-033): a hint for ``suspension_of``, never an answer.
AWAITING = "awaiting"
_APPROVAL = "approval"


def awaits_approval(record: Any, state_id: str) -> bool:
    """Whether *record* is the state's own ``running`` primitive record whose approver answered
    pending: ``awaiting: "approval"`` and no ``started`` marker. Never raises."""
    return (
        is_running_in_mode(record, state_id, TARGET_MODE_PRIMITIVE)
        and record.get(AWAITING) == _APPROVAL
        and record.get(STARTED) is None
    )


#: What ``settle`` calls to write the final record of a call it cannot run (``call_push._refuse``).
_Refuse = Callable[..., Awaitable[None]]


def frame_is_top(
    api: _ApiSurface, root_id: str, top: FSMStackFrame, state_id: str
) -> bool:
    """Whether *top* is still the top frame of ``root_id``'s stack, idle, in the state *state_id*.

    Contract: read after a tool ran, before a final record is written with ``update_context``
    (which writes to the TOP frame, so a tool that pushed a frame on its own conversation would
    otherwise receive the record in the child). ``False`` for a frame that is gone, has a turn in
    flight, changed state or is no longer the top. Never raises; takes no turn gate.
    """
    peek = api.fsm_manager.peek_turn(top.conversation_id)
    if peek is None or peek[1] or peek[0] != state_id:
        return False
    with api._stack_lock:
        frames = api.conversation_stacks.get(root_id) or []
        return bool(frames) and frames[-1].conversation_id == top.conversation_id


# Plan 31d45e86 D-019 (prose, no anchor token: the plan's anchors are not in the manifest yet).
# A tool of a `call` state runs in `settle`, AFTER the turn committed, once, behind a durable
# `started` marker. Do NOT run it in Pass 1 (a turn that rolls back, or is cancelled, would keep
# the side effect with the state restored: the cost AGENTS.md already names for Pass 1 handlers),
# do NOT take the target, the inputs or the approval flag from the record (a forged `call_result`
# would run whatever it names: re-derive them from the parent's own definition and context), do NOT
# re-run a record that carries `started` (a restart, a restore or a cancel leaves the outcome
# unknown, and a second run of a side-effecting tool is worse than a `run_lost`), do NOT put an
# `await` between the marker and the start of the tool, do NOT catch `BaseException` here (a cancel
# leaves the record `running` and the next entry ends it `run_lost`), do NOT add a second event path
# for the run (the tool seam of `ToolRegistry.execute` writes `tool/call` and `tool/result`) and do
# NOT let the exception text of a tool reach the record. See decisions.md D-019.
async def settle_primitive(
    api: _ApiSurface,
    root_id: str,
    frames: list[FSMStackFrame],
    state: State,
    config: CallStateConfig,
    data: Mapping[str, Any],
    refuse: _Refuse,
) -> bool:
    """Apply the primitive request at the top of the stack (see the module docstring)."""
    top = frames[-1]
    key = config.result_key
    record = data[key]
    target = chosen_target(config, data)
    resolver, tools = api.fsm_manager._scope_for(top.conversation_id)
    primitive: ResolvedPrimitive | None = (
        None
        if target is None
        else primitive_or_none(
            resolver, tools, target, conversation_id=top.conversation_id
        )
    )

    async def end(reason: Reason) -> bool:
        await refuse(api, root_id, state.id, config, reason, target, primitive)
        return True

    if record.get(STARTED) is not None:
        return await end(Reason.RUN_LOST)  # started, never ended: never run twice
    if state.role is not None:
        return await end(
            Reason.PUSH_FAILED
        )  # a role on a call to a tool is refused (a role is carried by a frame only)
    if target is None or primitive is None:
        return await end(Reason.UNKNOWN_TARGET)
    source = tool_source(resolver, tools)
    if source is None:
        return await end(Reason.UNKNOWN_TARGET)
    inputs = call_inputs(config, data, copy_values=True)
    if inputs is None or primitive_input_problem(source, target, inputs) is not None:
        return await end(Reason.INPUTS_MISSING)

    # approval is decided here and nowhere else (primitive_approval.py): after it, no await
    verdict = await review(
        api, root_id, top, state, config, record, data, target,
        needs_approval(source, target, primitive), inputs,
    )  # fmt: skip
    if verdict.stale:
        return False  # the world moved on during an ask: write nothing, run nothing
    # pending (D-033): no marker, nothing runs, and the next entry asks again
    if verdict.awaiting:
        if record.get(AWAITING) != _APPROVAL:
            api.update_context(root_id, {key: {**record, AWAITING: _APPROVAL}})
        return False
    if verdict.reason is not None:
        return await end(verdict.reason)
    inputs = verdict.inputs  # a verdict that runs carries the inputs it was judged on
    if inputs is None or primitive_input_problem(source, target, inputs) is not None:
        return await end(Reason.INPUTS_MISSING)

    from fsm_llm.tools import ToolCall  # lazy: `import fsm_llm` loads no tool layer

    # the marker, then the tool: no await in between
    api.update_context(root_id, {key: {**record, STARTED: True}})
    call = ToolCall(tool_name=target, parameters=inputs)
    with event_scope(api, root_id):
        # DECISION plan-2026-10-01T093600-944e2692/D-008: a call an approver granted runs with
        # `gated=True`, so a RetryingToolRegistry never re-runs it. Do NOT mark it through a context
        # variable or a `ToolCall` field (`ToolCall` is built from model output), and do NOT pass
        # `gated=True` for a call that was not granted on this turn.
        if verdict.gated:
            outcome = await aoffload(source.execute, call, gated=True)
        else:
            outcome = await aoffload(source.execute, call)

    merged: dict[str, Any] = {}
    value: Any = None
    status, reason = Status.OK, None
    if outcome.success:
        value = None if outcome.result is None else bounded_value(outcome.result)
        values = returned(state.id, target, config.returns, outcome.result)
        if values is None:
            status, reason = Status.FAILED, Reason.RETURN_KEYS_MISSING
        else:
            merged = values
    else:
        status, reason = Status.FAILED, failure_reason(outcome)
        logger.warning(
            f"Call state {state.id!r}: tool {target!r} failed ({reason.value})"
        )
    # DECISION plan-2026-12-08T223831-e2f26d0e/D-033
    # `update_context` writes to the TOP frame: a tool that pushed a frame on its own conversation
    # (or ended it) must not receive the final record in the child. Do NOT write it then and do NOT
    # search for the frame: the record stays `running` with its marker and the next entry ends it
    # `run_lost`, as for a cancel. See decisions.md D-033.
    if not frame_is_top(api, root_id, top, state.id):
        logger.warning(
            f"Call state {state.id!r}: the conversation moved on while tool {target!r} "
            "ran; the result is not written"
        )
        return False
    final = final_record(
        state.id, status, reason, target, primitive.template_identity, None
    )
    # the record is public: it never holds a second copy of what went into a transcript
    if any(has_internal_prefix(name) for name in config.returns):
        value = None
    if value is not None and status is Status.OK:
        final[PRIMITIVE_OUTPUT] = value
    api.update_context(root_id, {**merged, key: final})
    return True


# DECISION plan-2026-12-08T081741-86494fb1/D-003
# A declared return takes the WHOLE value of a tool, as a compound call merges its child's values.
# Do NOT merge `bounded_value` here (the record's 8000 character cut lost results silently and made
# a tool and a graph behave differently), do NOT cut or mark a value over the hard cap (fail the
# call and merge nothing), and do NOT raise the bound of the RECORD: prompts show it.
def returned(
    state_id: str, target: str, returns: Mapping[str, str], result: Any
) -> dict[str, Any] | None:
    """What the declared *returns* of a successful tool merge into the parent, or ``None`` when
    one of them cannot be given (nothing is merged then). ``{}`` for no declared return."""
    if not returns:
        return {}
    safe = to_jsonable(result)
    merged: dict[str, Any] = {}
    for parent_key, output in returns.items():
        name, dot, field = output.partition(".")
        if name != PRIMITIVE_OUTPUT:
            return None
        part = safe
        if dot:
            part = safe.get(field) if isinstance(safe, dict) else None
        # an internal parent key is a transcript (`transcript_return_problem`): a list or nothing
        if part is None or (
            has_internal_prefix(parent_key) and not isinstance(part, list)
        ):
            return None
        size = len(json.dumps(part, ensure_ascii=False, separators=(",", ":")))
        if size > MAX_PRIMITIVE_RETURN_CHARS:
            logger.warning(
                f"Call state {state_id!r}: return {parent_key!r} of tool {target!r} is "
                f"{size} characters of JSON, over the limit of "
                f"{MAX_PRIMITIVE_RETURN_CHARS}; nothing is merged"
            )
            return None
        merged[parent_key] = part
    return merged


def failure_reason(outcome: Any) -> Reason:
    """The closed reason of a failed tool result: never read from its message."""
    if getattr(outcome, "timed_out", False):
        return Reason.TOOL_TIMEOUT
    code = getattr(getattr(outcome, "error_code", None), "value", None)
    if code == "invalid_args":
        return Reason.INPUTS_MISSING
    return Reason.UNEXPECTED_ERROR
