"""The primitive part of ``settle``: apply a tool in place after the turn committed.

The call executor only DECIDES: for a target that is a tool it writes a ``running`` record of
``mode: primitive``, which rolls back with the turn. ``settle`` hands that record here after
the commit. No frame is pushed and nothing is popped.

A ``BaseException`` while the tool runs propagates and leaves the record ``running`` with its
marker: the tool keeps running on its worker thread and a late result is dropped. The
exception text of a tool never reaches the record.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from fsm_llm.aio import aoffload
from fsm_llm.constants import has_internal_prefix
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import CallStateConfig, FSMError, State
from fsm_llm.engine.kinds.call_inputs import call_inputs
from fsm_llm.engine.kinds.call_records import (
    MAX_PRIMITIVE_RETURN_CHARS,
    bounded_value,
    chosen_target,
    final_record,
    is_running_in_mode,
)
from fsm_llm.engine.kinds.parallel import PARALLEL_MODE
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
from .role_frames import ambient_for_call
from .settle_site import SettleSite

if TYPE_CHECKING:
    from .stack import FSMStackFrame
    from .surface import _ApiSurface

__all__ = [
    "AWAITING",
    "PRIMITIVE_OUTPUT",
    "STARTED",
    "awaits_approval",
    "failure_reason",
    "returned",
    "settle_primitive",
]

#: The one output a primitive has: the value the tool returned (``returns`` maps it to a parent key).
PRIMITIVE_OUTPUT = "value"

#: The marker key of a record whose tool was started.
STARTED = "started"

#: The key a ``running`` record carries, with the value ``"approval"``, while its approver's
#: answer is pending: a hint for ``suspension_of``, never an answer.
AWAITING = "awaiting"
APPROVAL_AWAITED = "approval"


def awaits_approval(record: Any, state_id: str) -> bool:
    """Whether *record* is the state's own ``running`` primitive or parallel record whose approver
    answered pending: ``awaiting: "approval"`` and no ``started`` marker. Never raises."""
    return (
        (
            is_running_in_mode(record, state_id, TARGET_MODE_PRIMITIVE)
            or is_running_in_mode(record, state_id, PARALLEL_MODE)
        )
        and record.get(AWAITING) == APPROVAL_AWAITED
        and record.get(STARTED) is None
    )


# A `call` state's tool runs in `settle`, after the commit, once, behind a durable `started` marker: never in Pass 1, never from the record's target or inputs, never twice, and no tool exception text reaches the record.
async def settle_primitive(
    api: _ApiSurface,
    root_id: str,
    frames: list[FSMStackFrame],
    state: State,
    config: CallStateConfig,
    data: Mapping[str, Any],
) -> bool:
    """Apply the primitive request at the top of the stack; True when it wrote a FINAL record.

    In order:

    1. A record that carries ``started`` ends ``failed/run_lost``: the tool is NEVER run
       again and its outcome is unknown.
    2. Target, tool, inputs, role and approval flag are derived again from the parent's own
       definition and context, never from the record. A name that is no tool now or is off
       the list of the state's role (``unknown_target``), a role that cannot be served
       (``push_failed``) or inputs that are missing or do not fit the tool's schema
       (``inputs_missing``) end the call.
    3. ``review`` judges the call. A refusal ends it with no marker; a stale verdict writes
       nothing; a PENDING answer leaves the record ``running`` with
       ``awaiting: "approval"`` and no marker, and the next entry asks again.
    4. The ``started`` marker, then the tool ONCE on a worker thread under the turn scope
       of the root, with no ``await`` in between. The tool's own ``timeout_seconds`` is the
       only bound. A granted call runs with ``gated=True``.
    5. ONE write of the declared ``returns`` and the final record. A failed tool ends
       ``failed`` with ``tool_timeout`` (the outcome is unknown), ``inputs_missing`` (the
       arguments did not bind) or ``unexpected_error``.
    """
    top = frames[-1]
    record = data[config.result_key]
    target = chosen_target(config, data)
    moved = f"Call state {state.id!r}: the conversation moved on while tool {target!r} ran; "
    site = SettleSite(
        api,
        root_id,
        top,
        state.id,
        config.result_key,
        moved + "the result is not written",
    )
    resolver, tools = api.fsm_manager._scope_for(top.conversation_id)
    primitive: ResolvedPrimitive | None = (
        None
        if target is None
        else primitive_or_none(
            resolver, tools, target, conversation_id=top.conversation_id
        )
    )

    def end(reason: Reason) -> bool:
        return site.refuse(reason, target, primitive)

    if record.get(STARTED) is not None:
        return end(Reason.RUN_LOST)  # started, never ended: never run twice
    if target is None or primitive is None:
        return end(Reason.UNKNOWN_TARGET)
    # a role on a call to a tool narrows and asks, as it does for a frame: its `tools` bound the
    # names the call may apply and its `approval` is asked in addition to the API's. It has no
    # persona, instructions or model to give (a tool makes no model call), and `max_seconds`
    # bounds a frame, not a tool (the tool's own timeout is the bound).
    approvers: tuple[Any, ...] = ()
    if state.role is not None:
        try:
            ambient = ambient_for_call(
                api, top.conversation_id, top.fsm_definition, state
            )
        except (FSMError, ValueError) as error:
            logger.warning(
                f"State {state.id!r} wears a role its tool call cannot take: "
                f"{type(error).__name__}: {error}"
            )
            return end(Reason.PUSH_FAILED)
        if ambient is not None:
            if ambient.tools is not None and target not in ambient.tools:
                return end(
                    Reason.UNKNOWN_TARGET
                )  # off the role's list: no such tool here
            approvers = ambient.approvers
    source = tool_source(resolver, tools)
    if source is None:
        return end(Reason.UNKNOWN_TARGET)
    inputs = call_inputs(config, data, copy_values=True)
    if inputs is None or primitive_input_problem(source, target, inputs) is not None:
        return end(Reason.INPUTS_MISSING)

    # approval is decided here and nowhere else (primitive_approval.py): after it, no await
    verdict = await review(
        api, root_id, top, state, config, record, data, target,
        needs_approval(source, target, primitive), inputs, extra=approvers,
    )  # fmt: skip
    if verdict.stale:
        return False  # the world moved on during an ask: write nothing, run nothing
    # pending: no marker, nothing runs, and the next entry asks again
    if verdict.awaiting:
        if record.get(AWAITING) != APPROVAL_AWAITED:
            site.write_marker(record, **{AWAITING: APPROVAL_AWAITED})
        return False
    if verdict.reason is not None:
        return end(verdict.reason)
    inputs = verdict.inputs  # a verdict that runs carries the inputs it was judged on
    if inputs is None or primitive_input_problem(source, target, inputs) is not None:
        return end(Reason.INPUTS_MISSING)

    from fsm_llm.tools import ToolCall  # lazy: `import fsm_llm` loads no tool layer

    # the marker, then the tool: no await in between
    if not site.write_marker(record, **{STARTED: True}):
        return False
    call = ToolCall(tool_name=target, parameters=inputs)
    with event_scope(api, root_id):
        # A granted call runs with `gated=True` so a retrying registry never re-runs it; never mark it through a ContextVar or a `ToolCall` field.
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
    # Never write the final record when the tool pushed a frame or ended the conversation: it stays running with its marker and the next entry ends it `run_lost`.
    final = final_record(
        state.id, status, reason, target, primitive.template_identity, None
    )
    # the record is public: it never holds a second copy of what went into a transcript
    if any(has_internal_prefix(name) for name in config.returns):
        value = None
    if value is not None and status is Status.OK:
        final[PRIMITIVE_OUTPUT] = value
    return site.write_final(final, merged)


# A declared return takes the whole tool value; over the hard cap the call fails and merges nothing; only the record's value is cut (prompts show it).
def returned(
    state_id: str, target: str, returns: Mapping[str, str], result: Any
) -> dict[str, Any] | None:
    """What the declared *returns* of a successful tool merge into the parent, or ``None`` when
    one of them cannot be given (nothing is merged then). ``{}`` for no declared return.

    The outputs are ``value`` and ``value.<field>`` (one key of a dict result, not a path). A
    return takes the WHOLE JSON-safe value: ``None``, an absent field, another output name or
    a value over ``MAX_PRIMITIVE_RETURN_CHARS`` cannot be given. An internal parent key is a
    transcript and takes a list alone.
    """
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
