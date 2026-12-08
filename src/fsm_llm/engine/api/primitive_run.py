"""The primitive part of ``settle``: apply a tool in place after the turn committed.

Layer ``engine`` (plan 31d45e86, step 7, roadmap Phase 1.3a, D-002: the engine runs primitives
through ``call``). The call executor (``engine/kinds/call.py``) DECIDES in Pass 1 or on arrival:
for a target that is a tool it writes ``call_result = {status: running, mode: primitive, ...,
request}`` as handler-only turn data, which rolls back with the turn, and runs nothing. What
runs the tool is ``settle`` (``calls.py``), after the turn committed, and it hands the record to
this module. No frame is pushed and nothing is popped.

Interface contract (``api`` is an ``API``, ``root_id`` its root conversation id):

- ``is_primitive_running(record, state_id)``: whether a value at a call state's result key is a
  ``running`` record of ``mode: primitive`` that belongs to the state (``record_belongs``).
- ``settle_primitive(api, root_id, frames, state, config, data, refuse) -> bool``: for such a
  record at the top frame. ``True`` when the stack or the record changed (always: it ends the call
  with a FINAL record). The steps, in this order and with no ``await`` between the marker and the
  start of the tool:

  1. A record that already carries ``started`` is one whose tool was started and whose end never
     landed (a cancel, a crash, a restore of a snapshot taken mid-run): the call ends
     ``failed/run_lost`` and the tool is NEVER run again. The outcome of that run is unknown.
  2. Everything below is derived again from the PARENT's own definition and context, never from
     the record (D-023 of plan baa37f40): the target (``chosen_target``), the primitive
     (``resolve_primitive``), the inputs (``call_inputs``, which evaluates the expressions of a
     mapping), the role and the approval flag (``requires_approval`` of the tool). A state that wears a role, a name that is not a
     tool now, a missing source and an input that is missing or
     does not fit the tool's parameter schema end the call with their reason and run nothing.
  3. ``review`` (approval, see ``primitive_approval.py``) judges the call: no approver and a flagged
     tool end ``approval_required``, an approver may be asked, a ``no`` ends ``approval_denied`` and a
     cancel token set before or during the ask ends ``cancelled``; nothing ran and no marker exists.
  4. The ``started`` marker is written (``update_context``: the record plus ``started: true``).
     It is the durable fact that the run began; a restore of a snapshot taken after it finds it.
  5. The tool runs ONCE through ``ToolSource.execute`` on a worker thread (``aoffload``), under
     the turn scope of the root (``event_scope``), so the tool seam of ``ToolRegistry.execute``
     writes ``tool/call`` (fsynced before the body of a side-effecting tool) and ``tool/result``;
     there is no second event path. The tool's own ``timeout_seconds`` is the only bound
     (``max_steps`` and ``max_seconds`` of the call do not apply to a primitive).
  6. ONE ``update_context`` writes the declared ``returns`` and the final record. ``returns`` maps
     a parent key to a child output, and the outputs of a primitive are ``value`` and
     ``value.<field>`` (the rest of the name is one key of a dict result, not a path). A parent key
     may be internal only as the ``messages_key`` of an llm state of the definition: it takes a list
     alone, and the record of such a call holds no ``value``. A declared
     entry naming another output, a tool that returned ``None``, a field path on a result that is
     no dict, and a field that is absent or ``None`` end ``failed/return_keys_missing`` and merge
     nothing. A declared return takes the WHOLE JSON-safe value; one over
     ``MAX_PRIMITIVE_RETURN_CHARS`` characters of JSON ends the call the same way, with one WARNING
     naming the sizes. The record's ``value`` is cut to ``MAX_RETURN_VALUE_CHARS``
     (``bounded_value``). A failed tool ends ``failed`` with ``tool_timeout`` (it stopped
     waiting: the outcome is unknown), ``inputs_missing`` (the arguments did not bind) or
     ``unexpected_error``; the exception text never reaches the record.
- A ``CancelledError`` (or any ``BaseException``) in step 5 propagates and leaves the record
  ``running`` with the marker: the next entry ends it ``failed/run_lost`` and the tool keeps
  running on its worker thread (the cancel hazard); a late result is dropped.
- Approval (plan 31d45e86 step 8): ``primitive_approval.review`` runs between the derivation of the
  inputs and the marker and is the one gate. A call that needs no ask runs as before; a granted one runs
  with ``gated=True`` on the inputs the grant was bound to; a refusal ends the call with its reason
  (``approval_required``, ``approval_denied``, ``cancelled``) and writes no marker; a call whose state
  moved on during the ask is dropped with nothing written (``False``).
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Mapping
from typing import TYPE_CHECKING, Any, TypeGuard

from fsm_llm.aio import aoffload
from fsm_llm.constants import has_internal_prefix
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import CallStateConfig, State
from fsm_llm.core.names import NameCollisionError
from fsm_llm.engine.kinds.call_inputs import call_inputs
from fsm_llm.engine.kinds.call_records import (
    MAX_PRIMITIVE_RETURN_CHARS,
    bounded_value,
    chosen_target,
    final_record,
    record_belongs,
)
from fsm_llm.engine.kinds.primitives import (
    primitive_input_problem,
    resolve_primitive,
    tool_source,
)
from fsm_llm.engine.kinds.targets import (
    TARGET_MODE_PRIMITIVE,
    ResolvedPrimitive,
)
from fsm_llm.logging import logger
from fsm_llm.runtime import to_jsonable

from .events import event_scope
from .primitive_approval import review

if TYPE_CHECKING:
    from .stack import FSMStackFrame
    from .surface import _ApiSurface

__all__ = ["PRIMITIVE_OUTPUT", "is_primitive_running", "settle_primitive"]

#: The one output a primitive has: the value the tool returned (``returns`` maps it to a parent key).
PRIMITIVE_OUTPUT = "value"

#: The marker key of a record whose tool was started.
_STARTED = "started"

#: What ``settle`` calls to write the final record of a call it cannot run (``calls._refuse``).
_Refuse = Callable[..., Awaitable[None]]


def is_primitive_running(record: Any, state_id: str) -> TypeGuard[dict[str, Any]]:
    """Whether *record* is a ``running`` record of ``mode: primitive`` of the state ``state_id``.

    Contract: ``True`` for a dict that belongs to the state (``record_belongs``), whose ``status``
    is ``running`` and whose ``mode`` is ``primitive``; ``False`` for anything else. Never raises.
    """
    return (
        record_belongs(record, state_id)
        and record.get("status") == Status.RUNNING.value
        and record.get("mode") == TARGET_MODE_PRIMITIVE
    )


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
    primitive: ResolvedPrimitive | None = None
    collided = False
    if target is not None:
        try:
            primitive = resolve_primitive(
                api._targets,
                api._tools,
                target,
                conversation_id=top.conversation_id,
            )
        except NameCollisionError:  # a tool and an executable of one name: fail closed
            collided = True

    async def end(reason: Reason) -> bool:
        await refuse(api, root_id, state.id, config, reason, target, primitive)
        return True

    if record.get(_STARTED) is not None:
        return await end(Reason.RUN_LOST)  # started, never ended: never run twice
    if state.role is not None:
        return await end(
            Reason.PUSH_FAILED
        )  # a role is served by no call target (no role frames yet)
    if target is None or primitive is None or collided:
        return await end(Reason.UNKNOWN_TARGET)
    source = tool_source(api._targets, api._tools)
    if source is None:
        return await end(Reason.UNKNOWN_TARGET)
    inputs = call_inputs(config, data, copy_values=True)
    if inputs is None or primitive_input_problem(source, target, inputs) is not None:
        return await end(Reason.INPUTS_MISSING)

    # approval is decided here and nowhere else (primitive_approval.py): after it, no await
    verdict = await review(
        api, root_id, top, state, config, record, data, target,
        primitive.requires_approval, inputs,
    )  # fmt: skip
    if verdict.stale:
        return False  # the world moved on during an ask: write nothing, run nothing
    if verdict.reason is not None:
        return await end(verdict.reason)
    inputs = verdict.inputs  # a verdict that runs carries the inputs it was judged on
    if inputs is None or primitive_input_problem(source, target, inputs) is not None:
        return await end(Reason.INPUTS_MISSING)

    from fsm_llm.tools import ToolCall  # lazy: `import fsm_llm` loads no tool layer

    # the marker, then the tool: no await in between
    api.update_context(root_id, {key: {**record, _STARTED: True}})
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
        returned = _returned(state.id, target, config.returns, outcome.result)
        if returned is None:
            status, reason = Status.FAILED, Reason.RETURN_KEYS_MISSING
        else:
            merged = returned
    else:
        status, reason = Status.FAILED, _failure_reason(outcome)
        logger.warning(
            f"Call state {state.id!r}: tool {target!r} failed ({reason.value})"
        )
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
def _returned(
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


def _failure_reason(outcome: Any) -> Reason:
    """The closed reason of a failed tool result: never read from its message."""
    if getattr(outcome, "timed_out", False):
        return Reason.TOOL_TIMEOUT
    code = getattr(getattr(outcome, "error_code", None), "value", None)
    if code == "invalid_args":
        return Reason.INPUTS_MISSING
    return Reason.UNEXPECTED_ERROR
