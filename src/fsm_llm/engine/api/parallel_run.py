"""The parallel part of ``settle``: apply every branch of a ``parallel`` state after the turn.

The parallel executor (``engine/kinds/parallel.py``) DECIDES in Pass 1 or on arrival: it writes
a ``running`` record of ``mode: parallel`` as handler-only turn data, which rolls back with the
turn, and runs nothing. ``settle`` (``calls.py``) hands that record to this module after the
commit. No frame is pushed and nothing is popped.

Interface contract (``api`` is an ``API``, ``root_id`` its root conversation id):

- ``settle_parallel(api, root_id, frames, state, config, data) -> bool``: applies such a record
  at the top frame. ``True`` when it wrote a FINAL record; ``False`` when the frame was no
  longer the top of the stack or the state when the branches ended (nothing written). In this
  order:

  1. A ``running`` record of this state in another mode ends ``failed/unknown_target``: it is
     never waited for.
  2. A record that already carries ``started`` is one whose branches were started and whose end
     never landed (a cancel, a crash, a restore of a snapshot taken mid-run): the state ends
     ``failed/run_lost`` and NO branch is run again. The outcome of that run is unknown.
  3. Every branch is derived again from the PARENT's own definition and context
     (``branch_plan``), never from the record. A state-level problem ends the state with its
     reason. A flagged tool in ANY branch, or an approver with a policy (it may gate any call),
     ends it ``failed/approval_required`` before anything runs: the form never asks. A branch
     that cannot run is its own ``failed`` entry and the others run.
  4. The run's cancel token set before the start ends the state ``failed/cancelled`` with no
     marker.
  5. The ``started`` marker is written (``update_context``: the record plus ``started: true``).
     There is no ``await`` between the marker and the start of the branches.
  6. The branches run through ``aoffload_all`` (``fsm_llm.aio``) with ``max_concurrency``, each
     one ``ToolSource.execute`` under the turn scope of the root (``event_scope``), so the tool
     seam writes ``tool/call`` and ``tool/result`` for each. The tool's own ``timeout_seconds``
     is the only bound. The cancel token is read before each branch starts: a branch that never
     started is ``failed/cancelled``.
  7. When the frame is no longer the top of the stack or no longer in this state, nothing is
     written (a tool that pushed a frame or ended the conversation).
  8. ONE ``update_context`` writes the final record and the declared ``returns``. The record
     holds ``value``, one entry ``{status, reason, value}`` per branch in order (``bounded_value``
     cuts the whole list: prompts show it), ``status`` ``ok`` only when every entry is ``ok``,
     else ``failed`` with reason ``branch_failed``. The value of each entry is bounded BEFORE the
     join, and only when the whole list is over ``MAX_PRIMITIVE_RETURN_CHARS`` (a list that fits
     is returned byte for byte): each branch then has an equal share of the cap
     (``branch_value_limit``) and its value is cut to fit it (``fitted_value``), so the list always
     fits the cap and is always merged (D-049). A cut entry carries ``truncated: true`` and so
     does the final record (D-053): a cut value never reads as an unchanged ``ok``. ``returns`` maps a parent key to
     the output ``value``, the WHOLE list of entries, and it is merged even when a branch failed,
     so the next state decides what a partial result is worth. The exception text of a tool
     never reaches the record.
- A ``CancelledError`` (or any ``BaseException``) while the branches run propagates and leaves
  the record ``running`` with the marker: the next entry ends it ``failed/run_lost``, running
  branches finish on their threads and a late result is dropped. A branch that raises a
  ``BaseException`` stops the branches that have not started and is re-raised after the join.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import partial
from typing import TYPE_CHECKING, Any

from fsm_llm.aio import NOT_RUN, aoffload_all
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import ParallelStateConfig, State
from fsm_llm.core.definitions.results import form_record
from fsm_llm.engine.kinds.call_records import (
    MAX_PRIMITIVE_RETURN_CHARS,
    bounded_value,
    branch_value_limit,
    fitted_value,
    is_running_in_mode,
    record_belongs,
    within_return_cap,
)
from fsm_llm.engine.kinds.parallel import (
    PARALLEL_MODE,
    Branch,
    Plan,
    branch_plan,
)
from fsm_llm.engine.kinds.primitives import needs_approval
from fsm_llm.logging import logger

from .events import event_scope
from .frames import approver_of
from .primitive_approval import cancelled, holds_run
from .primitive_run import STARTED, failure_reason, frame_is_top, returned

if TYPE_CHECKING:
    from .stack import FSMStackFrame
    from .surface import _ApiSurface

__all__ = ["settle_parallel"]


def _entry(branch: Branch, outcome: Any, limit: int) -> dict[str, Any]:
    """The ``{status, reason, value}`` entry of a branch; *outcome* is ``NOT_RUN`` for a branch
    that never started; its value fits *limit* characters of JSON (``fitted_value``) and, when
    that cut it, the entry also carries ``truncated: true`` (an entry that was not cut has no
    such key)."""
    cut = False
    if branch.reason is not None:
        status, reason, value = Status.FAILED, branch.reason, None
    elif outcome is NOT_RUN:
        status, reason, value = Status.FAILED, Reason.CANCELLED, None
    elif outcome.success:
        status, reason = Status.OK, None
        value, cut = fitted_value(outcome.result, limit)
    else:
        status, reason, value = Status.FAILED, failure_reason(outcome), None
    entry: dict[str, Any] = {
        "status": status.value,
        "reason": None if reason is None else reason.value,
        "value": value,
    }
    if cut:
        entry["truncated"] = True
    return entry


def _entries(plan: Plan, outcomes: Sequence[Any]) -> list[dict[str, Any]]:
    """One entry per branch of *plan* (*outcomes* holds one result per branch that started, in
    order). The whole list first; when it is over the cap of a merged return, each value is cut to
    its equal share of the cap (D-049, D-053)."""
    for limit in (MAX_PRIMITIVE_RETURN_CHARS, branch_value_limit(len(plan.branches))):
        results = iter(outcomes)
        entries = [
            _entry(b, NOT_RUN if b.reason is not None else next(results), limit)
            for b in plan.branches
        ]
        if within_return_cap(entries):
            break
    return entries


# DECISION plan-2026-12-08T223831-e2f26d0e/D-031
# The branches of a `parallel` state run in `settle`, AFTER the turn committed, once, behind ONE
# durable `started` marker for the whole fan-out, and ONE final record follows. Do NOT run them in
# Pass 1 (a rolled back turn would keep the side effects), do NOT take a target, an input or an
# approval flag from the record (re-derive them: `branch_plan`), do NOT re-run a record that carries
# `started` (a restart leaves the outcome of every branch unknown), do NOT put an `await` between the
# marker and the start of the branches, do NOT catch `BaseException` here (a cancel leaves the record
# `running` and the next entry ends it `run_lost`), do NOT ask an approver for a branch (a flagged
# tool or an approver with a policy refuses the state: the grant of `primitive_approval.py` is bound
# to ONE call and a fan-out is not one), do NOT write when the frame is no longer the top of the
# stack, and do NOT add a thread pool or a second event path (`aoffload_all` is the one runner and
# the tool seam writes the events). See decisions.md D-031.
async def settle_parallel(
    api: _ApiSurface,
    root_id: str,
    frames: list[FSMStackFrame],
    state: State,
    config: ParallelStateConfig,
    data: Mapping[str, Any],
) -> bool:
    """Apply the parallel request at the top of the stack (see the module docstring)."""
    top = frames[-1]
    key = config.result_key
    record: Any = data.get(key)

    def end(reason: Reason) -> bool:
        api.update_context(root_id, {key: form_record(state.id, Status.FAILED, reason)})
        return True

    if not is_running_in_mode(record, state.id, PARALLEL_MODE):
        if record_belongs(record, state.id) and record.get("status") == "running":
            return end(Reason.UNKNOWN_TARGET)  # a mode no one serves: fail, never wait
        return False
    if record.get(STARTED) is not None:
        return end(Reason.RUN_LOST)  # started, never ended: never run twice
    plan = branch_plan(
        config,
        data,
        *api.fsm_manager._scope_for(top.conversation_id),
        conversation_id=top.conversation_id,
    )
    if isinstance(plan, Reason):
        return end(plan)
    if _needs_approval(approver_of(api, top.conversation_id), plan):
        return end(Reason.APPROVAL_REQUIRED)  # the form never asks
    # no marker: nothing started; a held leg leaves the state as it is (D-049)
    if cancelled(api):
        return False if holds_run(api) else end(Reason.CANCELLED)

    from fsm_llm.tools import ToolCall  # lazy: `import fsm_llm` loads no tool layer

    calls = [
        partial(plan.source.execute, ToolCall(tool_name=b.target, parameters=b.inputs))
        for b in plan.branches
        if b.target is not None and b.inputs is not None and b.reason is None
    ]
    # the marker, then the branches: no await in between
    api.update_context(root_id, {key: {**record, STARTED: True}})
    with event_scope(api, root_id):
        outcomes = await aoffload_all(
            calls, limit=config.max_concurrency, cancelled=lambda: cancelled(api)
        )
    if not frame_is_top(api, root_id, top, state.id):
        logger.warning(
            f"Parallel state {state.id!r}: the conversation moved on while its branches "
            "ran; the result is not written"
        )
        return False

    entries = _entries(plan, outcomes)
    for branch, entry in zip(plan.branches, entries, strict=True):
        if entry["status"] != Status.OK.value:
            logger.warning(
                f"Parallel state {state.id!r}: branch {branch.target!r} failed "
                f"({entry['reason']})"
            )
    merged = returned(state.id, "the branches", config.returns, entries)
    status, reason = Status.OK, None
    if merged is None:
        status, reason = Status.FAILED, Reason.RETURN_KEYS_MISSING
    elif any(entry["status"] != Status.OK.value for entry in entries):
        status, reason = Status.FAILED, Reason.BRANCH_FAILED
    extra: dict[str, Any] = {"mode": PARALLEL_MODE}
    if any(entry.get("truncated") for entry in entries):
        extra["truncated"] = True  # a value was cut: the entry says which
    final = form_record(state.id, status, reason, value=bounded_value(entries), **extra)
    api.update_context(root_id, {**(merged or {}), key: final})
    return True


def _needs_approval(approver: Any, plan: Plan) -> bool:
    """Whether any call of the fan-out may need an approval: a flagged tool, or an approver
    whose policy may gate any call (the form never asks, so it refuses)."""
    if approver is not None and approver.has_approval_policy:
        return True
    return any(
        b.target is not None
        and b.primitive is not None
        and needs_approval(plan.source, b.target, b.primitive)
        for b in plan.branches
    )
