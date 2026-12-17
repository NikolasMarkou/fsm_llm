"""How a bounded run stops without ending its conversation: the two probes of the run loop, and
``run_suspension``, the one reading of a loop that returned.

``_run_rounds`` (``run.py``) asks both once per round (the D-029 and D-017 anchors there say where
and why): ``settled_suspension``, before the budgets, returns the reason the top frame waits on a
record of its own (a ``wait`` state's running record: ``Reason.AWAITING_NOTICE``; a ``call``
state's record whose approval is pending: ``Reason.AWAITING_APPROVAL``, D-033); the dwell view
(``_DwellWatch``, a pure move out of ``run.py``, plan 9ee64bbc step 9, D-028) returns
``needs_user_input`` once the top of the stack stood still for ``dwell_steps`` steps in a row.

Interface contract (private to ``engine/api``): ``settled_suspension(api, conversation_id)``,
``_DwellWatch(steps).stalled(api, conversation_id)`` and its reads ``_top_view``, ``_same``,
``_engine_moves`` and ``_stop_pending``; each docstring states its contract.

``run_suspension(api, conversation_id, results)`` is for the callers of a run loop (an executable
run, a reasoning solve, a workflow run): why the loop that returned *results* stopped.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from typing import Any

from fsm_llm.constants import CONTEXT_KEY_VISITS_INTERNAL
from fsm_llm.core.codes import Reason
from fsm_llm.core.definitions import AdvanceResult
from fsm_llm.core.definitions.arrival import definition_reads_visits
from fsm_llm.engine.fsm.helpers import _strip_internal_mapping

from .calls import pops_ended_child, settle
from .notices import NoticesMixin, suspension_of
from .surface import _ApiSurface


def run_suspension(
    api: NoticesMixin, conversation_id: str, results: Sequence[AdvanceResult]
) -> Reason | None:
    """Why a run loop that returned *results* stopped without ending, or ``None`` for an ended run.

    Contract: the stamp of the last step (the dwell rule's ``needs_user_input`` is nowhere else),
    else the record the top waits on (``API.get_suspension``: a loop that returned ``()`` because
    the run already waited, or after a step that ended a frame). A caller of ``run_until_terminal``
    reads this before it reports a run as finished; which status a reason gets is the caller's.
    Call it with the conversation live. It takes no step.
    """
    stamp = results[-1].suspended if results else None
    return stamp if stamp is not None else api.get_suspension(conversation_id)


async def settled_suspension(api: _ApiSurface, conversation_id: str) -> Reason | None:
    """The record the run's top waits on after ONE settle, or ``None``.

    Contract (caller: ``_run_rounds``, before the budgets): ``None`` at once when the top waits on
    no record of its own (``notices.suspension_of``); else one waiting-only ``settle`` (it can take
    a queued notice, end a wait whose deadline passed (``settle_wait`` reads it first) or ask a
    pending approval's approver again, never pushes, so no greeting is lost; it wakes a busy
    holder), the top is asked
    again, and a reason that still holds is returned after the API's run-context token (set:
    ``RunCancelledError``, a cancel outranks a suspension). No hook, no charge.
    """
    if suspension_of(api, conversation_id) is None:
        return None
    await settle(api, conversation_id, wake=True, waiting_only=True)
    waiting = suspension_of(api, conversation_id)
    if waiting is not None and api._context is not None:
        api._context.cancel.raise_if_cancelled()  # read by name, as `API` reads a context
    return waiting


class _DwellWatch:
    """The dwell count of ONE bounded run, asked once per round by ``_run_rounds``.

    Contract: ``stalled(api, conversation_id)`` reads the top of the stack (``_top_view``) and
    counts the rounds in a row whose view equals the view of the round before; the count starts
    again at a round whose previous step ran while the engine itself moves the top
    (``_engine_moves``). True once the count reaches ``steps`` and no other stop is pending
    (``_stop_pending``). A pure read: no conversation lock, no idle-timer refresh, no step.
    """

    def __init__(self, steps: int) -> None:
        self.steps = steps
        self.held = 0
        self.last: tuple[tuple[Any, ...] | None, bool] | None = None

    def stalled(self, api: _ApiSurface, conversation_id: str) -> bool:
        view, top = _top_view(api, conversation_id)
        moves = top is not None and _engine_moves(api, conversation_id, top)
        if self.last is not None:
            before, moved = self.last
            self.held = 0 if moved or not _same(view, before) else self.held + 1
        self.last = (view, moves)
        if self.held < self.steps or top is None:
            return False
        return not _stop_pending(api, top)


def _top_view(
    api: _ApiSurface, conversation_id: str
) -> tuple[tuple[Any, ...] | None, str | None]:
    """``(view, top frame id)``: the snapshot of the top of the stack the dwell rule compares.

    Contract: the view is ``(frame id, state, depth, public data, _visits)``, the public data as
    ``get_data`` returns it (``_strip_internal_mapping``) and both values deep copies, so a write
    in place shows as a change. ``_visits`` is the counter only when the top frame's definition
    reads ``visits`` (``definition_reads_visits``), else ``None``: a counter nothing reads can
    change no decision, so a self-loop that only bumps it stands still (D-019). It reads the
    stack under ``_stack_lock``, then ``peek_turn`` and ``copy_raw_context_data``
    (``fsm_manager._lock`` only, never a conversation lock). The view is ``None`` (never equal
    to another) when the frame or its instance is gone, or when the filter or the copy refuses
    the data; the frame id is ``None`` when the stack is gone.
    """
    with api._stack_lock:
        frames = list(api.conversation_stacks.get(conversation_id) or ())
    if not frames:
        return None, None
    top = frames[-1].conversation_id
    peek = api.fsm_manager.peek_turn(top)
    raw = api.fsm_manager.copy_raw_context_data(top)
    if peek is None or raw is None:
        return None, top
    read = definition_reads_visits(frames[-1].fsm_definition)
    try:
        public = copy.deepcopy(_strip_internal_mapping(raw))
        visits = copy.deepcopy(raw.get(CONTEXT_KEY_VISITS_INTERNAL)) if read else None
    except Exception:
        return None, top  # an uncopyable value or a cycle the filter refuses: no stall
    return (top, peek[0], len(frames), public, visits), top


def _same(view: tuple[Any, ...] | None, before: tuple[Any, ...] | None) -> bool:
    """True when two views are equal; a missing view, or one whose ``==`` raises (an array in
    the data), is never equal."""
    if view is None or before is None:
        return False
    try:
        return bool(view == before)
    except Exception:
        return False


def _engine_moves(api: _ApiSurface, conversation_id: str, top: str) -> bool:
    """True when the engine moves the top frame with no outside input: it carries a turn budget
    of its own and settle pops it at its end or budget stop (``pops_ended_child``)."""
    return api.fsm_manager.turn_budget_steps(top) is not None and pops_ended_child(
        api, conversation_id
    )


def _stop_pending(api: _ApiSurface, top: str) -> bool:
    """True when another stop decides the round, which then goes on as with no dwell rule: the
    cancel token of the API's run context is set or its shared ledger is spent (the context hook
    raises), or the top frame's lifetime turn budget is spent (its step raises).

    Contract: reads the context by name, as ``API`` does (``cancel``, ``budget``); a token a
    caller carries only inside its own ``before_step`` is not visible here.
    """
    context = api._context
    if context is not None and (
        context.cancel.cancelled
        or (context.budget is not None and context.budget.spent() is not None)
    ):
        return True
    return api.fsm_manager.turn_budget_spent(top) is not None
