"""``settle``: what applies the record of a ``call``, ``parallel`` or ``wait`` state
after the turn.

The executor of such a state only DECIDES (in Pass 1, or on arrival in the state): it writes a
``running`` record as handler-only turn data, which rolls back with the turn. Pushing and
popping a frame is the stack's, and the stack belongs to ``API``, so ``settle`` runs in the
turn entries (``turn_entries.py``) after the manager released the conversation: at the START
and the END of ``aconverse`` and ``aadvance``, at the START and at the NORMAL end of a stream.
Never in a stream ``finally``: an abandoned stream defers to the next entry's start. A request
written on arrival is therefore pushed in the arriving turn, and the next message goes to the
child.

Interface contract:

- ``settle(api, root_id) -> Settled``: idempotent. Returns the greetings of the children it
  pushed (empty when it pushed none); the caller joins them to the reply of its step, the START
  greetings before it and the END greetings after it. A stack with no frame whose definition
  holds a settled state costs one list copy. It takes no wait on the conversation gate: it
  reads frames through ``FSMManager.peek_turn`` (no conversation lock) and does NOTHING while a
  turn of the frame is in flight. It is not wait-free: a pop (``pop_fsm``) can wait behind a
  lock a thread holds (up to ``END_CONVERSATION_LOCK_TIMEOUT_SECONDS``), and its event log
  writes are synchronous. A second driver on a root that is being settled is refused with
  ``FSMError`` (the root mark, released in ``finally``), unless it passes ``wake``.
- Pop: the top frame T sits above a parent whose current state holds a ``running`` frame record
  (or T is in ``CallMarks.ending``), and T is not a frame the host pushed (``CallMarks.host``;
  the set is in memory, so after a restart a rebuilt frame counts as the child). When T has ended (its state has no transition) or its
  lifetime budget is spent, ``API.pop_fsm`` pops it with ONE merge of the declared ``returns``
  and the final record.
- Push: the state of T holds a ``running`` record of ``mode: frame``: the child is pushed.
- On a ``call`` state, a ``running`` record of ``mode: primitive`` is applied in place
  (``primitive_run.py``); one of any other mode ends ``failed/unknown_target``; a frame
  request on a state that wears a role ends ``failed/push_failed``. On a ``wait`` state, a
  ``running`` record of ``mode: wait`` takes the first matching queued notice
  (``notices.settle_wait``).
- On a ``parallel`` state whose branches are runs, the record waits for the ``call_done``
  notices of its runs like a wait state (``parallel_spawn.py``).
- ``settle(api, root_id, *, wake=False, waiting_only=False)``: with ``wake`` a busy root is not
  refused: the holder of the mark is told to look again before it lets go (``CallMarks.wake``,
  read and cleared in the same ``_stack_lock`` hold that releases the mark) and nothing is done
  here; the turn entries' END settle, ``notify`` and the run loop's probe pass it.
  ``waiting_only`` applies only the record of a waiting top (a wait record, or a primitive
  record whose approval is pending: its approver is asked again and only a yes runs the tool,
  D-033): no pop, no push, so no greeting can be lost (``notify`` and the probe).
- The record is never trusted: the target, the inputs and the budgets are read from the PARENT
  frame's own definition and context, so a forged ``call_result`` cannot name a target the
  state does not declare.
- What the pop merges: ``config.returns`` when the call declares it (every entry required: a
  missing one is ``failed/return_keys_missing``); else the output map of the pushed target
  (``ResolvedTarget.returns``): every non-None child value under its parent key, without the
  keys ``pop_outcome._mapped_returns`` refuses. A target that cannot be proven after a restart
  (no mark, another definition now) merges nothing.
- Errors: ``FSMError`` for a second driver. An error of ``pop_fsm`` propagates (the next
  settle retries). An ``LLMResponseError`` of the child's greeting becomes a FINAL ``failed``
  record with the reason of the error (the push rolled itself back). ``CancelledError`` and any
  other ``BaseException`` propagate and leave the record ``running``, which the next entry
  requests again. The END settle of a turn entry runs inside ``_settle_after``
  (``turn_entries.py``): an ``Exception`` of it never loses the reply of the committed turn.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from fsm_llm.constants import DEFAULT_MAX_STACK_DEPTH
from fsm_llm.core.definitions import (
    FSMError,
    State,
)
from fsm_llm.core.state_kinds import kind_of
from fsm_llm.engine.kinds.call_records import (
    chosen_target,
    is_running_in_mode,
)
from fsm_llm.engine.kinds.targets import (
    TARGET_MODE_FRAME,
    ResolvedTarget,
)

from .call_push import _SETTLED_KINDS, _settled_state, _try_push
from .eval_run import lost_frame, popped_eval
from .frame_stacks import frame_stacks
from .frames import (
    before_turn,
    frame_status,
    popped_context,
)
from .notices import suspension_of
from .pop_outcome import _outcome, _pushed_target
from .primitive_run import awaits_approval, settle_primitive
from .settle_site import FrameMoved, expecting, frame_is_top

if TYPE_CHECKING:
    from .stack import FSMStackFrame
    from .surface import _ApiSurface


#: A settle step is one push or one pop; nesting is bounded by the stack depth, so a loop that
#: does not end by then is a defect, not a long run.
_MAX_ROUNDS = 4 * DEFAULT_MAX_STACK_DEPTH


class Settled(list[str]):
    """The greetings ``settle`` collected (a ``list`` of text, empty when it pushed none).

    ``changed`` is true when a round pushed a child, popped one or wrote a record: the entry that
    called ``settle`` saves the session again only then.
    """

    changed: bool = False


@dataclass
class CallMarks:
    """What ``settle`` remembers in memory, guarded by ``API._stack_lock`` and never persisted.

    ``settling``: root ids with a settle in progress (the one-driver mark). ``ending``: ids of
    child frames whose returns are merged and whose end was refused, so the retry pops them with
    no second merge. ``pushed``: child frame id to the ``ResolvedTarget`` settle pushed, the
    source of the identities of the final record (never the public record).
    ``wake``: root ids whose mark holder must look again before it lets go (a ``settle(wake=True)``
    found the root busy: a notice or a committed turn came while the mark was held).
    ``host``: ids of frames pushed by anyone but settle, which settle never pops.
    ``charged``: ``(frame id, state id)`` of a call request whose child run is counted on the run
    ledger and has neither a frame nor a final record yet, so a retry is not counted again.
    """

    settling: set[str] = field(default_factory=set)
    ending: set[str] = field(default_factory=set)
    pushed: dict[str, ResolvedTarget] = field(default_factory=dict)
    wake: set[str] = field(default_factory=set)
    host: set[str] = field(default_factory=set)
    charged: set[tuple[str, str]] = field(default_factory=set)

    def forget(self, frame_ids: Iterable[str]) -> None:
        """Drop what is kept for these frames (the caller holds ``_stack_lock``)."""
        gone = set(frame_ids)
        for frame_id in gone:
            self.ending.discard(frame_id)
            self.wake.discard(frame_id)
            self.host.discard(frame_id)
            self.pushed.pop(frame_id, None)
        self.charged.difference_update([key for key in self.charged if key[0] in gone])


# DECISION plan-2026-11-23T122249-baa37f40/D-023
# `settle` applies a call record after the turn and supersedes 5a6a1f80/D-010 for call frames
# ONLY (the engine pops THIS kind of frame at the child's end or its budget stop; it pops no
# other). Do NOT take the target, the inputs or the budgets from the record or its `request`:
# a forged public `call_result` (a snapshot, a log, a handler) would push a target the state
# does not declare or hand the child a grant; read them from the PARENT's own definition and
# context. Do NOT give the child `inherit_context=True` or any key but the declared inputs. Do
# NOT call a manager method that takes a conversation lock while a turn holds it (settle runs
# after the gate was released, reads through `peek_turn`, and does nothing while a turn is in
# flight), do NOT hold `_stack_lock` across an await or a manager call, do NOT release the root
# mark outside `finally`, and do NOT catch `BaseException` or `CancelledError` anywhere here (a
# cancel leaves the record `running` and the next entry re-requests it). Do NOT merge twice: the
# pop writes the returns and the final record in ONE `pop_fsm` merge, and a retry of a refused
# end (`ending`) pops with no merge. Do NOT run it in a stream `finally`. See D-023.
async def settle(
    api: _ApiSurface, root_id: str, *, wake: bool = False, waiting_only: bool = False
) -> Settled:
    """Apply the call record at the top of ``root_id``'s stack (see the module docstring)."""
    settled = Settled()
    frames = frame_stacks(api).snapshot(root_id)
    if not any(_call_states(frame) for frame in frames):
        return settled
    marks = api._call_marks
    rounds = 0
    while True:
        with api._stack_lock:
            busy = root_id in marks.settling
            if not busy:
                marks.settling.add(root_id)
            elif wake:
                marks.wake.add(root_id)  # the holder looks again before it lets go
        if busy and wake:
            return settled
        if busy:  # named outside the lock: `_busy_with` reads through the manager
            raise FSMError(
                f"Conversation {root_id} is being settled by another turn entry "
                f"({_busy_with(api, frames)}); retry after it finishes"
            )
        done = woken = False
        try:
            while rounds < _MAX_ROUNDS and await _round(
                api, root_id, settled, waiting_only
            ):
                rounds += 1
                settled.changed = True
            done = True
        finally:
            # D-029: the release and the read of a wake are ONE hold, so a notice queued while
            # the mark was held is never left behind (the lost wake-up); a raise keeps the wake
            with api._stack_lock:
                marks.settling.discard(root_id)
                woken = done and rounds < _MAX_ROUNDS and root_id in marks.wake
                if woken:
                    marks.wake.discard(root_id)
        if not woken:
            return settled
        # woken: look again; a driver that took the mark meanwhile is woken instead
        wake = True


def _busy_with(api: _ApiSurface, frames: list[FSMStackFrame]) -> str:
    """What the entry that holds the settle mark is doing, named by the kind of the top state."""
    peek = api.fsm_manager.peek_turn(frames[-1].conversation_id) if frames else None
    state = _settled_state(frames[-1], peek[0]) if peek else None
    kind = kind_of(state).name if state is not None else None
    if kind == "parallel":
        return "a parallel state's branches are running"
    if kind == "wait":
        return "a notice is being delivered"
    return "a call state's child is being pushed or popped"


def _call_states(frame: FSMStackFrame) -> list[State]:
    """The states of the frame's definition whose kind settle applies."""
    return [
        state
        for state in frame.fsm_definition.states.values()
        if kind_of(state).name in _SETTLED_KINDS
    ]


async def upkeep_before_turn(
    api: _ApiSurface, root_id: str, settled: Settled
) -> Settled:
    """The upkeep of a program frame after the settle of a turn entry: an upkeep that raised
    pops its frame before the turn runs (``frames.before_turn``)."""
    if before_turn(api, root_id):
        more = await settle(api, root_id)
        settled.extend(more)
        settled.changed = settled.changed or more.changed
    return settled


async def _round(
    api: _ApiSurface, root_id: str, greetings: list[str], waiting_only: bool = False
) -> bool:
    """One pop or one push; ``True`` when the stack or the record changed."""
    frames = frame_stacks(api).snapshot(root_id)
    if not frames:
        return False
    top = frames[-1]
    peek = api.fsm_manager.peek_turn(top.conversation_id)
    if peek is None or peek[1]:  # gone, or a turn is in flight: settle does not act
        return False
    if waiting_only:  # the record of a waiting top only: never a pop or a push
        state = _settled_state(top, peek[0])
        kind = kind_of(state).name if state is not None else None
        # a fan-out of runs waits like a wait state; a parallel of tools is applied here only while
        # its approver's answer is pending (it is asked again)
        if kind == "wait" or (
            kind == "parallel" and suspension_of(api, top.conversation_id) is not None
        ):
            return await _try_push(api, root_id, frames, peek[0], greetings)
        if state is None or state.call is None:
            return False
        data = api.fsm_manager.copy_raw_context_data(top.conversation_id) or {}
        if not awaits_approval(data.get(state.call.result_key), state.id):
            return False
        # a pending approval (D-033): its approver is asked again; only a yes runs the tool
        return await settle_primitive(api, root_id, frames, state, state.call, data)
    if len(frames) >= 2 and await _try_pop(api, root_id, frames, peek[0]):
        return True
    return await _try_push(api, root_id, frames, peek[0], greetings)


def _pop_request(
    api: _ApiSurface, parent: FSMStackFrame, top: FSMStackFrame
) -> tuple[State, dict[str, Any], Any, bool] | None:
    """``None``, or ``(state, parent_data, record, retry)`` when the
    record of ``parent`` is one that ``top`` answers: the one test of whether settle pops
    ``top`` once it has ended, shared by ``_try_pop`` and ``pops_ended_child``."""
    parent_peek = api.fsm_manager.peek_turn(parent.conversation_id)
    state = _settled_state(parent, parent_peek[0]) if parent_peek else None
    if state is None or state.call is None:
        return None
    parent_data = api.fsm_manager.copy_raw_context_data(parent.conversation_id) or {}
    record = parent_data.get(state.call.result_key)
    with api._stack_lock:
        if top.conversation_id in api._call_marks.host:
            return None  # the host's frame, and the host's to pop
        retry = top.conversation_id in api._call_marks.ending
    if retry or is_running_in_mode(record, state.id, TARGET_MODE_FRAME):
        return state, parent_data, record, retry
    return None


def pops_ended_child(api: _ApiSurface, root_id: str) -> bool:
    """True when the top of ``root_id``'s stack is a child of a ``call`` state
    that settle pops once it has ended (False for a shallow or closed stack)."""
    frames = frame_stacks(api).snapshot(root_id)
    return len(frames) >= 2 and _pop_request(api, *frames[-2:]) is not None


async def _try_pop(
    api: _ApiSurface, root_id: str, frames: list[FSMStackFrame], top_state_id: str
) -> bool:
    top, parent = frames[-1], frames[-2]
    request = _pop_request(api, parent, top)
    if request is None:
        return False
    state, parent_data, record, retry = request
    config = state.call
    assert config is not None  # `_pop_request` answered
    top_state = top.fsm_definition.states.get(top_state_id)
    ended = top_state is not None and not top_state.transitions
    # DECISION plan-2026-11-18T071726-5a6a1f80/D-012
    # The ENGINE bounds a child: the push gave its frame `max_steps` and the manager's record for
    # THAT frame says when it is spent (`turn_budget_spent`, a fact of the frame, never the text
    # of a `RunBudgetExceededError`, so a spent HOST budget still raises). Do NOT keep a count of
    # the child's steps in settle or in an executor (it missed every turn run outside the loop and
    # restarted with each resumed run), do NOT write an abort key or wait for an abort edge and do
    # NOT merge anything of an aborted child.
    spent = api.fsm_manager.turn_budget_spent(top.conversation_id)
    program, failed, lost = frame_status(api, top, record)
    lost = (lost or lost_frame(api, top.conversation_id)) and not retry
    if not (retry or ended or spent is not None or failed or lost):
        return False  # the child is alive and inside its budget
    context_to_return: dict[str, Any] | None
    if retry:
        context_to_return = None  # the merge landed before the end was refused
    elif config.eval is not None:
        context_to_return = popped_eval(
            api,
            top,
            parent,
            state,
            config,
            record,
            parent_data,
            ended=ended,
        )
    elif program or lost:
        context_to_return = popped_context(
            api,
            root_id,
            top,
            state.id,
            config,
            _pushed_target(api, top, parent, None),
            chosen_target(config, parent_data),
            ended=ended,
            spent=spent,
        )
    else:
        context_to_return = _outcome(
            api,
            top,
            state.id,
            config,
            _pushed_target(api, top, parent, chosen_target(config, parent_data)),
            parent_data,
            ended=ended,
            parent_definition=parent.fsm_definition,
        )
    # `pop_fsm` takes whatever is on top: a frame pushed since `top` was judged is not this child
    if not frame_is_top(api, root_id, top, top_state_id):
        return False
    try:
        with expecting(root_id, top.conversation_id):
            api.pop_fsm(root_id, context_to_return)
    except FrameMoved:
        return False  # nothing was merged or ended: a later settle looks again
    except Exception:
        # the merge landed when the parent's record is final now: the retry must not merge again
        now = api.fsm_manager.copy_raw_context_data(parent.conversation_id) or {}
        landed = now.get(config.result_key)
        with api._stack_lock:
            # only a frame that is still on the stack can be retried: an end that raised after
            # the teardown removed it, and `pop_fsm` already forgot its marks (D-006 of plan
            # 8525c797, `ledger.release_dropped_frames`, D-028 (4)); a clean pop did the same
            on_stack = any(
                frame.conversation_id == top.conversation_id
                for frame in api.conversation_stacks.get(root_id) or ()
            )
            if (
                on_stack
                and isinstance(landed, dict)
                and not is_running_in_mode(landed, state.id, TARGET_MODE_FRAME)
            ):
                api._call_marks.ending.add(top.conversation_id)
        raise
    return True
