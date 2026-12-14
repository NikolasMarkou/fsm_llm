"""``settle``: what applies the record of a ``call``, ``parallel``, ``synthesize`` or ``wait`` state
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
  (or T is in ``CallMarks.ending``). When T has ended (its state has no transition) or its
  lifetime budget is spent, ``API.pop_fsm`` pops it with ONE merge of the declared ``returns``
  and the final record.
- Push: the state of T holds a ``running`` record of ``mode: frame``: the child is pushed.
- On a ``call`` state, a ``running`` record of ``mode: primitive`` is applied in place
  (``primitive_run.py``); one of any other mode ends ``failed/unknown_target``; a frame
  request on a state that wears a role ends ``failed/push_failed``. On a ``wait`` state, a
  ``running`` record of ``mode: wait`` takes the first matching queued notice
  (``notices.settle_wait``).
- ``settle(api, root_id, *, wake=False, waiting_only=False)``: with ``wake`` a busy root is not
  refused: the holder of the mark is told to look again before it lets go (``CallMarks.wake``,
  read and cleared in the same ``_stack_lock`` hold that releases the mark) and nothing is done
  here; the turn entries' END settle, ``notify`` and the run loop's probe pass it.
  ``waiting_only`` applies only the record of a waiting top (a wait record, or a primitive
  record whose approval is pending: its approver is asked again and only a yes runs the tool,
  D-033): no pop, no push, so no greeting can be lost (``notify`` and the probe).
- Another settled kind (``synthesize``) is applied through its executor, and only when
  ``StateExecutor.serves_requests`` is set: ``aplan_push`` (a ``PushPlan``, the final record of
  a refusal, or ``None``), ``arefusal``, ``on_child_turn`` and ``aplan_pop`` (the one merge),
  with plain values from ``engine/kinds/requests.py``. The stack, the marks, the push, the pop
  and every cancel rule stay here. ``StateExecutor.watches_outage`` takes the provider-error
  position at the push (``CallMarks.errors``).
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

from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from fsm_llm.constants import DEFAULT_MAX_STACK_DEPTH
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import (
    CallStateConfig,
    FSMError,
    LLMResponseError,
    State,
)
from fsm_llm.core.state_kinds import kind_of
from fsm_llm.engine.kinds import StateExecutor, executor_for
from fsm_llm.engine.kinds.call_inputs import (
    InputSide,
    call_inputs,
    filter_caller_inputs,
)
from fsm_llm.engine.kinds.call_records import (
    chosen_target,
    final_record,
    is_running_in_mode,
    record_belongs,
)
from fsm_llm.engine.kinds.requests import (
    PopContext,
    PushContext,
    PushPlan,
)
from fsm_llm.engine.kinds.targets import (
    TARGET_MODE_FRAME,
    TARGET_MODE_PRIMITIVE,
    ResolvedPrimitive,
    ResolvedTarget,
)
from fsm_llm.llm.failures import reason_of_llm_error
from fsm_llm.logging import logger
from fsm_llm.runtime.signals import FrameSignals
from fsm_llm.runtime.usage import watch_frame_signals, watch_provider_errors

from .frames import (
    before_turn,
    bind_frame,
    frame_status,
    plan_frame,
    popped_context,
)
from .notices import settle_wait
from .parallel_run import settle_parallel
from .pop_outcome import _child_view, _outcome, _pushed_target
from .primitive_run import awaits_approval, settle_primitive

if TYPE_CHECKING:
    from .stack import FSMStackFrame
    from .surface import _ApiSurface

#: The state kinds whose records settle applies: ``call``, ``parallel`` and ``wait`` it judges
#: itself (``parallel`` and ``wait`` never push a frame: ``parallel_run.py``, ``notices.py``),
#: ``synthesize`` it asks its executor about (``StateExecutor.serves_requests``, plan baa37f40
#: D-038).
_SETTLED_KINDS = frozenset({"call", "synthesize", "parallel", "wait"})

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
    source of the identities of the final record (never the public record). ``errors``: child
    frame id to the reader of the provider errors made since its push, taken only for an
    executor with ``watches_outage``. ``signals``: child frame id to the reader of its event-log
    signals since its push, taken beside ``errors`` and only with a log; read once, at its end.
    ``wake``: root ids whose mark holder must look again before it lets go (a ``settle(wake=True)``
    found the root busy: a notice or a committed turn came while the mark was held).
    """

    settling: set[str] = field(default_factory=set)
    ending: set[str] = field(default_factory=set)
    pushed: dict[str, ResolvedTarget] = field(default_factory=dict)
    errors: dict[str, Callable[[], int]] = field(default_factory=dict)
    signals: dict[str, Callable[[], FrameSignals]] = field(default_factory=dict)
    wake: set[str] = field(default_factory=set)

    def forget(self, frame_ids: Iterable[str]) -> None:
        """Drop what is kept for these frames (the caller holds ``_stack_lock``)."""
        for frame_id in set(frame_ids):
            self.ending.discard(frame_id)
            self.wake.discard(frame_id)
            self.pushed.pop(frame_id, None)
            self.errors.pop(frame_id, None)
            self.signals.pop(frame_id, None)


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
    with api._stack_lock:
        frames = list(api.conversation_stacks.get(root_id) or ())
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


def _settled_state(frame: FSMStackFrame, state_id: str) -> State | None:
    state = frame.fsm_definition.states.get(state_id)
    if state is not None and kind_of(state).name in _SETTLED_KINDS:
        return state
    return None


def _is_unknown_mode(record: Any, state_id: str, *, primitive_ok: bool = True) -> bool:
    """A ``running`` record of this state whose ``mode`` is neither ``frame`` nor ``primitive``
    (a handler, an older snapshot, a ``delegated`` record of a version that had that mode): on a
    ``call`` state a primitive record is the one ``primitive_run.py`` applies, so it is never an
    unknown mode. ``primitive_ok=False`` is the synthesize path: that kind never applies a tool,
    so a forged ``primitive`` record is an unknown mode there too and fails instead of waiting
    for a host that was never asked."""
    modes = (
        (TARGET_MODE_FRAME, TARGET_MODE_PRIMITIVE)
        if primitive_ok
        else (TARGET_MODE_FRAME,)
    )
    return (
        record_belongs(record, state_id)
        and record.get("status") == Status.RUNNING.value
        and record.get("mode") not in modes
    )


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
    with api._stack_lock:
        frames = list(api.conversation_stacks.get(root_id) or ())
    if not frames:
        return False
    top = frames[-1]
    peek = api.fsm_manager.peek_turn(top.conversation_id)
    if peek is None or peek[1]:  # gone, or a turn is in flight: settle does not act
        return False
    if waiting_only:  # the record of a waiting top only: never a pop or a push
        state = _settled_state(top, peek[0])
        if state is not None and kind_of(state).name == "wait":
            return await _try_push(api, root_id, frames, peek[0], greetings)
        if state is None or state.call is None:
            return False
        data = api.fsm_manager.copy_raw_context_data(top.conversation_id) or {}
        if not awaits_approval(data.get(state.call.result_key), state.id):
            return False
        # a pending approval (D-033): its approver is asked again; only a yes runs the tool
        return await settle_primitive(
            api, root_id, frames, state, state.call, data, _refuse
        )
    if len(frames) >= 2 and await _try_pop(api, root_id, frames, peek[0]):
        return True
    return await _try_push(api, root_id, frames, peek[0], greetings)


def _pop_request(
    api: _ApiSurface, parent: FSMStackFrame, top: FSMStackFrame
) -> tuple[State, str, StateExecutor, dict[str, Any], Any, bool] | None:
    """``None``, or ``(state, result_key, executor, parent_data, record, retry)`` when the
    record of ``parent`` is one that ``top`` answers: the one test of whether settle pops
    ``top`` once it has ended, shared by ``_try_pop`` and ``pops_ended_child``."""
    parent_peek = api.fsm_manager.peek_turn(parent.conversation_id)
    state = _settled_state(parent, parent_peek[0]) if parent_peek else None
    result_key = kind_of(state).result_key(state) if state else None
    if state is None or result_key is None:
        return None
    is_call = kind_of(state).name == "call"
    executor = executor_for(state, api._executors)
    if (is_call and state.call is None) or not (is_call or executor.serves_requests):
        return None
    parent_data = api.fsm_manager.copy_raw_context_data(parent.conversation_id) or {}
    record = parent_data.get(result_key)
    with api._stack_lock:
        retry = top.conversation_id in api._call_marks.ending
    if retry or is_running_in_mode(record, state.id, TARGET_MODE_FRAME):
        return state, result_key, executor, parent_data, record, retry
    return None


def pops_ended_child(api: _ApiSurface, root_id: str) -> bool:
    """True when the top of ``root_id``'s stack is a child of a ``call`` or ``synthesize`` state
    that settle pops once it has ended (False for a shallow or closed stack)."""
    with api._stack_lock:
        frames = list(api.conversation_stacks.get(root_id) or ())
    return len(frames) >= 2 and _pop_request(api, *frames[-2:]) is not None


async def _try_pop(
    api: _ApiSurface, root_id: str, frames: list[FSMStackFrame], top_state_id: str
) -> bool:
    top, parent = frames[-1], frames[-2]
    request = _pop_request(api, parent, top)
    if request is None:
        return False
    state, result_key, executor, parent_data, record, retry = request
    is_call = kind_of(state).name == "call"
    config = state.call
    top_state = top.fsm_definition.states.get(top_state_id)
    ended = top_state is not None and not top_state.transitions
    # DECISION plan-2026-11-18T071726-5a6a1f80/D-012
    # The ENGINE bounds a child: the push gave its frame `max_steps` and the manager's record for
    # THAT frame says when it is spent (`turn_budget_spent`, a fact of the frame, never the text
    # of a `RunBudgetExceededError`, so a spent HOST budget still raises). Do NOT keep a count of
    # the child's steps in settle or in an executor (it missed every turn run outside the loop and
    # restarted with each resumed run), do NOT write an abort key or wait for an abort edge (only
    # a compiled FSM had one) and do NOT merge anything of an aborted child.
    spent = api.fsm_manager.turn_budget_spent(top.conversation_id)
    program, failed, lost = frame_status(api, top, record)
    lost = lost and is_call and not retry
    view: PopContext | None = None
    if not is_call and not retry:
        view = PopContext(
            root_id,
            parent.conversation_id,
            state,
            parent.fsm_definition,
            record if isinstance(record, dict) else {},
            _child_view(api, top, top_state_id, ended=ended, spent=spent),
        )
        if not (ended or spent is not None):
            await executor.on_child_turn(view)  # alive and inside its budget: the trace
            return False
    if not (retry or ended or spent is not None or failed or lost):
        return False  # the child is alive and inside its budget
    final: dict[str, Any] | None = None
    context_to_return: dict[str, Any] | None
    if retry:
        context_to_return = None  # the merge landed before the end was refused
    elif view is not None:
        planned = await executor.aplan_pop(view)
        if planned is None:
            return False  # not this executor's request: the frame is left as it is
        context_to_return = dict(planned)
        final = context_to_return.get(result_key)
    elif program or lost:
        assert config is not None  # is_call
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
        final = context_to_return[config.result_key]
    else:
        assert config is not None  # is_call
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
        final = context_to_return[config.result_key]
    if final is None:
        final = parent_data.get(result_key) or {}
    try:
        api.pop_fsm(root_id, context_to_return)
    except Exception:
        # the merge landed when the parent's record is final now: the retry must not merge again
        now = api.fsm_manager.copy_raw_context_data(parent.conversation_id) or {}
        landed = now.get(result_key)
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
        if not on_stack and not api.fsm_manager.has_instance(top.conversation_id):
            # the frame is gone (an END handler raised after the teardown, the merge landed):
            # nothing can retry, so the hook runs here, once, and cannot mask the error
            try:
                await executor.on_ended(
                    root_id, parent.conversation_id, top.conversation_id, state, final
                )
            except Exception as hook_error:
                logger.warning(
                    f"on_ended of the popped child {top.conversation_id} failed: "
                    f"{type(hook_error).__name__}"
                )
        raise
    await executor.on_ended(
        root_id, parent.conversation_id, top.conversation_id, state, final
    )
    return True


async def _try_push(
    api: _ApiSurface,
    root_id: str,
    frames: list[FSMStackFrame],
    state_id: str,
    greetings: list[str],
) -> bool:
    top = frames[-1]
    state = _settled_state(top, state_id)
    if state is None:
        return False
    kind = kind_of(state).name
    if kind == "parallel":
        # tools applied in place after the commit, once, never pushed (plan e2f26d0e step 9)
        data = api.fsm_manager.copy_raw_context_data(top.conversation_id) or {}
        assert state.parallel is not None  # kind_of read it
        return await settle_parallel(api, root_id, frames, state, state.parallel, data)
    if kind == "wait":
        # a queued notice taken in place after the commit, never pushed (plan 9ee64bbc step 9)
        data = api.fsm_manager.copy_raw_context_data(top.conversation_id) or {}
        assert state.wait is not None  # kind_of read it
        return await settle_wait(api, root_id, frames, state, state.wait, data)
    if kind != "call":
        return await _try_push_requested(api, root_id, frames, state, greetings)
    config = state.call
    if config is None:
        return False
    data = api.fsm_manager.copy_raw_context_data(top.conversation_id) or {}
    record = data.get(config.result_key)
    if not is_running_in_mode(record, state_id, TARGET_MODE_FRAME):
        if is_running_in_mode(record, state_id, TARGET_MODE_PRIMITIVE):
            # a tool: applied in place after the commit, once, never pushed (plan 31d45e86)
            return await settle_primitive(
                api, root_id, frames, state, config, data, _refuse
            )
        if _is_unknown_mode(record, state_id):
            # no host of another mode exists (delegated mode was removed): fail, never wait forever
            target = chosen_target(config, data)
            await _refuse(
                api, root_id, state_id, config, Reason.UNKNOWN_TARGET, target, None
            )
            return True
        return False
    # Everything below comes from the parent's own definition and context, never the record.
    target = chosen_target(config, data)
    if state.role is not None:
        # a role is served by no call target (Tier B was removed with delegated mode): a frame request
        # on a state that wears one (Pass 1 writes none; this is a forged or foreign record) is
        # never pushed with the role dropped
        await _refuse(api, root_id, state_id, config, Reason.PUSH_FAILED, target, None)
        return True
    if target is None:
        await _refuse(api, root_id, state_id, config, Reason.UNKNOWN_TARGET, None, None)
        return True
    resolver = api._targets
    resolved: ResolvedTarget | None = (
        None
        if resolver is None
        else resolver.resolve_target(target, conversation_id=top.conversation_id)
    )
    if resolved is None:
        await _refuse(
            api, root_id, state_id, config, Reason.UNKNOWN_TARGET, target, None
        )
        return True
    # the request was marked from the lookup of the turn: a frame the mark does not describe
    # (the registry changed in between) would be taken for another kind after a restart
    if (record.get("program") is True) != (resolved.program is not None):
        await _refuse(
            api, root_id, state_id, config, Reason.PUSH_FAILED, target, resolved
        )
        return True
    inputs = call_inputs(config, data, copy_values=True)
    if inputs is None:
        await _refuse(
            api, root_id, state_id, config, Reason.INPUTS_MISSING, target, resolved
        )
        return True

    async def refuse(reason: Reason) -> None:
        await _refuse(api, root_id, state_id, config, reason, target, resolved)

    if resolved.program is None:
        plan = PushPlan(
            resolved.definition,
            inputs,
            config.max_steps,
            config.max_seconds,
            outputs=(*resolved.outputs, *(resolved.returns or {}).values()),
            declared_inputs=resolved.inputs,
        )
    else:
        planned = plan_frame(api, resolved, inputs, config, state_id)
        if isinstance(planned, Reason):
            await refuse(planned)
            return True
        resolved, plan = planned
    return await _push_plan(
        api, root_id, frames, state, record, plan, resolved, refuse, greetings
    )


async def _try_push_requested(
    api: _ApiSurface,
    root_id: str,
    frames: list[FSMStackFrame],
    state: State,
    greetings: list[str],
) -> bool:
    """The push of a kind settle does not judge itself: its executor plans it."""
    top = frames[-1]
    executor = executor_for(state, api._executors)
    result_key = kind_of(state).result_key(state)
    if not executor.serves_requests or result_key is None:
        return False
    data = api.fsm_manager.copy_raw_context_data(top.conversation_id) or {}
    record = data.get(result_key)
    unknown_mode = _is_unknown_mode(record, state.id, primitive_ok=False)
    if not (
        unknown_mode or is_running_in_mode(record, state.id, TARGET_MODE_FRAME)
    ) or not isinstance(record, dict):
        return False
    ctx = PushContext(
        root_id, top.conversation_id, state, top.fsm_definition, data, record
    )

    async def refuse(reason: Reason) -> None:
        final = await executor.arefusal(ctx, reason)
        api.update_context(root_id, {result_key: dict(final)})

    if unknown_mode:  # no host of another mode exists: fail, never wait forever
        await refuse(Reason.UNKNOWN_TARGET)
        return True
    plan = await executor.aplan_push(ctx)
    if plan is None:
        return False  # not this executor's request: left as it is
    if not isinstance(plan, PushPlan):  # the FINAL record of a refusal it decided
        api.update_context(root_id, {result_key: dict(plan)})
        return True
    return await _push_plan(
        api, root_id, frames, state, record, plan, None, refuse, greetings
    )


async def _push_plan(
    api: _ApiSurface,
    root_id: str,
    frames: list[FSMStackFrame],
    state: State,
    record: Mapping[str, Any],
    plan: PushPlan,
    resolved: ResolvedTarget | None,
    refuse: Callable[[Reason], Awaitable[None]],
    greetings: list[str],
) -> bool:
    """The push both kinds share: the stack bound, ``apush_fsm`` with ONLY the data of
    ``plan.inputs`` (``filter_caller_inputs``) over the seed of a program frame and
    ``inherit_context=False``, the marks, ``on_pushed``. Always ``True`` (the stack or the
    record changed); a refusal is written by ``refuse``."""
    top = frames[-1]
    if len(frames) >= DEFAULT_MAX_STACK_DEPTH:
        await refuse(Reason.DEPTH_REFUSED)
        return True
    handed = filter_caller_inputs(
        plan.inputs,
        side=InputSide.FRAME,
        source=f"FSM '{plan.definition.name}'",
        definition=plan.definition,
        outputs=plan.outputs,
        declared_inputs=plan.declared_inputs,
    )
    child, handed = bind_frame(api, plan.frame, handed)
    pushed = False
    try:
        if child is None:
            greeting = await api.apush_fsm(
                root_id,
                plan.definition,
                context_to_pass=handed,
                inherit_context=False,
                max_steps=plan.max_steps,
                max_seconds=plan.max_seconds,
            )
        else:  # a program frame: the id its tools are already bound to
            greeting = await api._apush(
                root_id,
                plan.definition,
                handed,
                inherit_context=False,
                max_steps=plan.max_steps,
                max_seconds=plan.max_seconds,
                child_id=child,
            )
        pushed = True
    except LLMResponseError as error:
        # the push rolled itself back (D-020): an outage of the greeting is a final `failed`
        # record, so the failure edge fires on the next turn (D-026 (6)); it is not asked again
        await refuse(reason_of_llm_error(error))
        return True
    except (FSMError, ValueError) as error:
        logger.warning(
            f"State '{state.id}' could not push its child: "
            f"{type(error).__name__}: {error}"
        )
        await refuse(Reason.PUSH_FAILED)
        return True
    finally:
        if child is not None and not pushed:
            api.fsm_manager._frames.pop(child, None)
    if plan.frame is not None and child is not None:
        api.fsm_manager._exempt_turn_seconds(child, plan.frame.seconds_exempt)
    if greeting:
        greetings.append(greeting)
    executor = executor_for(state, api._executors)
    with api._stack_lock:
        child_id = api.conversation_stacks[root_id][-1].conversation_id
        depth = len(api.conversation_stacks[root_id])
        if resolved is not None:
            api._call_marks.pushed[child_id] = resolved
    if executor.watches_outage:
        # DECISION plan-2026-11-18T071726-5a6a1f80/D-015
        # The outage is a POSITION taken at the push (the log, then the ledger, then the meter,
        # then 0: `runtime.usage.watch_provider_errors`), not a before and after of
        # `usage().errors`. Do NOT go back to comparing that count alone (a `reset_usage()`
        # mid-run and an interface with no meter lost the outage), do NOT add the ledger to the
        # log (one source answers) and do NOT take the position at the pop (the child has
        # already run by then). See decisions.md D-015 of plan 5a6a1f80.
        try:
            # the role connections of the host's catalog are called by the same frames, so
            # the meter fallback counts them too (step 13 of plan 32019baf; the log source
            # counts by frame and needs nothing)
            reader = watch_provider_errors(
                api.llm_interface,
                api._event_log,
                root_id,
                depth - 1,
                more=None if api._roles is None else api._roles.built_interfaces,
            )
        except Exception:  # a source that cannot start answers 0
            reader = None
        if reader is not None:
            with api._stack_lock:
                api._call_marks.errors[child_id] = reader
        # the signals of the child, from the same push (D-012 of plan c720601d)
        if api._event_log is not None:
            watch = watch_frame_signals(api._event_log, root_id, depth - 1)
            with api._stack_lock:
                api._call_marks.signals[child_id] = watch
    await executor.on_pushed(root_id, top.conversation_id, child_id, state, record)
    return True


async def _refuse(
    api: _ApiSurface,
    root_id: str,
    state_id: str,
    config: CallStateConfig,
    reason: Reason,
    target: str | None,
    resolved: ResolvedTarget | ResolvedPrimitive | None,
) -> None:
    """Write the FINAL ``failed`` record of a call settle cannot run (through ``update_context``,
    so the log holds it like any context write); the failure edge fires on the next turn."""
    final = final_record(
        state_id,
        Status.FAILED,
        reason,
        target,
        None if resolved is None else resolved.template_identity,
        getattr(resolved, "instance_identity", None),  # a primitive has none
    )
    api.update_context(root_id, {config.result_key: final})
