"""Bounded message-free runs of ``API`` (``RunMixin``): ``run_until_terminal`` and its stream, the
budgets, the ``before_step`` hook rounds, the dwell rule (``dwell_steps``) and the exempt-state
check.

The comments below say why the one round sequence lives here and where the dwell rule sits in it.
"""

from __future__ import annotations

import inspect
import time
from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Collection,
    Iterator,
)
from contextlib import aclosing, contextmanager
from dataclasses import dataclass

from fsm_llm.aio import SYNC, acall, acall_stream, iterate_sync, run_sync
from fsm_llm.constants import DEFAULT_DWELL_STEPS
from fsm_llm.core.codes import Reason
from fsm_llm.core.definitions import (
    AdvanceResult,
    FSMDefinition,
    FSMError,
    RunBudgetExceededError,
    checked_key_names,
)
from fsm_llm.engine.fsm.budget import (
    EndedFrameOffer,
    _check_dwell_steps,
    _check_run_budgets,
)

from .calls import pops_ended_child, settle
from .frame_stacks import frame_stacks
from .helpers import context_run
from .surface import _ApiSurface
from .suspension import _DwellWatch, settled_suspension

#: ``before_step``: called with the number of the next step; an async hook may return an
#: awaitable, which the run awaits (in sync mode it must not really suspend).
_BeforeStep = Callable[[int], Awaitable[None] | None]


async def _await(awaitable: Awaitable[None]) -> None:
    await awaitable


async def _call_hook(before_step: _BeforeStep, step: int) -> None:
    """Call ``before_step(step)`` and await what it returns when that is awaitable.

    In sync mode the awaitable is stepped with ``run_sync``: one that really suspends raises
    ``SuspendedInSyncModeError`` here, inside the round generator (a bare ``await`` leaves the
    generator "running" and the caller gets a ``RuntimeError`` from its ``aclose``).
    """
    result = before_step(step)
    if not inspect.isawaitable(result):
        return
    if SYNC.get():
        run_sync(_await(result))
    else:
        await result


def _seconds_exempt_set(states: Collection[str]) -> frozenset[str]:
    """Validate ``seconds_exempt_states`` of a bounded run; return it as a set.

    Contract: ``states`` must be a collection of state ids (``str``), not a
    single ``str`` (whose characters would be taken as ids); ``ValueError``
    otherwise (``definitions.checked_key_names``). Returns a ``frozenset``
    (empty for ``()``).
    """
    return frozenset(checked_key_names(states, argument="seconds_exempt_states"))


# The one bounded-run sequence of both run loops: ended check and budgets before every step, asked again after the hook; never hold a lock across the yield or copy it in a subpackage.
async def _run_rounds(
    api: _ApiSurface,
    conversation_id: str,
    max_steps: int,
    max_seconds: float | None,
    before_step: _BeforeStep | None,
    seconds_exempt: frozenset[str] = frozenset(),
    context_hook: _BeforeStep | None = None,
    dwell_steps: int | None = None,
    outcome: _RunOutcome | None = None,
) -> AsyncGenerator[int, None]:
    """Yield 1, 2, ... once for each step a bounded run is allowed to take.

    Contract: the caller runs exactly one step of ``conversation_id`` per
    yielded number and then asks for the next. Each round, in order: when
    the top of the FSM stack has ended, first let ``settle`` pop it when it is the
    child of a call state (the round then starts again on the new top),
    then stop (normal return) unless it is a
    pushed frame (stack depth above 1) and ``before_step(n)``, called once
    for it, pops it (``_hook_popped_ended_frame``), in which case the round
    starts again on the new top (that call is not a step and is not gated
    by the budgets); when the top waits on a record of its own, stop (normal return,
    ``outcome.suspended`` set to its reason) if it still waits after one settle
    (``settled_suspension``: no hook, no charge; a set cancel token raises); raise
    ``RunBudgetExceededError`` when ``max_seconds`` have passed since the first
    round began, or when ``max_steps`` steps were already taken (the seconds
    budget is reported when both are spent); with ``dwell_steps``, stop (normal
    return, ``outcome.suspended`` set to ``Reason.NEEDS_USER_INPUT``) once the top
    of the stack stood still for that many steps in a row (``_DwellWatch``; no hook
    runs and nothing is charged for that round); call ``before_step(n)``, then ask
    "ended" and the seconds budget once more (the hook may have ended the
    conversation or used up the time); yield ``n``. Whatever ``before_step``
    raises propagates unchanged and no step runs. Budgets must already be
    valid (``_check_run_budgets``). A step that raises in the caller ends the
    run: the generator is simply not resumed. A conversation ID that was never
    started is not "ended" (``has_conversation_ended`` answers ``False`` for it),
    so the first round is yielded after ``before_step(1)`` and the caller's own
    first call on that ID raises ``ValueError``. A spent
    seconds budget does not stop a round whose current state (top of the
    stack) is in ``seconds_exempt``; the steps budget still applies there.
    """
    started = time.monotonic()
    steps_done = 0
    dwell = None if dwell_steps is None else _DwellWatch(dwell_steps)

    # The seconds budget is waived only in the states the caller names, never the steps budget, and never decided in a subpackage.
    def check_seconds() -> None:
        if max_seconds is None or time.monotonic() - started < max_seconds:
            return
        if seconds_exempt and (
            api.get_current_state(conversation_id) in seconds_exempt
        ):
            return
        raise RunBudgetExceededError("seconds", max_seconds, steps_done)

    while True:
        # An ended pushed frame is offered to `before_step` once so the hook can pop it; the offer is no step and is not gated on the budgets.
        if api.has_conversation_ended(conversation_id):
            if await _settle_ended_call_child(api, conversation_id):
                continue
            if before_step is None or not await _hook_popped_ended_frame(
                api, conversation_id, before_step, EndedFrameOffer(steps_done + 1)
            ):
                return
            continue
        # A top waiting on its own record is asked here, before both budgets, with one waiting-only settle: no hook, no step, no charge, never the general settle.
        waiting = await settled_suspension(api, conversation_id)
        if waiting is not None:
            if outcome is not None:
                outcome.suspended = waiting
            return
        check_seconds()
        if steps_done >= max_steps:
            raise RunBudgetExceededError("steps", max_steps, steps_done)
        # The dwell rule is asked once per round, after the budgets and before the hooks; another pending stop wins, and the visit counter counts only when the definition reads it.
        if dwell is not None and dwell.stalled(api, conversation_id):
            if outcome is not None:
                outcome.suspended = Reason.NEEDS_USER_INPUT
            return
        # The context hook runs before the caller's at each step, never at the ended-frame offer (a charge there counts a step that never runs).
        hooks = [h for h in (context_hook, before_step) if h is not None]
        for hook in hooks:
            await _call_hook(hook, steps_done + 1)
        if hooks:
            if api.has_conversation_ended(conversation_id):
                return
            check_seconds()
        yield steps_done + 1
        steps_done += 1


def _stack_depth(api: _ApiSurface, conversation_id: str) -> int:
    """Frames on the stack of ``conversation_id``; 0 once it is closed.

    Contract: one ``FrameStacks`` read; never raises and refreshes no idle timer.
    """
    return frame_stacks(api).depth(conversation_id)


# An ended call child is popped by settle from the run loop too (else the call never finishes); no pop by hand, no step counted, no budget gate.
async def _settle_ended_call_child(api: _ApiSurface, conversation_id: str) -> bool:
    """Let ``settle`` pop an ended call child; True when the stack got shallower.

    Contract: called by ``_run_rounds`` only when the top of the stack has ended. Returns False
    without a call when the depth is 1 or less. Otherwise awaits ``settle`` (a no-op unless the
    top is a child of a ``running`` call record; it can only pop here, so it drops no greeting)
    and answers whether the frame is gone. What ``settle`` raises propagates unchanged.
    """
    depth = _stack_depth(api, conversation_id)
    if depth <= 1:
        return False
    await settle(api, conversation_id)
    return _stack_depth(api, conversation_id) < depth


async def _hook_popped_ended_frame(
    api: _ApiSurface,
    conversation_id: str,
    before_step: _BeforeStep,
    step: int,
) -> bool:
    """Offer an ended pushed frame to ``before_step``; True if the run goes on.

    Contract: called by ``_run_rounds`` only when the top of the stack has
    ended. Returns False without calling the hook when the stack depth is 1
    or less (the root ended, or the conversation was closed). Otherwise calls
    ``before_step(step)`` once (what it raises propagates unchanged) and
    returns True when the top is no longer ended or the stack is shallower
    than before the call (the hook popped), False otherwise. So a hook that
    pushes a live FSM on the ended frame continues the run on that FSM, while
    one that pushes an FSM that has already ended (a terminal initial state),
    with or without a pop first, ends the run: a run never loops through
    hook calls without a step.
    """
    depth = _stack_depth(api, conversation_id)
    if depth <= 1:
        return False
    await _call_hook(before_step, step)
    if not api.has_conversation_ended(conversation_id):
        return True
    return _stack_depth(api, conversation_id) < depth


@dataclass
class _RunOutcome:
    """How ONE bounded run stopped without its conversation ending, read by its caller after
    the rounds: ``suspended`` is the reason (``Reason.NEEDS_USER_INPUT`` from the dwell rule),
    else ``None``."""

    suspended: Reason | None = None


def _stamped(result: AdvanceResult, reason: Reason) -> AdvanceResult:
    """*result* with ``suspended=reason``, built through the model's validation.

    Contract: raises ``ValidationError`` for a reason outside ``SUSPENSION_REASONS`` or a result
    that ``ended`` (``model_copy(update=...)`` skips the validator and would keep either).
    """
    return AdvanceResult.model_validate({**dict(result), "suspended": reason})


def _check_exempt_states(
    exempt: frozenset[str], fsm_defs: Collection[FSMDefinition]
) -> None:
    """Refuse ``seconds_exempt_states`` ids that are states of none of ``fsm_defs``.

    Contract: ``fsm_defs`` are the definitions the run can step first: the
    one at the top of the conversation's stack when the run is called, or,
    when that top is an ended pushed frame the hook may pop, every frame
    below it. Raises ``ValueError`` naming the unknown ids (sorted) and the
    definitions; returns ``None`` otherwise.
    """
    known = {state for fsm_def in fsm_defs for state in fsm_def.states}
    unknown = sorted(exempt - known)
    if unknown:
        names = ", ".join(f"'{fsm_def.name}'" for fsm_def in fsm_defs)
        raise ValueError(
            f"seconds_exempt_states {unknown} are not states of FSM {names}"
        )


@contextmanager
def _closed_conversation_ends_run(
    api: _ApiSurface, conversation_id: str
) -> Iterator[None]:
    """Let a step's error pass silently when the conversation was closed.

    Contract: wraps exactly one step of a bounded run. When the step raises
    because ``conversation_id`` was closed (``end_conversation`` from another
    thread between the round's "ended" question and the step), the error is
    swallowed and the next round of ``_run_rounds`` ends the run normally.
    Every other error, and any error for a conversation that is still live,
    propagates unchanged.
    """
    try:
        yield
    except (ValueError, KeyError, FSMError):
        if not (
            api._conversation_gone(conversation_id)
            and api._ended_cache_entry(conversation_id) is not None
        ):
            raise


class RunMixin(_ApiSurface):
    """The bounded run loops of one ``API``."""

    def run_until_terminal(
        self,
        conversation_id: str,
        *,
        max_steps: int,
        max_seconds: float | None = None,
        before_step: Callable[[int], None] | None = None,
        seconds_exempt_states: Collection[str] = (),
        dwell_steps: int | None = DEFAULT_DWELL_STEPS,
    ) -> tuple[AdvanceResult, ...]:
        """Run message-free steps (``advance``) until the conversation ends.

        Each round asks the top of the FSM stack whether it has ended (so an
        FSM pushed or popped during the run is followed), checks both budgets,
        calls ``before_step`` and then runs one ``advance``. Budgets are
        checked only between steps: a step that has started is never cut short.
        When the top that has ended is a pushed FSM (stack depth above 1),
        ``before_step`` is called once for it first: if the hook pops it (or
        pushes an FSM that has not ended), the run continues on the new top;
        if not, the run returns as for any ended top.

        Args:
            conversation_id: Existing conversation ID.
            max_steps: Most steps the run may take (at least 1).
            max_seconds: Wall-clock budget for the whole run, measured from
                this call; ``None`` for no time budget.
            before_step: Called before each step, and once when a pushed
                frame has ended, with the number of the next step (1, 2,
                ...). Before a step it runs after the budget checks; it may
                write context (``update_context``) and that step sees it.
                For an ended pushed frame (top of the stack terminal, depth
                above 1) it runs before the budget checks and may pop the
                frame (``pop_fsm``): the run then continues on the new top
                (the call is not a step; the same number is passed again
                before the next step). The run also continues when the hook
                pushes an FSM that has not ended (it runs on top of the
                ended frame); otherwise (no pop, or a pushed FSM whose
                initial state is terminal) the run returns.
                What it raises propagates unchanged and no step runs.
            seconds_exempt_states: State ids in which a spent ``max_seconds``
                does not stop the run (a wind-down that must finish once
                reached); ``max_steps`` still applies, so in an exempt state
                the overrun past ``max_seconds`` is bounded only by the steps
                left times one step's duration. Default: none. Each id must
                be a state of the definition at the top of the stack when
                the run is called (``ValueError`` otherwise; not checked for
                a conversation that has already ended, which runs nothing).
                When that top is an ended pushed frame and ``before_step``
                is given, each id must be a state of some frame below it
                (the hook may pop down to any of them).
                Each round matches the CURRENT top of the stack by state id
                only: when a handler pushes a child FSM during the run, a
                child state whose id is in the set is exempt too, and the
                parent's exempt states count again once the child is
                popped.
            dwell_steps: An int of at least 2, by default
                ``fsm_llm.constants.DEFAULT_DWELL_STEPS`` (3), or ``None`` to
                turn the rule off (the loop then runs until the conversation
                ends or a budget is spent, as before plan 9ee64bbc step 5).
                The run returns, without ending, once that many steps in a
                row changed nothing at the top of the stack: the same frame,
                state and stack depth, the same public data (as ``get_data``
                returns it) and, when the top's definition reads ``visits``
                (a gate, a ``set`` or an input expression), the same visit
                counter. The history and the other internal keys are not
                compared, so a state that only speaks stands still, and so
                does a self-loop whose counter nothing reads. A step taken while the top is a child
                that a ``call`` state pushed with a turn
                budget of its own does not count (the engine pops that child
                at its end or budget stop). Asked after both budget checks:
                a budget spent in the same round still raises, and so do a
                set cancel token and a spent ledger of the API's run context
                and a spent lifetime budget of the top frame. The stopping
                round runs no hook and is not a step.

        Returns:
            The ``AdvanceResult`` of every step, in order; ``()`` when the
            conversation had already ended or already waited. A conversation
            closed during the run ends it normally with the results so far. The
            last result carries ``suspended``: ``Reason.NEEDS_USER_INPUT`` when
            ``dwell_steps`` stopped the run, ``Reason.AWAITING_NOTICE`` when the
            top waits on a ``wait`` record that one settle (before the budgets)
            did not end, ``Reason.AWAITING_APPROVAL`` when the approver of the
            top's ``call`` answered pending again on that settle (D-033: it is
            asked again at the next entry). A caller reads ``results[-1].suspended``,
            ``get_suspension`` (also after ``()``) or ``has_conversation_ended``.

        Raises:
            ValueError: an invalid ``max_steps``, ``max_seconds`` (wrong
                type, ``max_steps < 1``, ``max_seconds <= 0``),
                ``dwell_steps`` (not ``None`` or an int of at least 2) or
                ``seconds_exempt_states`` (a ``str``, a non-``str`` member,
                or an id that is not a state of the running definition), or a
                conversation ID that was never started.
            RunBudgetExceededError: a budget was spent before the conversation
                ended. The steps already run are kept in the conversation, but
                the error does not carry their ``AdvanceResult``s: read the
                replies from ``get_conversation_history`` and the position
                from ``get_current_state`` / ``get_data``.
            FSMError: a step failed (that step is rolled back as a
                ``converse`` turn is, see ``advance``; earlier steps are
                kept), or a turn is already running for the conversation.
        """
        return run_sync(
            self.arun_until_terminal(
                conversation_id,
                max_steps=max_steps,
                max_seconds=max_seconds,
                before_step=before_step,
                seconds_exempt_states=seconds_exempt_states,
                dwell_steps=dwell_steps,
            )
        )

    async def arun_until_terminal(
        self,
        conversation_id: str,
        *,
        max_steps: int,
        max_seconds: float | None = None,
        before_step: Callable[[int], Awaitable[None] | None] | None = None,
        seconds_exempt_states: Collection[str] = (),
        dwell_steps: int | None = DEFAULT_DWELL_STEPS,
    ) -> tuple[AdvanceResult, ...]:
        """The async twin of ``run_until_terminal``: each step awaits ``aadvance``, and an
        async ``before_step`` (one that returns an awaitable) is awaited."""
        _check_run_budgets(max_steps, max_seconds)
        _check_dwell_steps(dwell_steps)
        max_steps, max_seconds, hook = context_run(
            self._context, max_steps, max_seconds
        )
        exempt = self._checked_exempt_states(
            conversation_id, seconds_exempt_states, before_step
        )
        outcome = _RunOutcome()
        results: list[AdvanceResult] = []
        async with aclosing(
            _run_rounds(
                self,
                conversation_id,
                max_steps,
                max_seconds,
                before_step,
                exempt,
                hook,
                dwell_steps,
                outcome,
            )
        ) as rounds:
            async for _ in rounds:
                with _closed_conversation_ends_run(self, conversation_id):
                    results.append(await acall(self, "advance", conversation_id))
        if outcome.suspended is not None and results and not results[-1].ended:
            # a step that ended a frame cannot carry it: the caller asks `get_suspension`
            results[-1] = _stamped(results[-1], outcome.suspended)
        return tuple(results)

    def run_until_terminal_stream(
        self,
        conversation_id: str,
        *,
        max_steps: int,
        max_seconds: float | None = None,
        before_step: Callable[[int], None] | None = None,
        seconds_exempt_states: Collection[str] = (),
        dwell_steps: int | None = DEFAULT_DWELL_STEPS,
    ) -> Iterator[str]:
        """Run message-free steps until the conversation ends, streaming the
        replies.

        The stream form of ``run_until_terminal``: the same rounds, budgets
        and ``before_step`` hook, with each step run by ``advance_stream``.
        Only reply text is yielded, so silent states contribute nothing.
        Arguments and the conversation ID are checked at CALL time; nothing
        else runs before the first ``next()``, and the wall-clock budget is
        measured from it. No lock is held between steps. Closing the stream
        early releases the conversation and keeps the steps already run and
        the partial reply (as ``advance_stream`` does).

        Args:
            conversation_id: Existing conversation ID.
            max_steps: Most steps the run may take (at least 1).
            max_seconds: Wall-clock budget for the whole run; ``None`` for no
                time budget.
            before_step: Called before each step, and once when a pushed
                frame has ended, as in ``run_until_terminal`` (a hook that
                pops the ended frame, or pushes an FSM that has not ended,
                lets the run continue on the new top; otherwise it returns).
            seconds_exempt_states: As in ``run_until_terminal`` (checked
                against the running definition at call time).
            dwell_steps: As in ``run_until_terminal``. A stream it stops
                simply ends, with nothing more yielded: a stream that ended
                with no error while ``has_conversation_ended`` answers False
                stopped this way (it needs a user message), or waits on a
                record of its own (``get_suspension`` names it).

        Yields:
            String chunks of each speaking state's reply as they arrive.

        Raises:
            ValueError: at call time, for an invalid ``max_steps``,
                ``max_seconds``, ``dwell_steps`` or ``seconds_exempt_states``,
                or a conversation ID that was never started.
            RunBudgetExceededError: while iterating, when a budget was spent
                before the conversation ended.
            FSMError: while iterating, when a step failed (after its
                rollback) or a turn is already running for the conversation.

        A conversation closed during the run ends the stream normally, as in
        ``run_until_terminal``.
        """
        return iterate_sync(
            self.arun_until_terminal_stream(
                conversation_id,
                max_steps=max_steps,
                max_seconds=max_seconds,
                before_step=before_step,
                seconds_exempt_states=seconds_exempt_states,
                dwell_steps=dwell_steps,
            )
        )

    def arun_until_terminal_stream(
        self,
        conversation_id: str,
        *,
        max_steps: int,
        max_seconds: float | None = None,
        before_step: Callable[[int], Awaitable[None] | None] | None = None,
        seconds_exempt_states: Collection[str] = (),
        dwell_steps: int | None = DEFAULT_DWELL_STEPS,
    ) -> AsyncGenerator[str, None]:
        """The async twin of ``run_until_terminal_stream``: a plain function (arguments and
        id are checked now) that returns a lazy async generator, each step an
        ``aadvance_stream``."""
        _check_run_budgets(max_steps, max_seconds)
        _check_dwell_steps(dwell_steps)
        max_steps, max_seconds, hook = context_run(
            self._context, max_steps, max_seconds
        )
        # Existence check at call time, holding no lock afterwards. An ended
        # conversation (terminal, or already closed and remembered) is valid
        # and streams nothing; an unknown ID raises ``ValueError`` here.
        exempt = self._checked_exempt_states(
            conversation_id, seconds_exempt_states, before_step
        )

        # Lazy nested closure, as in ``converse_stream`` (see the comment there).
        rounds_args = (self, conversation_id, max_steps, max_seconds, before_step)

        async def _stream() -> AsyncGenerator[str, None]:
            # a stop by the dwell rule just ends the rounds: the stream yields text only
            async with aclosing(
                _run_rounds(*rounds_args, exempt, hook, dwell_steps)
            ) as rounds:
                async for _ in rounds:
                    with _closed_conversation_ends_run(self, conversation_id):
                        async with aclosing(
                            acall_stream(self, "advance_stream", conversation_id)
                        ) as chunks:
                            async for chunk in chunks:
                                yield chunk

        return _stream()

    def _checked_exempt_states(
        self,
        conversation_id: str,
        seconds_exempt_states: Collection[str],
        before_step: _BeforeStep | None,
    ) -> frozenset[str]:
        """Validate a run's ``seconds_exempt_states`` at call time.

        Contract: shape-checks the collection (``_seconds_exempt_set``); for a
        live conversation, checks every id against the definition at the top
        of its stack (``_check_exempt_states``). When that top has ended, the
        ids are checked only if it is a pushed frame and ``before_step`` is
        given (the hook may pop it), against the frames below it; an
        ended run that steps nothing is not checked, unless the top is a
        ``call`` child that settle pops (``pops_ended_child``): the run
        goes on on the parent, so the ids are checked against the frames
        below it even with no hook. An unknown conversation
        ID raises ``ValueError`` (from ``_get_current_fsm_conversation_id``:
        ``has_conversation_ended`` answers ``False`` for it). Returns the
        frozen set.
        """
        exempt = _seconds_exempt_set(seconds_exempt_states)
        ended = self.has_conversation_ended(conversation_id)
        if (
            ended
            and before_step is None
            and not pops_ended_child(self, conversation_id)
        ):
            return exempt
        if not ended:
            # Raises ValueError for an unknown ID or an empty (corrupted) stack.
            self._get_current_fsm_conversation_id(conversation_id)
        if exempt:
            stack = frame_stacks(self).snapshot(conversation_id)
            frames = stack[:-1] if ended else stack[-1:]
            if frames:
                _check_exempt_states(exempt, [frame.fsm_definition for frame in frames])
        return exempt
