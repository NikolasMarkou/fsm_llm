"""Bounded message-free runs of ``API`` (``RunMixin``): ``run_until_terminal`` and its stream, the
budgets, the ``before_step`` hook rounds, the dwell rule (``dwell_steps``) and the exempt-state
check.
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

    In sync mode the awaitable is stepped with ``run_sync``, so one that really suspends
    raises ``SuspendedInSyncModeError`` here: never a bare ``await`` in the round generator.
    """
    result = before_step(step)
    if not inspect.isawaitable(result):
        return
    if SYNC.get():
        run_sync(_await(result))
    else:
        await result


def _seconds_exempt_set(states: Collection[str]) -> frozenset[str]:
    """Validate ``seconds_exempt_states`` of a bounded run; return it as a frozenset.

    A single ``str`` is refused with ``ValueError`` (its characters would be taken as ids).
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
    stop_at_conversation: bool = False,
) -> AsyncGenerator[int, None]:
    """Yield 1, 2, ... once for each step a bounded run is allowed to take.

    The caller runs exactly one step per yielded number. Each round, in order:

    1. An ended top: ``settle`` pops it when it is a call child (the round starts again);
       else a pushed frame is offered to ``before_step`` once and the run returns unless
       the hook popped it. That offer is no step and is not gated by the budgets.
    2. A top that still waits on its own record after one waiting-only settle: return
       with ``outcome.suspended`` set (no hook, no charge).
       So does, with ``stop_at_conversation``, a top in a ``conversation`` state.
    3. ``RunBudgetExceededError`` for spent seconds (waived while the current state is in
       ``seconds_exempt``), then for spent steps.
    4. With ``dwell_steps``, a top that stood still for that many steps: return with
       ``outcome.suspended = Reason.NEEDS_USER_INPUT`` (no hook, no charge).
    5. The hooks, then "ended" and the seconds budget once more, then the yield.

    An id that was never started is not "ended": the caller's own first call on it raises.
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
        if stop_at_conversation and _at_conversation(api, conversation_id):
            if outcome is not None:
                outcome.suspended = Reason.NEEDS_USER_INPUT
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


def _at_conversation(api: _ApiSurface, conversation_id: str) -> bool:
    """Whether the state on top holds the ``conversation`` form: the one that needs a person."""
    top, _ = frame_stacks(api).top_and_depth(conversation_id)
    state = top.fsm_definition.states[api.get_current_state(conversation_id)]
    return state.conversation is not None


def _stack_depth(api: _ApiSurface, conversation_id: str) -> int:
    """Frames on the stack of ``conversation_id``; 0 once it is closed. Never raises."""
    return frame_stacks(api).depth(conversation_id)


# An ended call child is popped by settle from the run loop too (else the call never finishes); no pop by hand, no step counted, no budget gate.
async def _settle_ended_call_child(api: _ApiSurface, conversation_id: str) -> bool:
    """Let ``settle`` pop an ended call child; True when the stack got shallower. ``settle``
    can only pop here, so it drops no greeting."""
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

    True when, after the one call, the top is no longer ended or the stack is shallower. A
    hook that pushes an FSM that has already ended ends the run: a run never loops through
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
    """*result* with ``suspended=reason``, built through the model's validation
    (``model_copy(update=...)`` would skip it and keep a bad reason or an ended result)."""
    return AdvanceResult.model_validate({**dict(result), "suspended": reason})


def _check_exempt_states(
    exempt: frozenset[str], fsm_defs: Collection[FSMDefinition]
) -> None:
    """Raise ``ValueError`` for exempt ids that are states of none of ``fsm_defs``, the
    definitions the run can step first."""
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

    Wraps exactly one step: an ``end_conversation`` from another thread between the round's
    "ended" question and the step ends the run normally at the next round.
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
        stop_at_conversation: bool = False,
    ) -> tuple[AdvanceResult, ...]:
        """Run message-free steps (``advance``) until the conversation ends.

        Each round asks the top of the FSM stack whether it has ended (so an
        FSM pushed or popped during the run is followed), checks both budgets,
        calls ``before_step`` and then runs one ``advance``. Budgets are
        checked only between steps: a step that has started is never cut short.

        Args:
            max_steps: Most steps the run may take (at least 1).
            max_seconds: Wall-clock budget of the whole run, from this call.
            before_step: Called with the number of the next step after the
                budget checks; it may write context and that step sees it.
                What it raises propagates. For an ended pushed frame on top it
                is called once: the run continues if the hook pops the frame
                (``pop_fsm``) or pushes an FSM that has not ended.
            seconds_exempt_states: State ids in which a spent ``max_seconds``
                does not stop the run (a wind-down that must finish);
                ``max_steps`` still applies. Each id must be a state of the top
                of the stack at the call, or of a frame below an ended pushed
                top. A round matches the current top by state id only.
            dwell_steps: An int of at least 2, or ``None`` to turn the rule
                off. The run returns, without ending, once that many steps in a
                row changed nothing at the top of the stack: frame, state,
                depth, public data (as ``get_data`` returns it) and, when the
                definition reads ``visits``, the visit counter. A step at a
                child that a ``call`` state pushed with a turn budget of its
                own does not count.
            stop_at_conversation: Return before a step on a ``conversation`` state: for
                a host that answers a person, after each ``converse``. Leave it off for
                a graph whose conversation states run with no person (an agent).

        Returns:
            The ``AdvanceResult`` of every step, in order; ``()`` when the
            conversation had already ended or already waited. A conversation
            closed during the run ends it normally. When the run stopped
            without ending, the last result carries ``suspended``:
            ``Reason.NEEDS_USER_INPUT`` (the dwell rule, a conversation state),
            ``Reason.AWAITING_NOTICE`` or ``Reason.AWAITING_APPROVAL``;
            ``get_suspension`` answers the last two also after ``()``.

        Raises:
            ValueError: an invalid argument, or a conversation ID that was
                never started.
            RunBudgetExceededError: a budget was spent before the conversation
                ended. The steps already run are kept; the error carries no
                results.
            FSMError: a step failed (it is rolled back, earlier steps are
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
                stop_at_conversation=stop_at_conversation,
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
        stop_at_conversation: bool = False,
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
                stop_at_conversation,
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
        stop_at_conversation: bool = False,
    ) -> Iterator[str]:
        """Run message-free steps until the conversation ends, streaming the
        replies.

        The stream form of ``run_until_terminal``: the same arguments, rounds
        and budgets, each step run by ``advance_stream``. Only reply text is
        yielded. Arguments and the conversation ID are checked at CALL time
        (``ValueError``); nothing else runs before the first ``next()``, and
        the wall-clock budget is measured from it. No lock is held between
        steps. Closing the stream early releases the conversation and keeps
        the steps already run and the partial reply.

        A stream that ended with no error while ``has_conversation_ended``
        answers False was stopped by ``dwell_steps`` or waits on a record of
        its own (``get_suspension``). ``RunBudgetExceededError`` and
        ``FSMError`` are raised while iterating.
        """
        return iterate_sync(
            self.arun_until_terminal_stream(
                conversation_id,
                max_steps=max_steps,
                max_seconds=max_seconds,
                before_step=before_step,
                seconds_exempt_states=seconds_exempt_states,
                dwell_steps=dwell_steps,
                stop_at_conversation=stop_at_conversation,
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
        stop_at_conversation: bool = False,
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
                _run_rounds(
                    *rounds_args,
                    exempt,
                    hook,
                    dwell_steps,
                    stop_at_conversation=stop_at_conversation,
                )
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

        Every id must be a state of the top of the stack or, for an ended top the run can
        leave (a ``before_step`` hook that may pop it, or a ``call`` child that settle
        pops), of a frame below it. An unknown conversation ID raises ``ValueError``.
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
