"""How a run of an FSM body becomes its ``RunResult`` (``RunOutcomeMixin`` of
``FsmInstance``), the run's record in its event log, and the seams of a leg.
"""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from fsm_llm.aio import aoffload
from fsm_llm.core.codes import MessageSource, Reason, Status, message_source
from fsm_llm.core.definitions import AdvanceResult, StateResult
from fsm_llm.core.definitions.executable import (
    ExecutableError,
    InstantiationError,
)
from fsm_llm.core.definitions.results import last_failure_reason
from fsm_llm.core.results import Identity, RunResult
from fsm_llm.engine.api import API
from fsm_llm.engine.api.events import close_run, record_run_end
from fsm_llm.engine.api.suspension import run_suspension
from fsm_llm.engine.context import RunContext
from fsm_llm.logging import logger
from fsm_llm.runtime import (
    EventLog,
    EventType,
    LogLockedError,
    RedactionKind,
    filter_context,
    to_jsonable,
)
from fsm_llm.runtime.checkpoint import run_marks
from fsm_llm.runtime.filtering import visible_outputs

if TYPE_CHECKING:
    from .adapters import FinishSeam, FsmInstance, GraphExecutable

__all__ = [
    "SPAWN_ABANDONED",
    "WAITS_FOR_USER",
    "RunHeldError",
    "RunOutcomeMixin",
    "close_lost",
    "has_ended",
    "held",
    "open_run",
    "record_end",
    "record_mark",
    "run_log_of",
    "taken",
    "site_fields",
    "waits_for_user",
    "was_abandoned",
    "wear",
]

#: The errors in flight a ``run/end`` records as ``aborted/cancelled``.
_CANCELS = (asyncio.CancelledError, KeyboardInterrupt, SystemExit)
#: The ``kind`` of the ``decision`` a spawned run logs when a leg of it waits for a user message.
WAITS_FOR_USER = "needs_user_input"
#: The ``kind`` of the ``decision`` a spawned run logs when it started after its spawner gave up.
SPAWN_ABANDONED = "spawn_abandoned"


def record_mark(api: API, handle: str, kind: str) -> None:
    """Append the ``decision`` *kind* to the log of the held run *handle*, at its top
    frame (the stack fold then reads no pop into it). Best effort: one WARNING, never
    raises."""
    log = api.event_log
    if log is None:
        return
    try:
        frame = api.get_stack_depth(handle) - 1
        log.append(handle, EventType.DECISION, frame=frame, kind=kind)
    except Exception as error:
        logger.warning(
            f"run {handle}: its {kind} mark is not recorded ({type(error).__name__})"
        )


def wear(api: API, handle: str, context: RunContext | None) -> None:
    """Give the root conversation *handle* of *api* the ambient role *context* carries,
    if any, before the conversation starts or is taken back."""
    ambient = getattr(context, "ambient", None)
    if ambient is not None:
        api.fsm_manager._bindings.bind(handle, ambient=ambient)


def site_fields(context: RunContext) -> dict[str, Any]:
    """The ``site`` a run's ``run/start`` records, when its context carries one."""
    site = getattr(context, "spawn_site", None)
    return {} if site is None else {"site": site}


def _is_mark(event: Mapping[str, Any], kind: str) -> bool:
    return event.get("type") == EventType.DECISION.value and event.get("kind") == kind


def waits_for_user(events: Iterable[Mapping[str, Any]]) -> bool:
    """True when the last leg of the run of *events* stopped to wait for a user message
    (its mark, and no ``turn/start`` after it)."""
    waiting = False
    for event in events:
        if _is_mark(event, WAITS_FOR_USER):
            waiting = True
        elif event.get("type") == EventType.TURN_START.value:
            waiting = False
    return waiting


def was_abandoned(events: Iterable[Mapping[str, Any]]) -> bool:
    """True when the run of *events* started after its spawner was told it did not."""
    return any(_is_mark(event, SPAWN_ABANDONED) for event in events)


class RunOutcomeMixin:
    """The result mapping of ``FsmInstance``."""

    if TYPE_CHECKING:
        # Provided by ``FsmInstance`` (declared for mypy only).
        executable: GraphExecutable
        instance_identity: str

    def _outcome(
        self,
        api: API,
        conversation_id: str,
        results: Sequence[AdvanceResult],
        greeting: str | None,
        context: RunContext,
        identity: Identity,
        finish: FinishSeam | None,
        *,
        keep: bool = False,
    ) -> RunResult:
        """The result of a run whose step loop returned.

        A suspension is mapped after ``context.raise_if_stopped()`` (a set token or a
        spent ledger outranks it): ``running`` with the conversation as handle when
        *keep*, else ``aborted``. An ended run is ``_finished`` and, with *finish*, the
        host's verdict.
        """
        # A run the loop stopped without ending is `aborted/<reason>`, mapped after `raise_if_stopped`, with no handle, answer or `finish`, unless it keeps its continuation (`running`).
        suspended = run_suspension(api, conversation_id, results)
        if suspended is not None:
            context.raise_if_stopped()
            return self._stopped(
                Status.RUNNING if keep else Status.ABORTED,
                suspended,
                conversation_id if keep else None,
                identity,
                suspended=True,
                steps_done=len(results),
            )
        data = api.get_data(conversation_id)
        final_state = api.get_current_state(conversation_id)
        spoken = [r.response for r in results if r.response]
        finished = self._finished(
            data,
            answer=(spoken[-1] if spoken else greeting) or None,
            steps=len(results),
            final_state=final_state,
            handle=conversation_id,
            identity=identity,
            terminal=results[-1].result if results else None,
            strict=finish is None,
            entered_from=(results[-1].state_before,) if results else (),
        )
        if finish is None:
            return finished
        verdict = finish(finished, data)
        if not isinstance(verdict, RunResult):
            raise TypeError(
                f"finish must return a RunResult, got {type(verdict).__name__}"
            )
        return verdict

    def _identity(self) -> Identity:
        """Both digests of a run of this instance: the template's and the instance's."""
        return Identity(
            template_identity=self.executable.template_identity,
            instance_identity=self.instance_identity,
        )

    def _stopped(
        self,
        status: Status,
        reason: Reason,
        handle: str | None,
        identity: Identity,
        **detail: Any,
    ) -> RunResult:
        """The result of a stop."""
        return RunResult(
            status=status,
            reason=reason,
            detail={"kind": self.executable.kind, **detail},
            identity=identity,
            handle=handle,
        )

    def _finished(
        self,
        data: Mapping[str, Any],
        *,
        answer: str | None,
        steps: int,
        final_state: str,
        handle: str,
        identity: Identity,
        terminal: StateResult | None = None,
        strict: bool = True,
        entered_from: Collection[str] = (),
    ) -> RunResult:
        """The result of a run that ended. A terminal that declares a failure is the
        status of the run, ahead of an absent declared output; with no reason of its own
        it takes that of the last failed call record."""
        owner = self.executable
        envelope = owner.envelope
        detail = {"kind": owner.kind, "steps": steps, "final_state": final_state}
        # a strategy declaration never goes with a template, so it is the label
        strategy = envelope.body.strategy
        if strategy is not None:
            source = {
                orchestrator: data[key]
                for orchestrator, key in strategy.results.items()
                if data.get(key) is not None
            }
            solution = source.get(strategy.solution_key)
            answer = solution if isinstance(solution, str) and solution else answer
        else:
            source = dict(data)
        declared = owner.contract.outputs
        absent = [key for key in declared if key not in source]
        # a terminal that declares a failure is the status of the run (its reason is static, so
        # the step that failed gives it: a chain has one failed state for every step)
        failed = terminal is not None and terminal.status in (
            Status.FAILED,
            Status.ABORTED,
        )
        if failed and absent:
            detail = {**detail, "missing": absent}
        if absent and strict and not failed:
            return RunResult(
                status=Status.FAILED,
                reason=Reason.RETURN_KEYS_MISSING,
                answer=answer,
                detail={**detail, "missing": absent},
                identity=identity,
                handle=handle,
            )
        # `fsm-llm-run` prints these, so a secret-named entry stays out, declared or not
        outputs = visible_outputs(
            {key: source[key] for key in declared if key in source}
            if declared
            else (source if strategy is not None else {})
        )
        status, reason = (
            (terminal.status, terminal.reason)
            if terminal is not None
            else (Status.OK, None)
        )
        return RunResult(
            status=status,
            reason=(reason or last_failure_reason(data, entered_from=entered_from))
            if failed
            else reason,
            outputs=outputs,
            answer=answer,
            detail=detail,
            identity=identity,
            handle=handle,
        )


def record_end(
    api: API | None,
    conversation_id: str | None,
    target: str,
    identity: Identity,
    outcome: RunResult | None,
    *,
    with_outputs: bool = False,
) -> None:
    """Write the ``run/end`` of a held run that ends here (best effort: never raises).

    Called from the ``finally`` of ``FsmInstance._drive`` only, before the conversation
    is ended. With no outcome the error in flight decides: ``aborted/cancelled`` for a
    cancel or an interrupt, else ``failed``. *with_outputs* (a spawned run) adds the
    declared outputs as ONE blob through the log's own filters, for the spawner.
    """
    if api is None or conversation_id is None:
        return
    if outcome is not None:
        status, reason = outcome.status, outcome.reason
    elif isinstance(sys.exc_info()[1], _CANCELS):
        status, reason = Status.ABORTED, Reason.CANCELLED
    else:
        status, reason = Status.FAILED, None
    refs: dict[str, Any] = {}
    log = api.event_log
    if with_outputs and outcome is not None and outcome.outputs and log is not None:
        if log.stores_values:
            try:
                body = filter_context({"outputs": to_jsonable(outcome.outputs)})
                refs["outputs_ref"] = log.put_json(body, kind=RedactionKind.DELTA)
            except Exception as error:
                logger.warning(
                    f"run {conversation_id}: its outputs are not recorded in run/end "
                    f"({type(error).__name__})"
                )
    record_run_end(
        log,
        conversation_id,
        target=target,
        status=status.value,
        reason=None if reason is None else reason.value,
        template_identity=identity.template_identity,
        instance_identity=identity.instance_identity,
        **refs,
    )


@contextmanager
def run_log_of(context: RunContext) -> Iterator[EventLog]:
    """The event log of *context* to read a run from: its own ``EventLog``, or a fresh
    reader of its path closed on exit. ``ExecutableError`` with none."""
    event_log = context.event_log
    if event_log is None:
        raise ExecutableError(
            "resume needs the run's event log in the run context (RunContext(event_log=...))"
        )
    if isinstance(event_log, EventLog):
        yield event_log
        return
    with EventLog(event_log) as reader:
        yield reader


def open_run(log: EventLog, handle: str, target: str) -> tuple[dict[str, Any], Any]:
    """The ``run/start`` of the OPEN run *handle* of *target*, and its record;
    ``ExecutableError`` for no run, an ended run, another executable's run or a
    ``shape`` run."""
    start, end = run_marks(log.read(handle))
    if start is None:
        raise ExecutableError(f"no run {handle!r} in the event log")
    if end is not None:
        raise ExecutableError(f"run {handle!r} has ended")
    if start.get("target") != target:
        raise ExecutableError(
            f"run {handle!r} belongs to executable {start.get('target')!r}, not {target!r}"
        )
    ref = start.get("record_ref")
    if not isinstance(ref, str):
        raise ExecutableError(
            f"run {handle!r} was logged at privacy level shape: its log holds no continuation"
        )
    return start, log.get_json(ref)


# The logged body decides whether a run continues (it must rebuild to the logged instance identity); only an explicit leg closes a run, never `load` or a broadcast.
async def taken(
    executable: GraphExecutable, log: EventLog, handle: str, *, close: bool = True
) -> FsmInstance | RunResult:
    """The instance of the OPEN run *handle*, rebuilt from its ``run/start``.

    When the logged body does not rebuild under *executable* to the logged instance
    identity the result is ``failed/run_lost``, and with *close* the run is closed first
    (the ``Runner`` take-backs pass ``close=False``).
    """
    start, record = await aoffload(open_run, log, handle, executable.id)
    logged = Identity(
        template_identity=start.get("template_identity"),
        instance_identity=start.get("instance_identity"),
    )
    instance = None
    with suppress(InstantiationError):  # the identity check included
        instance = executable.rebuild(record, logged.instance_identity or "")
    if instance is None:  # it can never continue under this executable
        if close:
            await aoffload(close_lost, log, handle, executable.id, logged)
        return RunResult(
            status=Status.FAILED,
            reason=Reason.RUN_LOST,
            detail={"kind": executable.kind},
            identity=logged,
        )
    return instance


class RunHeldError(ExecutableError):
    """Another caller holds the run (a leg or take-back of this ``Runner``, or another process
    that holds its event log lock): retry after it."""


def held(handle: str) -> RunHeldError:
    """The refusal of a run another caller holds (``RunHeldError``)."""
    return RunHeldError(f"run {handle!r} is held by another caller: retry after it")


def close_lost(log: EventLog, handle: str, target: str, logged: Identity) -> None:
    """Close the open run *handle*, which no API holds, as ``failed/run_lost``.
    ``RunHeldError`` when its writer lock is held, ``ExecutableError`` when it has
    ended: nothing is written."""
    try:
        closed = close_run(
            log,
            handle,
            target=target,
            status=Status.FAILED.value,
            reason=Reason.RUN_LOST.value,
            template_identity=logged.template_identity,
            instance_identity=logged.instance_identity,
        )
    except LogLockedError as error:
        raise held(handle) from error
    if not closed:
        raise ExecutableError(f"run {handle!r} has ended")


def has_ended(log: EventLog | None, handle: str) -> bool:
    """True when *log* holds a ``run/end`` of *handle*."""
    return log is not None and run_marks(log.read(handle))[1] is not None


#: The members of a run context a leg's API never reads (``_cancel_view``).
_UNSEEN = (
    "llm_interface",
    "llm_factory",
    "event_log",
    "registry",
    "tools",
    "budget",
    "max_steps",
    "max_seconds",
)


def _keeps(is_held: bool, api: API | None) -> bool:
    """True when a held run leaves its stop or suspension open: its log stores values."""
    log = api.event_log if api is not None else None
    return is_held and log is not None and log.stores_values


# A leg's API gets only the cancel token of its context (and the ledger as `run_ledger`, to count child runs), never the whole context; a take-back gets no view.
def _cancel_view(context: RunContext, is_held: bool = False) -> RunContext:
    """*context* with its token only: no model, log, targets, tools, step ledger or
    limit. The ledger is carried as ``run_ledger`` (child runs only); *is_held* adds
    ``held``."""
    unseen: dict[str, Any] = dict.fromkeys(_UNSEEN)
    view = replace(context, **unseen)
    object.__setattr__(view, "run_ledger", context.budget)
    if is_held:  # frozen: the one write, never a public field
        object.__setattr__(view, "held", True)
    return view


def _before_step(
    context: RunContext,
    hook: Callable[[str, int], None] | None,
    conversation_id: str,
) -> Callable[[int], None]:
    """The ``before_step`` of a run: ``context.step_hook()``, then the host's *hook*, so
    a cancel or a spent ledger outranks the hook."""
    check = context.step_hook()
    if hook is None:
        return check

    def before(step: int) -> None:
        check(step)
        hook(conversation_id, step)

    return before


async def _send(api: API, conversation_id: str, message: str) -> str | None:
    """The one user message of a resumed leg (source ``user``), or nothing for a
    conversation whose body has already ended."""
    if api.has_conversation_ended(conversation_id):
        logger.warning(
            f"executable run: {conversation_id} has already ended, the message is not sent"
        )
        return None
    with message_source(MessageSource.USER):
        return await api.aconverse(message, conversation_id)


def _release(
    api: API | None, conversation_id: str | None, *, detach: bool = False
) -> None:
    """End the run's conversation once (or *detach* it) and close its API; never raises.

    Called from a ``finally``: a cleanup error is logged, never replaces the outcome. A
    failed detach leaves the conversation to ``close``; the log keeps the continuation.
    """
    if api is None:
        return
    try:
        if conversation_id is not None:
            if detach:
                api.detach(conversation_id)
            else:
                api.end_conversation(conversation_id)
    except Exception as error:
        logger.warning(
            f"executable run: {'detaching' if detach else 'ending'} conversation "
            f"{conversation_id} failed: {error!s}"
        )
    try:
        api.close()
    except Exception as error:
        logger.warning(f"executable run: closing the API failed: {error!s}")
