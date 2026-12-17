"""How a run of an FSM body becomes its ``RunResult`` (``RunOutcomeMixin`` of ``FsmInstance``),
and the run's record in its event log (the module functions below).

The mixin is a pure move out of ``adapters.py`` (plan 9ee64bbc step 7, D-023: the module would
otherwise pass the size headroom when step 7 adds the resumable run). ``FsmInstance`` inherits
the four methods; their contracts are in their docstrings and in the docstring of ``adapters``.

- ``_outcome(api, conversation_id, results, greeting, context, identity, finish, *, keep=False)``:
  the result of a run whose step loop returned (a suspension, an ended run, the host's ``finish``
  verdict); with *keep* a suspension is ``running`` with its handle (``_drive`` detaches it).
- ``_identity()``: both digests of a run of this instance.
- ``_stopped(status, reason, handle, identity, **detail)``: the result of a stop.
- ``_finished(data, *, answer, steps, final_state, handle, identity, terminal=None, strict=True)``:
  the result of a run that ended (the declared outputs, the strategy answer, a terminal result;
  a terminal that declares a failure is the status of the run, ahead of an absent declared
  output, and with no reason of its own it takes that of the last failed call record).

The run's record (plan 9ee64bbc step 7, D-024, D-026; callers: ``adapters``, and the ``Runner``):

- ``record_end(api, conversation_id, target, identity, outcome)``: the ``run/end`` of a held run
  that ends (inline, best effort; with no outcome the error in flight decides:
  ``aborted/cancelled`` for a cancel or an interrupt, ``failed`` with no reason otherwise).
- ``run_log_of(context)``: a context manager over the event log of *context* (its own
  ``EventLog``, or a fresh reader of its path closed on exit); ``ExecutableError`` with none.
- ``open_run(log, handle, target) -> (run_start, record)``: the ``run/start`` of the OPEN run
  *handle* of executable *target* and its instantiation record. ``ExecutableError`` for no run, a
  run that ended, another executable's run or a run logged at level ``shape`` (no record).
- ``taken(executable, log, handle, *, close=True) -> FsmInstance | RunResult``: the instance of the
  open run, rebuilt from its ``run/start`` (``open_run``'s refusals raise); when the logged body
  does not rebuild under *executable* to the logged instance identity (the identity of the body
  decides, never the template's: D-038) the run can never continue under it and the result is
  ``failed/run_lost``, after ``close_lost`` closed it when *close* (``aresume``; the ``Runner``
  take-backs ask ``close=False``: they read or deliver, a restart after a deploy closes nothing).
- ``close_lost(log, handle, target, logged)``: closes an open run no API holds as
  ``failed/run_lost`` (``close_run``); ``held(handle)`` (a ``RunHeldError``: the writer lock of
  the run is held by another leg or process) or "has ended" as ``ExecutableError``; nothing
  written then.
- ``has_ended(log, handle) -> bool``: the log holds a ``run/end`` for *handle*.
- The marks of a SPAWNED run (plan b437dce8 step 20; a ``decision`` event at the run's top frame,
  so the stack fold does not move): ``record_mark(api, handle, kind)`` appends one (best effort,
  one WARNING), ``WAITS_FOR_USER`` by a leg that stops to wait for a user message and
  ``SPAWN_ABANDONED`` by a child whose spawner was already told it did not start. The readers take
  the events of the run: ``waits_for_user(events)`` (the mark, and no ``turn/start`` after it) and
  ``was_abandoned(events)``.

The seams of a leg (a pure move out of ``adapters.py``, D-046: it was at the size headroom; each
contract is in its docstring): ``_before_step``, ``_send``, ``_release``, ``_keeps`` and
``_cancel_view``.

A run its spawner reads off a site (``runner_sites.py``) carries it on its context: ``wear(api,
handle, context)`` installs the ambient role of such a context on the run's ``API`` before its
conversation exists, and ``site_fields(context)`` is what its ``run/start`` adds.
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
    """Append the ``decision`` *kind* to the log of the held run *handle*, at its top frame.

    Contract: best effort (a failure is one WARNING and never raises an ``Exception``); a no-op
    with the log off. At the top frame, so the depth-indexed stack fold reads no pop into it."""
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
    """Give the root conversation *handle* of *api* the ambient role *context* carries, if any.
    Before the conversation starts or is taken back: its greeting and its frames read it."""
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
    """True when the last leg of the run of *events* stopped to wait for a user message."""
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
    """The result mapping of ``FsmInstance`` (see the module docstring)."""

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
        """The result of a run whose step loop returned (the values: the module docstring).

        Contract: called inside the ``try`` of ``_drive`` with the conversation live. A dwell
        stop is mapped after ``context.raise_if_stopped()`` (a set token or a spent ledger raises
        to the stop arms): ``running`` with the conversation as handle when *keep* (the run keeps
        its continuation in its event log: ``_drive`` detaches it), else ``aborted``; an ended run
        is ``_finished`` and, with *finish*, the host's verdict (``TypeError`` when it is no
        ``RunResult``).
        """
        # DECISION plan-2026-12-11T071623-9ee64bbc/D-020
        # A run the loop stopped without ending (its dwell rule, or a record its top waits on:
        # `_suspension`, which also reads a loop that returned `()`) is `aborted/<reason>` with
        # `detail["suspended"]`, ended once in `finally` as D-059 says. Do NOT map it before
        # `raise_if_stopped` (the loop cannot see the token and ledger carried in
        # `before_step`: a cancel or a spent ledger must still win), do NOT give it a handle
        # (the conversation is ended, nothing can resume it: D-004) or an answer, and do NOT
        # call `finish` for it (a stop is no verdict). The one exception is a run that keeps
        # its continuation (`keep`: resumable, on a log that stores values): `running` with its
        # handle, detached by `_drive` (D-024), still no answer and no `finish`.
        suspended = self._suspension(api, conversation_id, results)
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

    @staticmethod
    def _suspension(
        api: API, conversation_id: str, results: Sequence[AdvanceResult]
    ) -> Reason | None:
        """Why a returned loop stopped without ending: the stamp of its last step, else the record
        its top waits on (``API.get_suspension``: a loop that returned ``()`` because the run
        already waited, or after a step that ended a frame); ``None`` for an ended run."""
        stamp = results[-1].suspended if results else None
        return stamp if stamp is not None else api.get_suspension(conversation_id)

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
    """Write the ``run/end`` of a held run that ends here (inline, best effort: never raises).

    Contract: called from the ``finally`` of ``FsmInstance._drive`` only, before the
    conversation is ended. The status and reason are the outcome's; with none, the error in
    flight decides (``aborted/cancelled`` for a cancel or an interrupt, else ``failed``).
    *with_outputs* (a run another run spawned, plan b437dce8 step 11) adds ``outputs_ref``: the
    declared outputs of the outcome as ONE blob through the log's own filters (internal-prefixed
    keys dropped, secret-looking values redacted), so the host can hand them to the spawner
    after a restart; a blob that cannot be written is one WARNING and the line goes without it.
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
    """The event log of *context* to read a run from (see the module docstring)."""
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
    """The ``run/start`` of an OPEN run and its record (see the module docstring)."""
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


# DECISION plan-2026-12-11T071623-9ee64bbc/D-038
# The BODY that was logged decides whether a run continues: it must rebuild, under the executable
# served now, to the logged instance identity (a document edited around an unchanged body goes on).
# Only an explicit leg closes a run that cannot continue; a take-back that reads or delivers (the
# Runner's `notify`, `publish` and `load`) never writes `run/end`. Do NOT compare the template
# identity here, and do NOT close a run from `load` or a broadcast (a deploy would destroy the runs).
async def taken(
    executable: GraphExecutable, log: EventLog, handle: str, *, close: bool = True
) -> FsmInstance | RunResult:
    """The instance of the OPEN run *handle*, or its ``failed/run_lost`` (the module docstring)."""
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
    """Close the open run *handle* as ``failed/run_lost`` (see the module docstring)."""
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


# DECISION plan-2026-12-11T071623-9ee64bbc/D-040
# A leg's API reads the cancel token of its context and nothing else of it (a whole `context=`
# would charge the ledger beside `before_step`): the approval gate and the run loop's probe then see
# a cancel, so it outranks the approver's yes (D-033). Do NOT pass the whole context, and do NOT give
# the view to a take-back that only reads or delivers (the `Runner`: a cancel there would end a wait).
# The ledger rides as `run_ledger`, a name only `call_push` reads, to count a pushed child run
# (`max_runs`): never a step.
# The view of a HELD leg also says so, and the token then finalizes no record (`holds_run`, D-049).
def _cancel_view(context: RunContext, is_held: bool = False) -> RunContext:
    """*context* with its token only: no model, log, targets, tools, step ledger or limit. Its ledger
    is carried as ``run_ledger`` (child runs only, read by ``engine.api.call_push``); with *is_held*
    (a leg of a resumable run) it also carries ``held``, read by name by ``holds_run``."""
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
    """The ``before_step`` of a run: the hook of the context alone, or that hook and then *hook*.

    Contract: *hook* (a host's, from ``setup``) runs only after the cancel check and the ledger
    charge of ``context.step_hook()`` passed, so a cancel or a spent ledger outranks it. Raises
    what either raises.
    """
    check = context.step_hook()
    if hook is None:
        return check

    def before(step: int) -> None:
        check(step)
        hook(conversation_id, step)

    return before


async def _send(api: API, conversation_id: str, message: str) -> str | None:
    """The one user message of a resumed leg: a turn with source ``user`` (D-026), or nothing
    for a conversation whose body has already ended (a run killed before its ``run/end``)."""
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
    """End the run's conversation once (or *detach* it) and close its API; a failure here is
    logged, never raised.

    Contract: called from the ``finally`` of ``FsmInstance.arun`` only, so an error in cleanup
    must not replace the outcome (a result, or the exception in flight, a cancel included). A
    detach that fails leaves the conversation to ``close``, which ends it in memory only: the log
    still holds the continuation (no ``run/end`` was written).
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
