"""``GraphExecutable``: adapter of the ``fsm``, ``strategy`` and ``procedure`` kinds.

All three run an ``FSMDefinition`` the same way: each run owns its own ``API`` and
conversation tree, drives the body with the message-free step loop and reports a
``RunResult`` whose identity carries both digests. ``FsmInstance.arun`` is the one body.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from typing import Any, Protocol

from fsm_llm.aio import aoffload, run_sync
from fsm_llm.core.codes import Lifecycle, MessageSource, Reason, Status
from fsm_llm.core.definitions import FSMDefinition, FSMError
from fsm_llm.core.definitions.executable import (
    Capability,
    Contract,
    ExecutableEnvelope,
    ExecutableError,
    Requires,
    adapter_label,
)
from fsm_llm.core.definitions.executable_instance import (
    identity_of,
    instantiate_envelope,
    rebuild_instance,
    render_inputs,
)
from fsm_llm.core.definitions.fsm import definition_digest
from fsm_llm.core.results import RunResult
from fsm_llm.engine.api import API
from fsm_llm.engine.api.events import arecord_run_start, start_event_scope
from fsm_llm.engine.api.suspension import run_suspension
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.kinds.call_inputs import InputSide, filter_caller_inputs
from fsm_llm.engine.kinds.primitives import (
    check_approver,
    check_tools,
    with_private_tools,
)
from fsm_llm.runtime import LogLockedError

from .code_backed import STOP_ERRORS, stop_of
from .protocol import DEFAULT_EXECUTABLE_MAX_STEPS, check_input_keys
from .run_outcome import (
    WAITS_FOR_USER,
    RunOutcomeMixin,
    _before_step,
    _cancel_view,
    _keeps,
    _release,
    _send,
    has_ended,
    held,
    record_end,
    record_mark,
    run_log_of,
    site_fields,
    taken,
    wear,
)

__all__ = [
    "FsmInstance",
    "GraphExecutable",
    "fsm_adapter",
    "procedure_adapter",
    "strategy_adapter",
]

#: ``setup(api)``: what a host does with the run's ``API`` before the greeting; it may return the
#: hook ``(conversation_id, step) -> None`` that runs before each step.
SetupSeam = Callable[[API], Callable[[str, int], None] | None]
#: ``finish(result, data)``: the host's verdict on a run that reached its end.
FinishSeam = Callable[[RunResult, Mapping[str, Any]], RunResult]
#: ``on_start(api, handle)``: what the ``Runner`` does with a spawned run's ``API`` once its
#: ``run/start`` is written and before its first step (an awaitable).
StartedSeam = Callable[[API, str], Awaitable[None]]


class _RunLost(Exception):
    """A leg took its run back and the log's definition is not the rebuilt one."""

    def __init__(self, handle: str) -> None:
        super().__init__(handle)
        self.handle = handle


class PinSink(Protocol):
    """What an executable pins itself on for the length of a run (the registry)."""

    def pin(self, executable: Any) -> None: ...

    def unpin(self, executable: Any) -> None: ...


class GraphExecutable:
    """A template: an envelope with a graph body, served by id.

    ``tools`` are the PRIVATE primitives of the executable: what a ``call`` state of the
    body applies and nobody else is offered. ``approver`` decides its flagged tools and
    ``roles`` is the ``RoleCatalog`` behind its role names. All three are host authority
    bound by code: never read from the document, never a field of ``RunContext``.
    ``pins`` is anything with ``pin`` and ``unpin`` (the registry passes itself).
    """

    def __init__(
        self,
        envelope: ExecutableEnvelope,
        *,
        tools: Any = None,
        pins: PinSink | None = None,
        approver: Any = None,
        roles: Any = None,
    ) -> None:
        self.envelope = envelope
        self.tools = check_tools(tools)
        self.pins = pins
        self.approver = check_approver(approver)
        self.roles = roles
        self.template_identity: str = identity_of(envelope).template_identity or ""

    @property
    def id(self) -> str:
        return self.envelope.id

    @property
    def kind(self) -> str:
        return adapter_label(self.envelope) or ""

    @property
    def version(self) -> str:
        return self.envelope.version

    @property
    def contract(self) -> Contract:
        return self.envelope.contract

    @property
    def requires(self) -> Requires:
        return self.envelope.requires

    @property
    def capabilities(self) -> Sequence[Capability]:
        return self.envelope.capabilities

    @property
    def lifecycle(self) -> Lifecycle:
        return self.envelope.lifecycle

    def instantiate(
        self,
        options: Mapping[str, Any] | None = None,
        variables: Mapping[str, str] | None = None,
    ) -> FsmInstance:
        """A runnable instance with *variables* filled (``InstantiationError`` for a bad
        variable, any option, or a body that does not load)."""
        definition, record = instantiate_envelope(
            self.envelope, options=options, variables=variables
        )
        return FsmInstance(self, definition, record, definition_digest(definition))

    def rebuild(
        self, record: Mapping[str, Any], expected_instance_identity: str
    ) -> FsmInstance:
        """The instance of a logged *record* (its digest must equal the logged one)."""
        definition = rebuild_instance(self.envelope, record, expected_instance_identity)
        return FsmInstance(
            self,
            definition,
            {
                "options": dict(record.get("options") or {}),
                "variables": dict(record.get("variables") or {}),
            },
            expected_instance_identity,
        )

    def run(
        self, inputs: Mapping[str, Any], *, context: RunContext | None = None
    ) -> RunResult:
        """The default instance's run, driven with no event loop."""
        return run_sync(self.arun(inputs, context=context))

    async def arun(
        self, inputs: Mapping[str, Any], *, context: RunContext | None = None
    ) -> RunResult:
        """Run the default instance (no variables filled). The run is resumable when the
        context holds an event log and names no parent (``FsmInstance.arun``)."""
        # Only a top-level run keeps a continuation; never make a child run resumable (no caller could resume it).
        resumable = (
            context is not None
            and context.event_log is not None
            and context.parent is None
        )
        return await self.instantiate().arun(
            inputs, context=context, resumable=resumable
        )

    def resume(
        self,
        handle: str,
        *,
        context: RunContext | None = None,
        message: str | None = None,
    ) -> RunResult:
        """The sync name of ``aresume``, driven with no event loop."""
        return run_sync(self.aresume(handle, context=context, message=message))

    # A leg changes its run in the log only once it holds the writer lock; before that a refusal or a stop writes nothing, except a changed body, which `close_lost` ends.
    async def aresume(
        self,
        handle: str,
        *,
        context: RunContext | None = None,
        message: str | None = None,
    ) -> RunResult:
        """Continue the OPEN run *handle* from the event log of *context*.

        ``ExecutableError`` for no log, no such run, an ended run, another executable's
        run, a ``shape`` run or a lock another leg holds. A changed body (the rebuilt
        instance identity, never the template's) is ``failed/run_lost`` and closes the
        run. *message* is one user turn before the loop.
        """
        context = RunContext() if context is None else context
        if message is not None and not isinstance(message, str):
            raise TypeError(
                f"message must be a str or None, got {type(message).__name__}"
            )
        with run_log_of(context) as log:
            instance = await taken(self, log, handle)
        if isinstance(instance, RunResult):  # lost: it can never continue here
            return instance
        return await instance._resume(context, handle, message)


@dataclass(frozen=True, eq=False)
class FsmInstance(RunOutcomeMixin):
    """One instantiated body: the definition, its record and its digest. Never retained."""

    executable: GraphExecutable
    definition: FSMDefinition
    record: Mapping[str, Any]
    instance_identity: str

    def run(
        self,
        inputs: Mapping[str, Any],
        *,
        context: RunContext | None = None,
        seed: Mapping[str, Any] | None = None,
        setup: SetupSeam | None = None,
        finish: FinishSeam | None = None,
        seconds_exempt_states: Collection[str] = (),
        resumable: bool = False,
        handle: str | None = None,
        on_start: StartedSeam | None = None,
    ) -> RunResult:
        """The sync name of ``arun``, driven with no event loop."""
        return run_sync(
            self.arun(
                inputs,
                context=context,
                seed=seed,
                setup=setup,
                finish=finish,
                seconds_exempt_states=seconds_exempt_states,
                resumable=resumable,
                handle=handle,
                on_start=on_start,
            )
        )

    async def arun(
        self,
        inputs: Mapping[str, Any],
        *,
        context: RunContext | None = None,
        seed: Mapping[str, Any] | None = None,
        setup: SetupSeam | None = None,
        finish: FinishSeam | None = None,
        seconds_exempt_states: Collection[str] = (),
        resumable: bool = False,
        handle: str | None = None,
        on_start: StartedSeam | None = None,
    ) -> RunResult:
        """Run the body once: the one body of every graph run.

        An undeclared or internal-prefixed input is a ``ValueError`` and a declared
        input that is missing or was filtered out returns ``failed/inputs_missing``,
        both before any model call. The result is ``ok``, the ``result`` the terminal
        state declares, ``failed/return_keys_missing`` or a stop: ``aborted`` with
        ``budget_spent``, ``cancelled`` or ``needs_user_input`` (the body stood still),
        ``failed`` with a provider reason. Anything else propagates. ``handle`` is the
        conversation id.

        *resumable* (``ValueError`` without an event log) writes ``run/start`` and holds
        the run in its log: on a log that stores values a suspension (``running``) or a
        stop (``aborted/<reason>``) is detached and left open for ``resume``; every
        other way out writes ``run/end``. *handle* and *on_start* are for the
        ``Runner``'s spawn only: the id the conversation takes, and an awaitable called
        between ``run/start`` and the first step.

        Host seams, none able to write a grant, a ``call`` record or an input: *seed* is
        context keys merged UNDER the inputs; ``setup(api)`` runs before the greeting
        and may return a sync ``hook(conversation_id, step)`` run before each step;
        ``finish(result, data)`` returns the verdict of a run that reached its end,
        never of a stop.
        """
        context = RunContext() if context is None else context
        if resumable and context.event_log is None:
            raise ValueError(
                "a resumable run keeps its continuation in an event log: give the run "
                "context one (RunContext(event_log=...))"
            )
        if (handle is not None or on_start is not None) and not resumable:
            raise ValueError("handle and on_start belong to a resumable run")
        initial = self._open_inputs(inputs, seed)
        if isinstance(initial, RunResult):
            return initial

        async def begin(api: API) -> tuple[str, str | None]:
            if handle is None:
                return await api.astart_conversation(initial)
            # the greeting of a GIVEN id is logged as a minted one is: the scope of frame 0
            wear(api, handle, context)
            with start_event_scope(api, handle):
                return await api.astart_conversation(initial, _conversation_id=handle)

        return await self._drive(
            context,
            begin,
            setup=setup,
            finish=finish,
            seconds_exempt_states=seconds_exempt_states,
            resumable=resumable,
            on_start=on_start,
        )

    async def _resume(
        self, context: RunContext, handle: str, message: str | None
    ) -> RunResult:
        """One leg of the open run *handle*: take it back with ``API.resume``, read the
        log again under its lock, check the folded ``fsm_id``, then drive it."""

        async def take_back(api: API) -> tuple[str, str | None]:
            wear(api, handle, context)
            try:
                _, state = await aoffload(api.resume, handle)
            except LogLockedError as error:
                raise held(handle) from error
            if await aoffload(has_ended, api.event_log, handle):
                with suppress(
                    FSMError
                ):  # given back untouched; `close` ends it otherwise
                    api.detach(handle)
                raise ExecutableError(f"run {handle!r} has ended")
            if state.fsm_id != api.fsm_id:
                raise _RunLost(handle)
            return handle, None

        return await self._drive(
            context, take_back, resumable=True, resumed=True, message=message
        )

    def _open_inputs(
        self, inputs: Mapping[str, Any], seed: Mapping[str, Any] | None
    ) -> dict[str, Any] | RunResult:
        """The context a new run starts with, or ``failed/inputs_missing``."""
        owner = self.executable
        inputs = render_inputs(owner.contract, inputs)
        check_input_keys(owner.id, inputs, owner.contract.inputs)
        if seed is not None and not isinstance(seed, Mapping):
            raise TypeError(f"seed must be a mapping, got {type(seed).__name__}")
        # before the missing check: a dropped input is missing, never silently absent
        inputs = filter_caller_inputs(
            inputs,
            side=InputSide.FRAME,
            source=f"FSM '{self.definition.name}'",
            definition=self.definition,
            declared_inputs=owner.contract.inputs,
        )
        # The three seams (`seed`, `setup`, `finish`) widen this one body; never add a fourth, never call `finish` for a stopped run, and a seed never satisfies an input.
        seeded = (
            filter_caller_inputs(
                seed,
                side=InputSide.IN_PROCESS,
                source=f"FSM '{self.definition.name}' seed",
            )
            if seed is not None
            else {}
        )
        missing = [key for key in owner.contract.inputs if key not in inputs]
        if missing:
            return RunResult(
                status=Status.FAILED,
                reason=Reason.INPUTS_MISSING,
                detail={"kind": owner.kind, "missing": missing},
                identity=self._identity(),
            )
        return {**seeded, **inputs}

    def _open_api(
        self, context: RunContext, *, watch: bool = False, is_held: bool = False
    ) -> API:
        """The run's own ``API``, built from *context*. *watch* hands it the cancel
        token alone; *is_held* marks a leg of a resumable run."""
        owner = self.executable
        return API.from_definition(
            self.definition,
            llm_interface=context.resolve_llm(),
            event_log=context.event_log,
            targets=context.registry,
            tools=with_private_tools(owner.tools, context.registry, context.tools),
            approver=owner.approver,
            roles=owner.roles,
            context=_cancel_view(context, is_held) if watch else None,
            **(context.api_settings or {}),
        )

    # The run owns its API and conversation: both are released exactly once in the `finally`; never catch BaseException or CancelledError here or let `_release` raise.
    # The exception: a held run that suspended on a values log is detached in the `finally` and returns `running`; never write `run/end` for it or await in the `finally`.
    # A stop of a held run (the token, a leg budget, a provider failure) stops the leg, not the run: detached as `aborted/<reason>`, never `run/end` and never `failed`.
    async def _drive(
        self,
        context: RunContext,
        start: Callable[[API], Awaitable[tuple[str, str | None]]],
        *,
        setup: SetupSeam | None = None,
        finish: FinishSeam | None = None,
        seconds_exempt_states: Collection[str] = (),
        resumable: bool = False,
        resumed: bool = False,
        message: str | None = None,
        on_start: StartedSeam | None = None,
    ) -> RunResult:
        """Open the ``API``, *start* the conversation, run the loop, map the outcome.

        ``start(api)`` returns ``(conversation_id, greeting)`` and runs after ``setup``
        and the token and ledger checks. With *resumable* the run is HELD once its
        ``run/start`` is written; a *resumed* leg took an open run back.
        """
        owner = self.executable
        identity = self._identity()
        if owner.pins is not None:
            owner.pins.pin(owner)
        api: API | None = None
        conversation_id: str | None = None
        outcome: RunResult | None = None
        is_held = detach = False  # in its log; kept there (suspended or stopped)
        try:
            api = self._open_api(context, watch=True, is_held=resumable)
            hook = setup(api) if setup is not None else None
            context.cancel.raise_if_cancelled()
            # a spent shared ledger refuses the run before the greeting
            if spent := context.ledger_detail():
                outcome = self._stopped(
                    Status.ABORTED, Reason.BUDGET_SPENT, None, identity, **spent
                )
                return outcome
            conversation_id, greeting = await start(api)
            if resumable and not resumed:
                # who asked: a parent run, else the host (never the message-source scope, whose
                # one reader is the turn writer)
                source = MessageSource.RUN if context.parent else MessageSource.USER
                await arecord_run_start(
                    api,
                    conversation_id,
                    record=self.record,
                    target=owner.id,
                    template_identity=identity.template_identity,
                    instance_identity=identity.instance_identity,
                    source=source.value,
                    parent=context.parent,
                    **({"depth": context.depth} if context.depth else {}),
                    **site_fields(context),
                )
            is_held = resumable
            if on_start is not None:
                await on_start(api, conversation_id)
            if message is not None:
                greeting = await _send(api, conversation_id, message)
            results = await api.arun_until_terminal(
                conversation_id,
                max_steps=context.max_steps or DEFAULT_EXECUTABLE_MAX_STEPS,
                max_seconds=context.max_seconds,
                before_step=_before_step(context, hook, conversation_id),
                seconds_exempt_states=seconds_exempt_states,
            )
            keep = _keeps(is_held, api)
            outcome = self._outcome(
                api,
                conversation_id,
                results,
                greeting,
                context,
                identity,
                finish,
                keep=keep,
            )
            # the loop suspended and no stop outranked it (`_outcome` raised then)
            detach = keep and run_suspension(api, conversation_id, results) is not None
            return outcome
        except STOP_ERRORS as error:
            status, reason, facts = stop_of(error, context)
            # a prompt over the cap is refused again by every leg: it ENDS the run
            detach = _keeps(is_held, api) and reason is not Reason.PROMPT_TOO_LARGE
            outcome = self._stopped(
                Status.ABORTED if detach else status,
                reason,
                conversation_id,
                identity,
                **facts,
            )
            return outcome
        except _RunLost as lost:  # taken back, so held: closed with its run/end below
            conversation_id, is_held = lost.handle, True
            outcome = self._stopped(Status.FAILED, Reason.RUN_LOST, None, identity)
            return outcome
        finally:
            if detach and context.parent and api is not None and conversation_id:
                if outcome is not None and outcome.reason is Reason.NEEDS_USER_INPUT:
                    # a `Runner.load` reads it: a child that waits for its user gets no leg
                    record_mark(api, conversation_id, WAITS_FOR_USER)
            if is_held and not detach:
                record_end(
                    api,
                    conversation_id,
                    owner.id,
                    identity,
                    outcome,
                    with_outputs=context.parent is not None,
                )
            _release(api, conversation_id, detach=detach)
            if owner.pins is not None:
                owner.pins.unpin(owner)


def fsm_adapter(envelope: ExecutableEnvelope, **options: Any) -> GraphExecutable:
    """The ``executable_kinds`` factory of the ``fsm`` kind."""
    return GraphExecutable(envelope, **options)


def strategy_adapter(envelope: ExecutableEnvelope, **options: Any) -> GraphExecutable:
    """The ``executable_kinds`` factory of the ``strategy`` kind."""
    return GraphExecutable(envelope, **options)


def procedure_adapter(envelope: ExecutableEnvelope, **options: Any) -> GraphExecutable:
    """The ``executable_kinds`` factory of the ``procedure`` kind."""
    return GraphExecutable(envelope, **options)
