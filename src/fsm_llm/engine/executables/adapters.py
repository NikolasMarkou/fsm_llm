"""``GraphExecutable``: one adapter for the ``fsm``, ``strategy`` and ``procedure`` kinds.

All three kinds run an ``FSMDefinition`` the same way: the adapter owns its own ``API`` and
conversation tree, drives the body with the message-free step loop and reports a ``RunResult``
whose identity carries both digests.

Interface contract:

- ``GraphExecutable(envelope, *, tools=None, pins=None, approver=None, roles=None)``: ``envelope`` is a parsed
  ``ExecutableEnvelope`` with a graph body; ``tools`` are the PRIVATE primitives of the
  executable (a ``ToolRegistry``, checked by ``check_tools``): what a ``call`` state of the body
  applies and nobody else is offered. Code binds them where it builds the executable, never a
  document; each run serves them beside the tools of its context (``with_private_tools``: a name
  on both sides raises ``NameCollisionError`` out of the run). ``approver`` is the host's ``HumanInTheLoop`` (or an
  object shaped like one, ``check_approver``) that decides the flagged tools a ``call`` state of the
  body applies in place: it is host authority bound to the EXECUTABLE, never a field of
  ``RunContext`` (a context carries no approver and no grant) and never read from the document, and
  it is handed to the run's ``API(approver=)`` as is; ``roles`` is the host's ``RoleCatalog`` (the
  connections, tools and approvals behind the role names of the body), host authority bound to the
  EXECUTABLE exactly as ``approver`` is, handed to ``API(roles=)`` as is (``None`` changes nothing);
  ``pins`` is anything with ``pin(executable)``
  and ``unpin(executable)`` (the registry passes itself; used alone nothing is pinned). Header
  fields are read through (``id``, ``kind``, ``version``, ``contract``, ``requires``,
  ``capabilities``, ``lifecycle``); ``template_identity`` is computed once.
- ``instantiate(options=None, variables=None) -> FsmInstance``: core ``instantiate_envelope``
  (``InstantiationError`` for a missing, undeclared or non-text variable, any option, or a
  body that does not load); the instance holds the definition and the instantiation record and
  is never kept by the executable. ``rebuild(record, expected_instance_identity)`` re-instantiates
  from a logged record and raises ``InstanceIdentityMismatchError`` when the digest differs.
  ``run(inputs, *, context=None)`` and ``arun`` instantiate with no variables, then run; the run
  is RESUMABLE when the context holds an event log (``resumable=True`` below).
- ``FsmInstance.arun(inputs, *, context=None, seed=None, setup=None, finish=None,
  seconds_exempt_states=(), resumable=False)`` is the one body (``seconds_exempt_states`` is a
  run-loop argument, not an ``API`` setting: plan f2de25c6 D-050); ``FsmInstance.run`` is
  ``run_sync`` over it. ``context`` defaults to a bare ``RunContext()``. Before any model call:
  ``contract.input_templates`` are rendered from the arguments, then an input key the contract
  does not declare, or one with an internal prefix, is a ``ValueError``. The body is not handed a
  secret-named input, nor one under a result key of the body (``filter_caller_inputs``, one
  WARNING); a declared input that is also a declared output or a handler-only key passes through.
  A declared input that is missing or was dropped returns ``failed/inputs_missing``. Then the run
  takes the interface of the context (or the API's own model resolution), its event log, the
  budget (``max_steps`` defaults to ``DEFAULT_EXECUTABLE_MAX_STEPS``) and passes
  ``context.step_hook()`` as ``before_step``: the cancel token is checked, then
  ``context.budget`` charged, before every step (a ledger already spent refuses the run before
  the greeting, ``aborted/budget_spent``; a spent ledger adds ``detail["shared_budget"]``). The
  run's own ``API`` is given ``targets=context.registry``, so a body holding a ``call`` state
  resolves its target like a bare ``API(targets=)`` does (and, with no registry in the context,
  is refused with ``MissingExecutorError`` when the run starts). Results: ``ok``;
  ``aborted/budget_spent`` (``RunBudgetExceededError``); ``aborted/cancelled`` (the token);
  ``aborted/needs_user_input`` (the run loop's dwell rule stopped a body that stood still for
  ``DEFAULT_DWELL_STEPS`` steps: it waits for a user message no run will send; ``detail`` holds
  ``suspended: True`` and ``steps_done``, there is no ``answer`` and no ``handle``, and a set
  token or a spent ledger read after that return, ``RunContext.raise_if_stopped``, still gives
  ``cancelled`` or ``budget_spent``), or for a resumable run on a log that stores values
  ``running/needs_user_input`` with the same ``detail`` and the conversation as ``handle``
  (detached, below); ``failed/provider_error`` (``LLMResponseError``) or
  ``failed/prompt_too_large`` (``PromptTooLargeError``); ``failed/return_keys_missing`` (a
  declared output absent at the terminal state). When the last step ended in a terminal state
  that declares a ``result`` (``State.result``), the run reports that ``status`` and ``reason``
  instead of ``ok`` (the declared outputs and the answer are kept). Anything else propagates and
  an ``asyncio.CancelledError`` is never caught: the engine rolls the turn back and the
  ``finally`` ends the conversation once. ``handle`` is the conversation id (none for an ended
  suspension).
- ``resumable=True`` (plan 9ee64bbc step 7, D-024; ``ValueError`` when the context has no event
  log, before anything is built): right after the start the run writes ``run/start`` into its
  root log (a checkpoint at frame 0: ``handle``, ``target``, both identities, ``source``
  (``run`` when the context names a ``parent``, else ``user``: the host), ``parent``
  and, at level ``values``, ``record_ref``, the instantiation record; a failed write fails the
  run before its first step). From then on the run is HELD: a suspension on a log that stores
  values is ``running`` and the conversation is DETACHED (``API.detach``: no END handler, no
  ``stack/pop``, the writer released; ``Executable.resume`` continues it), and so is a STOP of the
  run (a set token, a spent budget, a provider failure: ``aborted/<reason>`` with the handle, the
  run left open, D-039); every other way out writes ``run/end`` (``handle``, ``target``,
  ``status``, ``reason``, both identities: the result's, else ``aborted/cancelled`` for a cancel
  or an interrupt in flight and ``failed`` for an error) before the conversation is ended. On a
  ``shape`` log the pair holds names and digests only and a suspension is ended
  (``aborted/<reason>``): such a log holds no state.
- ``handle`` and ``on_start`` (keyword-only, for the ``Runner``'s spawn only, plan b437dce8 step 11;
  need ``resumable``, else ``ValueError``): ``handle`` is the id the run's conversation takes (its
  greeting is logged under it exactly as a minted one is), so a host knows the handle BEFORE the run
  starts; ``on_start(api, handle)`` is an awaitable called right after ``run/start`` was written
  and before the first step (it may ``anotify`` the new run; an error of it ends the run
  ``failed``). A run whose context names a ``parent`` writes ``source: run``, ``parent`` and, when
  it is not 0, the ``depth`` on its ``run/start``, and its ``run/end`` also holds the declared
  outputs as ``outputs_ref`` (a values log), so the host that spawned it can deliver them after a
  restart, and a leg of it that stops to wait for a user message logs that
  (``run_outcome.WAITS_FOR_USER``). Every other run is unchanged, byte for byte.
- ``resume(handle, *, context=None, message=None)`` (``run_sync`` over ``aresume``, the one body;
  D-026) continues the OPEN run *handle* from the event log of *context*. Before it holds the
  run (``API.resume`` takes the writer lock) nothing is written: ``ExecutableError`` for no log,
  no such run, an ended run, another executable's run, a ``shape`` run or a lock another leg
  holds, and ``aborted/cancelled`` or ``aborted/budget_spent`` for a stop of *context* (the run
  stays open). A changed body (the rebuilt instance identity, never the template's) is
  ``failed/run_lost`` with the run closed by its ``run/end``; so is a folded ``fsm_id`` that differs. *message* (a
  ``str``) is one user turn with source ``user`` before the loop, no step; the leg then ends as a
  run does (``running`` again when it stops to wait again).
- Three keyword-only seams of ``arun`` (and of ``run``, its sync name) for a HOST that owns a
  per-run duty the engine must not know (plan f2de25c6 D-003; an agent is the one user, the engine
  imports nothing of ``agents``). Each is optional, ``None`` changes nothing, and none can write a
  grant, the record of a ``call`` state or an input:

  - ``seed`` (a mapping, ``None`` is empty; ``TypeError`` for another type before any model call): host-set
    context keys the contract does not declare, for example internal-prefixed counters. They go
    through the same ``filter_caller_inputs`` as every caller entry, on the ``IN_PROCESS`` side
    (the host's own authority: nothing is refused by name, ``owned`` is the host's business) and are
    merged UNDER the filtered inputs (an input of the same name wins). A seed never satisfies a
    declared input and never makes one missing.
  - ``setup(api) -> hook | None``: called once with the run's own ``API``, after it is built and
    before the greeting, so a host may register handlers on it. A returned ``hook(conversation_id,
    step)`` runs before each step AFTER ``context.step_hook()`` (the cancel check and the shared
    ledger come first, so a cancel or a spent ledger outranks the hook), inline on the loop thread,
    a sync callable. An error of ``setup`` or of the hook propagates as any run error does.
  - ``finish(result, data) -> RunResult``: called once for a run that reached its end (not for
    ``inputs_missing``, a spent budget, a cancel, a suspension or a provider failure, which are
    values of the engine), inside the ``try`` and BEFORE the conversation is ended, with the
    engine's ``RunResult`` and the public context (``API.get_data``); its return value is the
    result of the run (``TypeError`` when it is no ``RunResult``). With ``finish`` given, a
    declared output that was never written does not end ``failed/return_keys_missing``: the
    result handed to ``finish`` holds the declared outputs that exist and the host's verdict
    decides.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from typing import Any, Protocol

from fsm_llm.aio import aoffload, run_sync
from fsm_llm.core.codes import Lifecycle, MessageSource, Reason, Status
from fsm_llm.core.definitions import (
    FSMDefinition,
    FSMError,
    LLMResponseError,
    RunBudgetExceededError,
)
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
from fsm_llm.engine.context import RunCancelledError, RunContext
from fsm_llm.engine.kinds.call_inputs import InputSide, filter_caller_inputs
from fsm_llm.engine.kinds.primitives import (
    check_approver,
    check_tools,
    with_private_tools,
)
from fsm_llm.llm.failures import reason_of_llm_error
from fsm_llm.runtime import LogLockedError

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
    """A leg took its run back and the log's definition is not the rebuilt one (D-026)."""

    def __init__(self, handle: str) -> None:
        super().__init__(handle)
        self.handle = handle


class PinSink(Protocol):
    """What an executable pins itself on for the length of a run (the registry)."""

    def pin(self, executable: Any) -> None: ...

    def unpin(self, executable: Any) -> None: ...


class GraphExecutable:
    """A template: an envelope with an FSM body, served by id. See the module docstring."""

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
        """A runnable instance with *variables* filled (see the module docstring)."""
        definition, record = instantiate_envelope(
            self.envelope, options=options, variables=variables
        )
        return FsmInstance(self, definition, record, definition_digest(definition))

    def rebuild(
        self, record: Mapping[str, Any], expected_instance_identity: str
    ) -> FsmInstance:
        """The instance of a logged *record*; its digest must equal the logged identity."""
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
        """The default instance's run (variables are not filled: see ``instantiate``); it is
        resumable when the context holds an event log and names no parent (``FsmInstance.arun``)."""
        # DECISION plan-2026-12-11T071623-9ee64bbc/D-042
        # Only a TOP-LEVEL run keeps a continuation: a child run (a derived context,
        # `parent` set) has no caller that could resume it, so its suspension is ended and
        # no open run is left in the log. Do NOT make a child resumable (a zombie no one reads).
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

    # DECISION plan-2026-12-11T071623-9ee64bbc/D-026
    # A leg changes its run in the log only once it HOLDS it (`API.resume` took the writer lock).
    # Before that a refusal raises `ExecutableError` and a stop of the leg's own context (a set
    # token, a spent ledger) returns `aborted/...`, both writing nothing: the run stays open. The
    # one exception is a changed BODY (the rebuilt instance identity, D-038): the run can never
    # continue here, so `close_lost` writes its `run/end` under its lock. Do NOT trust the first
    # read alone (a `run/end` found under the lock gives the run back with `detach`), do NOT go
    # on when the folded `fsm_id` is not the rebuilt one (`failed/run_lost`), and do NOT send the
    # message under any source but `user`, take it from a notice or count it as a step.
    async def aresume(
        self,
        handle: str,
        *,
        context: RunContext | None = None,
        message: str | None = None,
    ) -> RunResult:
        """Continue the OPEN run *handle* from its event log (the module docstring)."""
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
        """Run the body once (the one body; see the module docstring).

        ``seconds_exempt_states`` is the run loop's own argument (``API.arun_until_terminal``): a
        round whose state is in it runs past a spent ``max_seconds`` (steps still count). It is no
        ``API`` setting and carries no authority; a state id the body does not have is refused by
        the run loop. ``resumable`` keeps the run's continuation in the event log of *context*
        (``ValueError`` without one, before anything is built): the run pair is written and a
        suspension is detached and ``running`` (the module docstring).

        Pieces: ``_open_inputs``, then ``_drive`` with a start that opens a new conversation (the
        ``API``, the step loop, the stop arms, the one ``finally``), mapping through ``_outcome``.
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
        """One leg of the open run *handle* (caller: ``aresume``): take it back with
        ``API.resume`` after ``_drive``'s pre-start checks, read the log again under its lock,
        check the folded ``fsm_id``, then drive it (D-026)."""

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
        """The context a new run starts with, or its ``failed/inputs_missing`` (no model call).

        Contract: runs before anything is pinned or built; ``ValueError`` for an undeclared or
        internal-prefixed input, ``TypeError`` for a seed that is no mapping; returns a new dict,
        the filtered seed UNDER the filtered inputs.
        """
        owner = self.executable
        inputs = render_inputs(owner.contract, inputs)
        check_input_keys(owner.id, inputs, owner.contract.inputs)
        if seed is not None and not isinstance(seed, Mapping):
            raise TypeError(f"seed must be a mapping, got {type(seed).__name__}")
        # before the missing check: a dropped input is missing, never silently absent (D-005)
        inputs = filter_caller_inputs(
            inputs,
            side=InputSide.FRAME,
            source=f"FSM '{self.definition.name}'",
            definition=self.definition,
            declared_inputs=owner.contract.inputs,
        )
        # DECISION plan-2026-12-09T152531-f2de25c6/D-019
        # The three seams (`seed`, `setup`, `finish`) widen THIS body; nothing forks it. The seed is
        # filtered by the one filter on the host's own side and merged UNDER the inputs, after the
        # `missing` check below reads the filtered inputs alone (a seed never satisfies an input).
        # `finish` runs inside the `try` and before `_release`. Do NOT add a fourth seam, do NOT
        # give the seed `owned` names the engine does not know (an agent filters its caller's keys
        # itself), do NOT call `finish` for a stopped run, do NOT make `setup` a post-start hook.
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
        """The run's own ``API`` from *context* and the executable (no conversation, no model call).

        Contract: one ``context.resolve_llm()`` call; raises what building the ``API`` raises (a
        tool name collision, ``MissingExecutorError``, the model resolver's error). *watch* hands
        the API the cancel token of *context* alone (a leg of ``_drive``, D-040); *is_held* marks the
        view as that of a leg of a resumable run, where a set token finalizes no record (D-049).
        """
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

    # DECISION plan-2026-11-20T055240-ace7a8c8/D-059
    # The run owns its API and its conversation: the conversation is ended and the API closed
    # exactly once in the `finally` (`_release`), a cancel (`CancelledError`) is never swallowed
    # and rolls back whole, and an error in cleanup never replaces the outcome. Do NOT end the
    # conversation outside `finally`, do NOT catch `BaseException` or `CancelledError` here, and
    # do NOT let `_release` raise.
    # DECISION plan-2026-12-11T071623-9ee64bbc/D-024
    # The one exception to D-059: a HELD run (resumable, its `run/start` in the log) whose loop
    # suspended while its log stores values is DETACHED in the `finally` (`API.detach`: no END
    # handler, no `stack/pop`, the writer released) and returns `running` with its handle; every
    # other way a held run ends writes `run/end` (the outcome, else `aborted/cancelled` for a
    # cancel or an interrupt in flight and `failed` for an error) before `_release` ends it. Do
    # NOT detach with no log or a `shape` log (nothing could resume it), do NOT write `run/end` for
    # a detached run (it stays open: `run_marks`), and do NOT await in the `finally` (a cancel
    # point) or let a failed `run/end` or detach raise. See decisions.md D-024.
    # DECISION plan-2026-12-11T071623-9ee64bbc/D-039
    # A STOP of a held run (the token, a spent leg budget, a provider failure) stops the LEG, not the
    # run: the engine rolled the turn back, so the log holds a consistent continuation and a later
    # leg resumes it. It is detached too, `aborted/<reason>` with its handle. Do NOT write `run/end`
    # for it (a host shutdown or one transient error would destroy runs that wait for days), and do
    # NOT call it `failed`; an `asyncio` cancel, an interrupt and an error in flight still end it, and
    # so does a prompt over the cap (every leg would meet it again: `failed/prompt_too_large`, D-052).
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
        """Open the run's ``API``, *start* its conversation, run the step loop, map the outcome.

        Contract: ``start(api)`` returns ``(conversation_id, greeting)`` and runs after ``setup``
        and the token and ledger checks (a stop there makes no model call); a returned loop is
        ``_outcome``, a spent budget, a set token or a provider failure a stop arm (with the
        conversation as handle once it exists), anything else propagates. With *resumable* the
        run's ``run/start`` is written right after the start (a failure there propagates before
        the first step) and the run is HELD from then on; a *resumed* leg's start took an open
        run back (its ``run/start`` is in the log), and *message* is then one user turn before
        the loop. The ``finally`` is the one place the conversation leaves: detached for a held
        suspension or stop on a values log, else ``run/end`` for a held run and then ended, and
        the ``API`` closed (``_release``).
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
            # a spent shared ledger refuses the run before the greeting (plan 7efd5cb4 D-007)
            if spent := context.ledger_detail():
                outcome = self._stopped(
                    Status.ABORTED, Reason.BUDGET_SPENT, None, identity, **spent
                )
                return outcome
            conversation_id, greeting = await start(api)
            if resumable and not resumed:
                # who asked: a parent run, else the host (never the message-source scope, whose
                # one reader is the turn writer: D-012 of plan 3f4530d3)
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
            detach = (
                keep and self._suspension(api, conversation_id, results) is not None
            )
            return outcome
        except RunBudgetExceededError as error:
            detach = _keeps(is_held, api)
            outcome = self._stopped(
                Status.ABORTED,
                Reason.BUDGET_SPENT,
                conversation_id,
                identity,
                budget=error.budget,
                limit=error.limit,
                steps_done=error.steps_done,
                **context.ledger_detail(error),
            )
            return outcome
        except RunCancelledError:
            detach = _keeps(is_held, api)
            outcome = self._stopped(
                Status.ABORTED, Reason.CANCELLED, conversation_id, identity
            )
            return outcome
        except LLMResponseError as error:
            # the type only: a provider message can carry text the log should not
            reason = reason_of_llm_error(error)
            # a prompt over the cap is refused again by every leg: it ENDS the run (D-052)
            detach = _keeps(is_held, api) and reason is not Reason.PROMPT_TOO_LARGE
            outcome = self._stopped(
                Status.ABORTED if detach else Status.FAILED,
                reason,
                conversation_id,
                identity,
                error=type(error).__name__,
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
