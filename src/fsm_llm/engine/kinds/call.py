"""``CallExecutor``: the call kind, Pass 1 resolves a target and writes a request, no model call.

Layer ``engine`` (plan baa37f40, step 11, D-022, roadmap E3.2). A state with ``State.call`` runs
one target (an executable id) and merges its declared outputs. Pass 1 of such a state only
DECIDES: it picks the target (the fixed ``target``, or the value of ``choose.key`` when it is in
the closed list, else ``fallback``), resolves it through the pipeline's ``TargetResolver``, reads
the declared ``inputs`` and either

- refuses, with the FINAL record ``{status: failed, reason, target, template_identity,
  instance_identity}`` (so the same turn's transition evaluation takes the failure edge), or
- writes the request, the ``running`` record ``{status, target, template_identity,
  instance_identity, mode, request}``, as handler-only turn data.

Both are the one extracted key ``{config.result_key: record}``. The executor makes no model call,
holds no stack and imports neither ``engine.api``, ``engine.turn`` nor ``engine.fsm``: a record
written in Pass 1 rolls back with the turn like every other write. What runs the request (the
push, the pop, the merge of ``returns``) is ``engine/api/calls.py`` (``settle``), which takes the
target, the inputs and the budgets from the parent's own definition and context, never from the
record: ``request`` is evidence and the durable intent, not an instruction (D-022, D-023).

Delegated mode (plan baa37f40 phase K7, D-051, roadmap E3.2 second half): when the frame resolver
answers ``None`` and the resolver is also a ``RunLauncher``, a code-backed ``pattern``
target (``resolve_run``) is DELEGATED. Pass 1 then reserves a minted handle (``claim``) and writes the
``running`` record with ``mode: delegated``, the ``handle`` and a wall-clock ``deadline``; settle
(K7.4) starts the run after the commit. On every later turn the executor POLLS the launcher instead of
skipping: still running before the deadline writes nothing; finished writes ONE extraction (the final
record and the declared ``returns``); past the deadline it cancels and writes ``aborted/budget_spent``;
a handle the launcher never saw for this conversation is ``failed/run_lost``. The executor still makes
no model call, starts no thread and waits for nothing.

Roles (plan 32019baf step 15, D-013): the role of a call state is re-read from the instance's OWN
definition (``role_binding``, never a record) at the decision and the poll and handed to ``resolve_run``
as ``role=``/``roles=`` ONLY when set. A role call that cannot be served ends ``failed/push_failed``
in the same turn: a launcher without ``serves_roles``, a frame or non-``pattern`` target, a launcher
that raises judging the role. The deadline is the narrower of the role's ``max_seconds`` and the call's, taken AFTER the default and the
cap (``role_deadline_seconds``, the order settle uses too), so a role never widens it. Before the launcher is
asked, ``role_refusal`` reads the catalog's facts NOW (step 16): a flagged tool with no cover ends
``failed/approval_required``, a lost name ``failed/push_failed``, and nothing is reserved. ``executable/resolve``
of a role call gains ``role`` and ``role_digest`` (absent for a call with no role).

Primitives (plan 31d45e86 step 7, D-019): when no frame answers a target and the pipeline's tool
source or resolver does (``resolve_primitive``), ``_decide_primitive`` writes the ``running``
request of ``mode: primitive`` (``write_primitive_request``) or a FINAL refusal (a role on the
state, no source, an input that is missing or does not fit the tool's schema) and runs NOTHING:
``settle`` applies the tool after the commit (``engine/api/primitive_run.py``), after the host's
approver granted a call that needs it (``primitive_approval.py``, step 8). The declared inputs, a list of key names or a mapping of
JsonLogic expressions, are read by ``call_inputs`` (``call_inputs.py``) at every site.

The record helpers (``bounded_value``, ``record_belongs``, ``record_response``, ``final_record``,
``refuse``, ``commit_arrival``, ``chosen_target``) live in ``call_records.py`` (plan 32019baf step 16,
a pure move) and are imported from there, never from this module.

Interface contract:

- ``CallExecutor.extract`` / ``aextract(pipeline, instance, user_message, conversation_id,
  state)``: the one Pass-1 body (``extract`` is ``run_sync`` over ``aextract``). Skip-if-set: a
  non-None value at the result key (any status) returns no data and asks no resolver. A
  pipeline with no resolver raises ``MissingExecutorError``; a state with no ``call`` config
  raises ``FSMError``.
- ``write_delegated_request(result_key, *, state_id, target, delegated, handle, inputs, max_steps,
  max_seconds)``: the delegated twin of ``write_call_request``: the same ``request`` body, ``mode:
  delegated``, the handle it is given and ``deadline = time.time() + delegated_seconds(max_seconds)``.
  ``final_record(state_id, status, reason, target, template_identity, instance_identity)`` is the one
  builder of a final record (the executor and ``settle``); ``is_delegated_running(record, state_id)``
  is the one test of "poll, do not skip".
- ``write_primitive_request(result_key, *, state_id, target, primitive, inputs)``: the primitive
  twin (``mode: primitive``, no identity but the template one, no budgets).
- ``write_call_request(result_key, *, state_id, target, resolved, inputs, max_steps,
  max_seconds)`` and ``refuse(result_key, reason, *, state_id, target=None, resolved=None)``: the
  shared body (the synthesize executor, plan baa37f40 step 20.2, reuses both, with
  ``record_response`` and ``commit_arrival``). Each returns a ``DataExtractionResponse`` with
  confidence 1.0 and exactly the result key. ``reason`` is a ``core.codes.Reason`` or its wire
  string (``ValueError`` for another). ``request.inputs`` holds the values it is given, each
  through ``runtime.to_jsonable`` and cut to a marker past ``_REQUEST_VALUE_MAX_CHARS``.
  ``record_response(result_key, record)`` wraps any record the same way;
  ``commit_arrival(pipeline, instance, committed, state_id)`` is the post-transition commit of
  a decision made ON ARRIVAL.
"""

from __future__ import annotations

import json
import math
import time
import uuid
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, TypeGuard

from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import (
    CallStateConfig,
    DataExtractionResponse,
    FSMError,
    FSMInstance,
    MissingExecutorError,
    State,
)
from fsm_llm.core.definitions.results import form_record
from fsm_llm.core.definitions.role import role_digest
from fsm_llm.core.names import NameCollisionError
from fsm_llm.logging import logger
from fsm_llm.runtime import (
    EventType,
    current_scope,
    emit,
    to_jsonable,
    warn_on_failure,
)

from .base import AsyncExecutor
from .call_inputs import call_inputs
from .call_records import (
    _identities,
    bounded_value,
    chosen_target,
    commit_arrival,
    final_record,
    record_belongs,
    record_response,
    refuse,
)
from .primitives import primitive_input_problem, resolve_primitive, tool_source
from .services import _PipelineServices
from .targets import (
    ROLE_TARGET_KIND,
    TARGET_MODE_DELEGATED,
    TARGET_MODE_FRAME,
    TARGET_MODE_PRIMITIVE,
    DelegatedTarget,
    ResolvedPrimitive,
    ResolvedTarget,
    RoleBinding,
    RunPoll,
    delegated_seconds,
    is_run_launcher,
    role_binding,
    role_deadline_seconds,
    role_kwargs,
    role_refusal,
    serves_roles,
)

if TYPE_CHECKING:  # the result envelope loads on request, never with `import fsm_llm`
    from fsm_llm.core.results import RunResult

#: A declared input whose JSON text is longer than this is recorded as a one-line marker (the
#: value itself still reaches the child): the record stays small and is never a second copy of
#: a large input in every prompt.
_REQUEST_VALUE_MAX_CHARS = 2000


def _safe_and_size(value: Any) -> tuple[Any, int]:
    """A JSON-safe copy of *value* (``to_jsonable``: iterative, depth-capped) and the length of
    its compact JSON text."""
    safe = to_jsonable(value)
    return safe, len(json.dumps(safe, ensure_ascii=False, separators=(",", ":")))


def _recorded(value: Any) -> Any:
    """A JSON-safe copy of an input value, or a marker naming its type and size when large."""
    safe, size = _safe_and_size(value)
    if size <= _REQUEST_VALUE_MAX_CHARS:
        return safe
    return f"<{type(value).__name__}, {size} characters of JSON, not recorded>"


def _record_resolve(
    target: str,
    found: ResolvedTarget | DelegatedTarget | ResolvedPrimitive,
    binding: RoleBinding | None = None,
) -> None:
    """Append ``executable/resolve``: a target id and the identities and mode it resolved to.

    A call that wears a role adds ``role`` (its name) and ``role_digest`` (``role_digest``, one-way:
    never the role text); a call with no role writes exactly the fields it always did."""
    if current_scope() is not None:
        with warn_on_failure(EventType.EXECUTABLE_RESOLVE):
            emit(
                EventType.EXECUTABLE_RESOLVE,
                target=target,
                mode=found.mode,
                **_identities(found),
                **_role_evidence(binding),
            )


def write_call_request(
    result_key: str,
    *,
    state_id: str,
    target: str,
    resolved: ResolvedTarget,
    inputs: Mapping[str, Any],
    max_steps: int | None,
    max_seconds: float | None,
) -> DataExtractionResponse:
    """The ``running`` request record of a call, as the one extracted key ``result_key``.

    ``state_id`` is the id of the call state, stamped as ``state`` (``record_belongs``)."""
    record = form_record(
        state_id,
        Status.RUNNING,
        target=target,
        template_identity=resolved.template_identity,
        instance_identity=resolved.instance_identity,
        mode=TARGET_MODE_FRAME,
        request=_request_body(target, inputs, max_steps, max_seconds),
    )
    return record_response(result_key, record)


def write_primitive_request(
    result_key: str,
    *,
    state_id: str,
    target: str,
    primitive: ResolvedPrimitive,
    inputs: Mapping[str, Any],
) -> DataExtractionResponse:
    """The ``running`` request record of a PRIMITIVE call (``mode: primitive``), as the one
    extracted key ``result_key``. ``settle`` applies the tool after the turn commits; a primitive
    has no frame and no budget of its own, so ``max_steps`` and ``max_seconds`` are ``None``."""
    record = form_record(
        state_id,
        Status.RUNNING,
        target=target,
        template_identity=primitive.template_identity,
        instance_identity=None,
        mode=TARGET_MODE_PRIMITIVE,
        request=_request_body(target, inputs, None, None),
    )
    return record_response(result_key, record)


def _request_body(
    target: str,
    inputs: Mapping[str, Any],
    max_steps: int | None,
    max_seconds: float | None,
) -> dict[str, Any]:
    """The ``request`` of a running record: the target, the declared inputs as recorded values
    and the budgets of the call (evidence and durable intent, never an instruction to settle)."""
    return {
        "target": target,
        "inputs": {name: _recorded(value) for name, value in inputs.items()},
        "max_steps": max_steps,
        "max_seconds": max_seconds,
    }


def write_delegated_request(
    result_key: str,
    *,
    state_id: str,
    target: str,
    delegated: DelegatedTarget,
    handle: str,
    inputs: Mapping[str, Any],
    max_steps: int | None,
    max_seconds: float | None,
) -> DataExtractionResponse:
    """The ``running`` request record of a DELEGATED call (``mode: delegated``, the minted
    ``handle`` and the wall-clock ``deadline``), as the one extracted key ``result_key``."""
    record = form_record(
        state_id,
        Status.RUNNING,
        target=target,
        template_identity=delegated.template_identity,
        instance_identity=delegated.instance_identity,
        mode=TARGET_MODE_DELEGATED,
        handle=handle,
        deadline=time.time() + delegated_seconds(max_seconds),
        request=_request_body(target, inputs, max_steps, max_seconds),
    )
    return record_response(result_key, record)


class CallExecutor(AsyncExecutor):
    """The call kind: Pass 1 resolves the target and writes a request or a refusal."""

    # Why False: the record is the one typed result of the state and is committed as is, like a
    # completion result: ``clean_context_keys`` drops None values at every depth (``target:
    # None`` and ``reason`` of a refusal are part of the shape).
    cleans_extracted = False
    kind = "call"

    async def aextract(
        self,
        pipeline: _PipelineServices,
        instance: FSMInstance,
        user_message: str | None,
        conversation_id: str,
        state: State,
    ) -> DataExtractionResponse:
        config = state.call
        if config is None:
            raise FSMError(
                f"CallExecutor.extract needs a state with a call config; state "
                f"'{state.id}' has none"
            )
        data = instance.context.data
        record = data.get(config.result_key)
        binding = _binding(pipeline, instance, state)
        if not record_belongs(record, state.id):
            response = self._decide(
                pipeline, data, conversation_id, state, config, binding
            )
        elif is_delegated_running(record, state.id):
            response = self._poll(
                pipeline, data, conversation_id, state, config, record, binding
            )
        else:
            response = DataExtractionResponse(extracted_data={}, confidence=1.0)
        instance.last_extraction_response = response
        return response

    async def aafter_transition(
        self,
        pipeline: _PipelineServices,
        instance: FSMInstance,
        user_message: str | None,
        conversation_id: str,
        extraction_response: DataExtractionResponse,
        previous_state: str | None,
        new_state: State,
    ) -> None:
        """Decide ON ARRIVAL (D-026 (1)): the request or the refusal is written in the turn
        that enters the call state, so the end-of-entry settle pushes the child in that turn
        and the user's next message goes to it. The write is the post-transition commit shape
        (the keys, then the CONTEXT_UPDATE handlers for them; a failed handler undoes only
        them); the source state's ``extraction_response`` is not touched. A value at the key
        that already belongs to the state (a revisit) is skipped, as in ``aextract``."""
        config = new_state.call
        if config is None:
            raise FSMError(
                f"CallExecutor.after_transition needs a state with a call config; state "
                f"'{new_state.id}' has none"
            )
        data = instance.context.data
        if record_belongs(data.get(config.result_key), new_state.id):
            return
        commit_arrival(
            pipeline,
            instance,
            self._decide(
                pipeline,
                data,
                conversation_id,
                new_state,
                config,
                _binding(pipeline, instance, new_state),
            ).extracted_data,
            new_state.id,
        )

    @staticmethod
    def _decide(
        pipeline: _PipelineServices,
        data: Mapping[str, Any],
        conversation_id: str,
        state: State,
        config: CallStateConfig,
        binding: RoleBinding | None = None,
    ) -> DataExtractionResponse:
        resolver = pipeline.target_resolver
        if resolver is None:
            raise MissingExecutorError(
                f"State '{state.id}' is of kind 'call', which resolves its target through a "
                "TargetResolver and this pipeline has none: pass "
                "targets=<a TargetResolver, for example an ExecutableRegistry> to API, "
                "FSMManager or MessagePipeline",
                state_id=state.id,
                kind="call",
            )
        key = config.result_key
        target = chosen_target(config, data)
        if target is None:
            return refuse(key, Reason.UNKNOWN_TARGET, state_id=state.id)
        launcher = resolver if is_run_launcher(resolver) else None
        primitive: ResolvedPrimitive | None = None
        try:
            resolved = resolver.resolve_target(target, conversation_id=conversation_id)
            if resolved is None:
                # one namespace (plan 31d45e86 D-003): a name no frame answers may be a tool
                primitive = resolve_primitive(
                    resolver,
                    getattr(pipeline, "tools", None),
                    target,
                    conversation_id=conversation_id,
                )
        except NameCollisionError:  # a tool and an executable of one name: fail closed
            logger.warning(f"Call state {state.id!r}: {target!r} names two things")
            return refuse(key, Reason.UNKNOWN_TARGET, state_id=state.id, target=target)
        if primitive is not None:
            return CallExecutor._decide_primitive(
                pipeline, data, state, config, binding, target, primitive
            )
        delegated: DelegatedTarget | None = None
        if resolved is None and launcher is not None:
            if binding is not None and not serves_roles(launcher):
                # a launcher that cannot serve a role never runs the call without it
                return refuse(key, Reason.PUSH_FAILED, state_id=state.id, target=target)
            # what the catalog holds NOW (a flagged tool registered after construction): refused
            # before the launcher is asked, so the worker never starts (plan 32019baf step 16)
            refused = role_refusal(binding, _catalog(pipeline, binding))
            if refused is not None:
                return refuse(key, refused, state_id=state.id, target=target)
            # only an id the frame resolver does not answer may be a delegated one
            try:
                delegated = launcher.resolve_run(
                    target,
                    input_keys=config.input_names,
                    max_steps=config.max_steps,
                    conversation_id=conversation_id,
                    **role_kwargs(binding, _catalog(pipeline, binding)),
                )
            except Exception as error:
                if binding is None:
                    raise
                logger.warning(
                    f"Delegated call {state.id!r} could not serve its role: "
                    f"{type(error).__name__}"
                )
                return refuse(key, Reason.PUSH_FAILED, state_id=state.id, target=target)
        found = resolved or delegated
        if found is None:
            return refuse(key, Reason.UNKNOWN_TARGET, state_id=state.id, target=target)
        if binding is not None and getattr(found, "kind", None) != ROLE_TARGET_KIND:
            # a role is served by a delegated pattern only, never a frame or a workflow
            return refuse(
                key,
                Reason.PUSH_FAILED,
                state_id=state.id,
                target=target,
                resolved=found,
            )
        _record_resolve(target, found, binding)
        inputs = call_inputs(config, data)
        if inputs is None:
            return refuse(
                key,
                Reason.INPUTS_MISSING,
                state_id=state.id,
                target=target,
                resolved=found,
            )
        if resolved is not None:
            return write_call_request(
                key,
                state_id=state.id,
                target=target,
                resolved=resolved,
                inputs=inputs,
                max_steps=config.max_steps,
                max_seconds=config.max_seconds,
            )
        if launcher is not None and delegated is not None:
            handle = f"run-{uuid.uuid4().hex}"
            if launcher.claim(handle, conversation_id=conversation_id):
                return write_delegated_request(
                    key,
                    state_id=state.id,
                    target=target,
                    delegated=delegated,
                    handle=handle,
                    inputs=inputs,
                    max_steps=config.max_steps,
                    max_seconds=(
                        config.max_seconds
                        if binding is None or binding.role.max_seconds is None
                        else role_deadline_seconds(config.max_seconds, binding)
                    ),
                )
            reason = Reason.PUSH_FAILED  # the host is full: nothing was reserved
        else:
            reason = Reason.UNKNOWN_TARGET  # unreachable: `found` is one of the two
        return refuse(key, reason, state_id=state.id, target=target, resolved=found)

    @staticmethod
    def _decide_primitive(
        pipeline: _PipelineServices,
        data: Mapping[str, Any],
        state: State,
        config: CallStateConfig,
        binding: RoleBinding | None,
        target: str,
        primitive: ResolvedPrimitive,
    ) -> DataExtractionResponse:
        """The decision of a call whose target is a TOOL: a refusal, or the ``running`` request
        of ``mode: primitive`` that ``settle`` applies after the commit (Pass 1 runs nothing).

        Refused here, with the FINAL record: a role on the state (a role is served by a
        delegated pattern only), a missing source to run it on, an input that is missing or does not
        fit the tool's parameter schema (all ``inputs_missing``). Approval is NOT decided here: a
        tool that requires approval writes the same request, and ``settle`` asks the host's approver
        before the tool starts (``engine/api/primitive_approval.py``, plan 31d45e86 step 8); nothing
        runs in Pass 1, so there is one place that decides."""
        key = config.result_key

        def refused(reason: Reason) -> DataExtractionResponse:
            return refuse(
                key, reason, state_id=state.id, target=target, resolved=primitive
            )

        _record_resolve(target, primitive, binding)
        if binding is not None:
            return refused(Reason.PUSH_FAILED)
        source = tool_source(pipeline.target_resolver, getattr(pipeline, "tools", None))
        if source is None:
            return refused(Reason.UNKNOWN_TARGET)
        inputs = call_inputs(config, data)
        if inputs is None or primitive_input_problem(source, target, inputs):
            return refused(Reason.INPUTS_MISSING)
        return write_primitive_request(
            key, state_id=state.id, target=target, primitive=primitive, inputs=inputs
        )

    # DECISION plan-2026-11-23T122249-baa37f40/D-051
    # A delegated call is POLLED, never skipped and never waited for. Do NOT skip on a `running`
    # record of `mode: delegated` (the run lives on a host thread and its end must land in a later
    # turn), do NOT wait inside the turn (a lock may be held and the loop would stall: the one
    # bounded wait is at the end of `aadvance` and of the step streams), do NOT read the target or
    # the identities of the final record from the record (a forged public `call_result` could name
    # any: the target is re-derived from the parent's own state, the identities are the host's own,
    # taken from the poll, D-058), do NOT trust a `deadline` that is not a finite number (a
    # forged one that never comes is a run that never stops: fail closed), and do NOT write the
    # returns and the final record in two passes (ONE extraction, so no window shows the returns
    # with the record still `running`). A handle the launcher never saw FOR THIS conversation is
    # `failed/run_lost`: nothing is ever re-run.
    @staticmethod
    def _poll(
        pipeline: _PipelineServices,
        data: Mapping[str, Any],
        conversation_id: str,
        state: State,
        config: CallStateConfig,
        record: Mapping[str, Any],
        binding: RoleBinding | None = None,
    ) -> DataExtractionResponse:
        launcher = pipeline.target_resolver
        target = chosen_target(config, data)

        def settled(
            status: Status,
            reason: Reason | None,
            merged: Mapping[str, Any] | None = None,
            polled: RunPoll | None = None,
        ) -> DataExtractionResponse:
            template_identity = instance_identity = None
            if polled is not None and polled.template_identity is not None:
                # what the host STARTED the run with: a reload during the run, or a forged
                # public record, never changes the identities of the end (D-058)
                template_identity = polled.template_identity
                instance_identity = polled.instance_identity
            elif (
                is_run_launcher(launcher)
                and target is not None
                and (binding is None or serves_roles(launcher))
            ):
                try:
                    now = launcher.resolve_run(
                        target,
                        input_keys=config.input_names,
                        max_steps=config.max_steps,
                        conversation_id=conversation_id,
                        **role_kwargs(binding, _catalog(pipeline, binding)),
                    )
                except Exception:
                    if binding is None:
                        raise
                    now = None  # a role the launcher cannot judge: no identities, no error
                if now is not None:
                    template_identity = now.template_identity
                    instance_identity = now.instance_identity
            final = final_record(
                state.id, status, reason, target, template_identity, instance_identity
            )
            return DataExtractionResponse(
                extracted_data={config.result_key: final, **(merged or {})},
                confidence=1.0,
            )

        handle = record.get("handle")
        if not is_run_launcher(launcher) or not isinstance(handle, str):
            return settled(Status.FAILED, Reason.RUN_LOST)
        polled = (
            launcher.poll(handle, conversation_id=conversation_id)
            if handle.strip()
            else None
        )
        if polled is None:
            return settled(Status.FAILED, Reason.RUN_LOST)
        if polled.finished:
            if polled.result is None:  # a finished run with no result is a lost one
                return settled(Status.FAILED, Reason.RUN_LOST)
            return _finished(
                polled.result,
                config,
                lambda status, reason, merged=None: settled(
                    status, reason, merged, polled
                ),
            )
        deadline = record.get("deadline")
        if (
            isinstance(deadline, (int, float))
            and not isinstance(deadline, bool)
            and math.isfinite(deadline)
            and time.time() < deadline
        ):
            return DataExtractionResponse(extracted_data={}, confidence=1.0)
        launcher.cancel(
            handle, conversation_id=conversation_id
        )  # a pattern is only detached
        return settled(Status.ABORTED, Reason.BUDGET_SPENT, None, polled)


def _role_evidence(binding: RoleBinding | None) -> dict[str, str]:
    """The role fields of an ``executable/resolve`` event: ``{}`` with no role (the keys are
    ABSENT, not null), else the role name and the digest of its content."""
    if binding is None:
        return {}
    return {
        "role": binding.name,
        "role_digest": role_digest(binding.name, binding.role),
    }


def _binding(
    pipeline: _PipelineServices, instance: FSMInstance, state: State
) -> RoleBinding | None:
    """The role *state* wears, from the roles table of the instance's OWN definition (one
    attribute test, no resolver call, for a state with no role): never read from a record."""
    if state.role is None:
        return None
    return role_binding(state, pipeline.fsm_resolver(instance.fsm_id).roles)


def _catalog(pipeline: _PipelineServices, binding: RoleBinding | None) -> Any:
    """The catalog a role call hands the launcher (``None`` with no role: nothing is read)."""
    return None if binding is None else pipeline.role_catalog


def is_delegated_running(record: Any, state_id: str) -> TypeGuard[dict[str, Any]]:
    """Whether a value at a call state's result key is a ``running`` DELEGATED record of
    ``state_id`` (the one record the executor polls instead of skipping).

    Contract: ``True`` for a dict that belongs to the state (``record_belongs``), whose
    ``status`` is ``running`` and whose ``mode`` is ``delegated``; ``False`` for anything else.
    Never raises."""
    return (
        record_belongs(record, state_id)
        and record.get("status") == Status.RUNNING.value
        and record.get("mode") == TARGET_MODE_DELEGATED
    )


#: The pseudo output of a delegated target: ``returns`` may name it to take ``RunResult.answer``
#: (a pattern declares no outputs; D-016 (b)). A declared output of that name wins.
ANSWER_OUTPUT = "answer"


def _finished(
    result: RunResult,
    config: CallStateConfig,
    settled: Callable[..., DataExtractionResponse],
) -> DataExtractionResponse:
    """The final record, and the declared ``returns``, of a finished delegated run (D-051 (5))."""
    if result.status is Status.OK:
        merged: dict[str, Any] = {}
        for parent_key, child_key in (config.returns or {}).items():
            value = result.outputs.get(child_key)
            if value is None and child_key == ANSWER_OUTPUT:
                value = result.answer
            if value is None:
                return settled(Status.FAILED, Reason.RETURN_KEYS_MISSING)
            merged[parent_key] = bounded_value(value)
        return settled(Status.OK, None, merged)
    if result.status is Status.ABORTED:
        return settled(Status.ABORTED, result.reason or Reason.BUDGET_SPENT)
    if result.status is Status.FAILED:
        return settled(Status.FAILED, result.reason or Reason.UNEXPECTED_ERROR)
    return settled(Status.FAILED, Reason.UNEXPECTED_ERROR)  # abstained or still running
