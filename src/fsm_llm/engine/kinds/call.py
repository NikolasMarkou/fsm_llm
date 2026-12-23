"""``CallExecutor``: the call kind. Pass 1 resolves a target and writes a request, with no
model call.

Pass 1 only DECIDES: it picks the target (``chosen_target``), resolves it through the
pipeline's ``TargetResolver``, reads the declared ``inputs`` (``call_inputs.py``) and writes
ONE extracted key, ``{config.result_key: record}``. The record is a FINAL ``failed`` one (the
transition evaluation of the same turn takes the failure edge) or a ``running`` request of
mode ``frame`` (a child to push, or a graph value to evaluate when it names no target),
``spawn`` or ``primitive`` (a tool).

Pass 1 runs NOTHING: ``settle`` (``engine/api``) pushes the child, starts the spawn or applies
the tool after the commit. It takes the target, the inputs, the role and the budgets from the
parent's own definition and context, never from the record: ``request`` is evidence and the
durable intent, not an instruction. A record written in Pass 1 rolls back with the turn.

The executor holds no stack and imports neither ``engine.api``, ``engine.turn`` nor
``engine.fsm``. The record helpers live in ``call_records.py``; import them from there.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from fsm_llm.constants import is_forbidden_context_entry
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import (
    CallStateConfig,
    DataExtractionResponse,
    FSMInstance,
    MissingExecutorError,
    State,
)
from fsm_llm.core.definitions.results import form_record
from fsm_llm.core.definitions.role import role_digest
from fsm_llm.core.names import NameCollisionError
from fsm_llm.core.redaction import REDACTED
from fsm_llm.logging import logger
from fsm_llm.runtime import (
    EventType,
    current_scope,
    emit,
    to_jsonable,
    warn_on_failure,
)

from .base import RecordExecutor
from .call_inputs import call_inputs
from .call_records import (
    _identities,
    chosen_target,
    record_response,
    refuse,
)
from .primitives import (
    ToolSource,
    primitive_input_problem,
    resolve_primitive,
    tool_source,
)
from .services import _PipelineServices
from .targets import (
    TARGET_MODE_FRAME,
    TARGET_MODE_PRIMITIVE,
    TARGET_MODE_SPAWN,
    ResolvedPrimitive,
    ResolvedTarget,
    RoleBinding,
    non_frame_kind,
    role_binding,
    tighter,
)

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
    found: ResolvedTarget | ResolvedPrimitive,
    binding: RoleBinding | None = None,
) -> None:
    """Append ``executable/resolve``: a target id and the identities and mode it resolved to.

    A call that wears a role adds ``role`` (its name) and ``role_digest`` (one-way: never the
    role text); a call with no role adds neither key."""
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
    mode: str = TARGET_MODE_FRAME,
) -> DataExtractionResponse:
    """The ``running`` request record of a call, as the one extracted key ``result_key``.

    ``state_id`` is the id of the call state, stamped as ``state`` (``record_belongs``).
    ``mode`` is ``frame`` (the child is pushed) or, for a spawning call, ``spawn``."""
    record = form_record(
        state_id,
        Status.RUNNING,
        target=target,
        template_identity=resolved.template_identity,
        instance_identity=resolved.instance_identity,
        mode=mode,
        request=_request_body(target, inputs, max_steps, max_seconds),
    )
    # a frame whose program is lost with the process is told apart by this, not by
    # resolving its target again (`engine/api/frames.py`)
    if resolved.program is not None:
        record["program"] = True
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


def write_eval_request(result_key: str, *, state_id: str) -> DataExtractionResponse:
    """The ``running`` request of a call that evaluates a graph value (``mode: frame``), as the one
    extracted key ``result_key``. It names no target and holds nothing of the graph or the inputs:
    ``settle`` reads both from the context and adds the digest of the value when it pushes."""
    record = form_record(
        state_id,
        Status.RUNNING,
        target=None,
        template_identity=None,
        instance_identity=None,
        mode=TARGET_MODE_FRAME,
    )
    return record_response(result_key, record)


def _request_body(
    target: str,
    inputs: Mapping[str, Any],
    max_steps: int | None,
    max_seconds: float | None,
) -> dict[str, Any]:
    """The ``request`` of a running record: the target, the declared inputs as recorded values
    and the budgets of the call.

    A parameter with a secret-looking NAME is recorded as ``REDACTED``: handlers, a session
    snapshot and the caller read the record, and it must not be a second copy of a secret.
    """
    return {
        "target": target,
        "inputs": {
            name: REDACTED if is_forbidden_context_entry(name, "") else _recorded(value)
            for name, value in inputs.items()
        },
        "max_steps": max_steps,
        "max_seconds": max_seconds,
    }


class CallExecutor(RecordExecutor):
    """The call kind: Pass 1 resolves the target and writes a request or a refusal."""

    kind = _field = "call"
    _who = "CallExecutor.{}"

    def _decide(
        self,
        pipeline: _PipelineServices,
        instance: FSMInstance,
        conversation_id: str,
        state: State,
        config: CallStateConfig,
    ) -> DataExtractionResponse:
        data = instance.context.data
        binding = _binding(pipeline, instance, state)
        resolver, tools = pipeline.scope_for(conversation_id)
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
        if config.eval is not None:
            # a graph value: nothing to resolve here; `settle` reads and judges it after the
            # commit (`engine/api/eval_run.py`)
            if call_inputs(config, data) is None:
                return refuse(key, Reason.INPUTS_MISSING, state_id=state.id)
            return write_eval_request(key, state_id=state.id)
        target = chosen_target(config, data)
        if target is None:
            return refuse(key, Reason.UNKNOWN_TARGET, state_id=state.id)
        primitive: ResolvedPrimitive | None = None
        try:
            resolved = resolver.resolve_target(target, conversation_id=conversation_id)
            if resolved is None:
                # one namespace: a name no frame answers may be a tool
                primitive = resolve_primitive(
                    resolver,
                    tools,
                    target,
                    conversation_id=conversation_id,
                )
        except NameCollisionError:  # a tool and an executable of one name: fail closed
            logger.warning(f"Call state {state.id!r}: {target!r} names two things")
            return refuse(key, Reason.UNKNOWN_TARGET, state_id=state.id, target=target)
        if primitive is not None:
            return CallExecutor._decide_primitive(
                tool_source(resolver, tools),
                data,
                state,
                config,
                binding,
                target,
                primitive,
            )
        if resolved is None:
            kind = non_frame_kind(resolver, target)
            if kind is None:
                return refuse(
                    key, Reason.UNKNOWN_TARGET, state_id=state.id, target=target
                )
            # A pattern target is refused loudly with `push_failed`, never run off the turn (delegated mode is gone) and never as `unknown_target` (reads as a typo).
            logger.warning(
                f"Call state {state.id!r}: {target!r} is a {kind}, which a call cannot run "
                "(delegated mode was removed); run it outside the FSM (an agent, or fsm-llm-run)"
            )
            return refuse(key, Reason.PUSH_FAILED, state_id=state.id, target=target)
        _record_resolve(target, resolved, binding)
        if config.spawn and resolved.program is not None:
            # a configured agent is a frame with a program that lives in this process only: a
            # spawned run is its own root, rebuilt from its log, so it has no such state
            logger.warning(
                f"Call state {state.id!r}: {target!r} is a configured agent frame, which "
                "a spawn cannot run (a spawned run is rebuilt from its event log)"
            )
            return refuse(
                key,
                Reason.PUSH_FAILED,
                state_id=state.id,
                target=target,
                resolved=resolved,
            )
        inputs = call_inputs(config, data)
        if inputs is None:
            return refuse(
                key,
                Reason.INPUTS_MISSING,
                state_id=state.id,
                target=target,
                resolved=resolved,
            )
        return write_call_request(
            key,
            state_id=state.id,
            target=target,
            resolved=resolved,
            inputs=inputs,
            max_steps=config.max_steps,
            # a role on the call only narrows the frame budget (`settle` applies the same rule)
            max_seconds=tighter(
                config.max_seconds,
                None if binding is None else binding.role.max_seconds,
            ),
            mode=TARGET_MODE_SPAWN if config.spawn else TARGET_MODE_FRAME,
        )

    @staticmethod
    def _decide_primitive(
        source: ToolSource | None,
        data: Mapping[str, Any],
        state: State,
        config: CallStateConfig,
        binding: RoleBinding | None,
        target: str,
        primitive: ResolvedPrimitive,
    ) -> DataExtractionResponse:
        """The decision of a call whose target is a TOOL: a refusal, or the ``running`` request of
        ``mode: primitive`` that ``settle`` applies after the commit (Pass 1 runs nothing).

        Refused here, with the FINAL record: ``preserve_history`` or ``spawn`` on it
        (``push_failed``), no source to run the tool on (``unknown_target``), and an input that
        is missing or does not fit the tool's parameter schema (``inputs_missing``). Approval is
        NOT decided here: a tool that requires it writes the same request and ``settle`` asks
        the host's approver, so there is one place that decides.
        """
        key = config.result_key

        def refused(reason: Reason) -> DataExtractionResponse:
            return refuse(
                key, reason, state_id=state.id, target=target, resolved=primitive
            )

        _record_resolve(target, primitive, binding)
        if config.preserve_history:
            # a tool has no conversation history to give; the loader cannot know the target is
            # a tool (resolution is at run time), so the refusal is here, never a silent drop
            logger.warning(
                f"Call state {state.id!r} sets preserve_history but {target!r} is a tool, "
                "which has no history to receive"
            )
            return refused(Reason.PUSH_FAILED)
        if config.spawn:
            # a tool is applied in place and is no run to start (the loader cannot tell: the
            # target is resolved at run time)
            logger.warning(
                f"Call state {state.id!r} spawns but {target!r} is a tool, which is no "
                "run to host"
            )
            return refused(Reason.PUSH_FAILED)
        if source is None:
            return refused(Reason.UNKNOWN_TARGET)
        inputs = call_inputs(config, data)
        if inputs is None or primitive_input_problem(source, target, inputs):
            return refused(Reason.INPUTS_MISSING)
        return write_primitive_request(
            key, state_id=state.id, target=target, primitive=primitive, inputs=inputs
        )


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
