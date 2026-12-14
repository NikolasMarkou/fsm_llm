"""Program frames: a ``call`` target that carries its own tools, upkeep and verdict.

``settle`` (``calls.py``) pushes and pops every frame; this module holds what differs when the
resolved target has a ``program`` (``engine/kinds/frames.py``). The program of a frame lives
in memory only: a restart, a resume or a fork rebuilds the frame's definition but not its
program, and such a frame is never run on (``is_lost``).

Interface contract (``api`` is an ``API``, ``root_id`` its root conversation id; every
function is private to the package):

- ``scope_of(api, conversation_id) -> (resolver, tools)`` and ``approver_of(api,
  conversation_id)``: what ``settle`` applies tools with and whom it asks: the program's own
  for a program frame, else the ``API``'s.
- ``open_frame(api, resolved, inputs, state_id) -> OpenFrame | Reason``: the inputs filtered
  as any frame input is, then ``program.open``. A ``Reason`` refuses the call with no child.
- ``plan_frame(api, resolved, inputs, config, state_id) -> (resolved, PushPlan) | Reason``:
  the push of a program target: the target as it will be recorded and the plan, whose budgets
  are the tighter of the call state's and the program's.
- ``bind_frame(api, opened, handed) -> (child_id, handed)`` before the push and
  ``bound_frame(api, opened, child_id)`` after it: a new id for a program frame, registered
  with its tools, its seed laid under the call's inputs (``None``: nothing to bind).
- ``register(api, child_id, opened)`` / ``forget(api, child_ids)``: binds the frame's tools
  and keeps the program; ``register`` runs BEFORE the child starts, so its greeting and its
  initial state see the frame's tools.
- ``before_turn(api, root_id) -> bool``: the upkeep of the top frame before a turn. ``True``
  when the upkeep raised: the frame is marked failed and ``settle`` must pop it before the
  turn runs.
- ``frame_status(api, top, parent, target) -> (program, failed, lost)``: whether the top
  frame holds a program, whether its upkeep failed, and whether it runs a program target
  with no program (*target* ``None``: not asked).
- ``popped_context(api, root_id, top, state_id, config, pushed, target, *, ended, spent) ->
  dict``: what the pop merges into the parent: the declared ``returns`` of a result that is
  ``ok`` and the final record, which also holds the frame's answer as ``value``.
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from fsm_llm.constants import has_internal_prefix
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import CallStateConfig, FSMDefinition
from fsm_llm.engine.kinds.call_inputs import InputSide, filter_caller_inputs
from fsm_llm.engine.kinds.call_records import bounded_value, final_record
from fsm_llm.engine.kinds.frames import (
    ANSWER_OUTPUT,
    FrameEnd,
    FrameRefusedError,
    FrameResult,
    OpenFrame,
)
from fsm_llm.engine.kinds.primitives import ToolSource, frame_targets
from fsm_llm.engine.kinds.requests import PushPlan
from fsm_llm.engine.kinds.targets import ResolvedTarget
from fsm_llm.logging import logger
from fsm_llm.runtime import to_jsonable

from .events import event_scope

if TYPE_CHECKING:
    from .stack import FSMStackFrame
    from .surface import _ApiSurface

__all__ = [
    "approver_of",
    "before_turn",
    "bind_frame",
    "bound_frame",
    "forget",
    "frame_status",
    "open_frame",
    "plan_frame",
    "popped_context",
    "register",
    "scope_of",
]

#: The statuses a finished frame may give its call (the edges a call state declares).
_CALL_STATUSES = (Status.OK, Status.FAILED, Status.ABORTED)


class _FrameView:
    """The ``FrameView`` of one frame. It is read only while the frame is the top of its
    stack, so the root's readers and writers answer for the frame."""

    def __init__(self, api: _ApiSurface, root_id: str, frame: FSMStackFrame) -> None:
        self._api = api
        self._root = root_id
        self._frame = frame

    @property
    def fsm_definition(self) -> FSMDefinition:
        return self._frame.fsm_definition

    @property
    def fsm_manager(self) -> Any:
        return self._api.fsm_manager

    def get_sub_conversation_id(self, conversation_id: str) -> str:
        return self._frame.conversation_id

    def list_active_conversations(self) -> list[str]:
        return [self._frame.conversation_id]

    def get_data(self, conversation_id: str) -> dict[str, Any]:
        return self._api.get_data(self._root)

    def update_context(
        self, conversation_id: str, context_update: dict[str, Any]
    ) -> None:
        self._api.update_context(self._root, context_update)

    def get_current_state(self, conversation_id: str) -> str:
        return self._api.get_current_state(self._root)

    def get_conversation_history(self, conversation_id: str) -> list[dict[str, str]]:
        return self._api.get_conversation_history(self._root)


def _program_of(api: _ApiSurface, conversation_id: str) -> OpenFrame | None:
    with api._stack_lock:
        return api._call_marks.frames.get(conversation_id)


def scope_of(api: _ApiSurface, conversation_id: str) -> tuple[Any, ToolSource | None]:
    """The resolver and the tool source of the frame *conversation_id*."""
    opened = _program_of(api, conversation_id)
    if opened is None:
        return api._targets, api._tools
    return frame_targets(opened.tools), opened.tools


def approver_of(api: _ApiSurface, conversation_id: str) -> Any:
    """The approver asked for a tool of the frame *conversation_id*."""
    opened = _program_of(api, conversation_id)
    return api._approver if opened is None else opened.approver


def open_frame(
    api: _ApiSurface,
    resolved: ResolvedTarget,
    inputs: Mapping[str, Any],
    state_id: str,
) -> OpenFrame | Reason:
    """One run of the program of *resolved*, or why it cannot be pushed."""
    assert resolved.program is not None
    handed = filter_caller_inputs(
        inputs,
        side=InputSide.FRAME,
        source=f"FSM '{resolved.definition.name}'",
        definition=resolved.definition,
        outputs=resolved.outputs,
        declared_inputs=resolved.inputs,
    )
    try:
        return resolved.program.open(
            handed, llm_interface=api.llm_interface, approver=api._approver
        )
    except FrameRefusedError as error:
        logger.warning(f"State '{state_id}' cannot run its target: {error}")
        return error.reason
    except Exception as error:
        logger.warning(
            f"State '{state_id}' could not build its frame: "
            f"{type(error).__name__}: {error}"
        )
        return Reason.PUSH_FAILED


def _limit(own: Any, opened: Any) -> Any:
    """The tighter of two optional limits."""
    limits = [limit for limit in (own, opened) if limit is not None]
    return min(limits) if limits else None


def plan_frame(
    api: _ApiSurface,
    resolved: ResolvedTarget,
    inputs: Mapping[str, Any],
    config: CallStateConfig,
    state_id: str,
) -> tuple[ResolvedTarget, PushPlan] | Reason:
    """The push of the program target *resolved*, or why there is none."""
    opened = open_frame(api, resolved, inputs, state_id)
    if isinstance(opened, Reason):
        return opened
    plan = PushPlan(
        opened.definition,
        {},
        _limit(config.max_steps, opened.max_steps),
        _limit(config.max_seconds, opened.max_seconds),
        frame=opened,
    )
    recorded = replace(
        resolved,
        definition=opened.definition,
        instance_identity=opened.instance_identity,
    )
    return recorded, plan


def bind_frame(
    api: _ApiSurface, opened: OpenFrame | None, handed: dict[str, Any]
) -> tuple[str | None, dict[str, Any]]:
    """The child id and context of a program frame, bound before the child starts: its
    initial state may apply a tool."""
    if opened is None:
        return None, handed
    child_id = str(uuid.uuid4())
    register(api, child_id, opened)
    return child_id, {**opened.seed, **handed}


def bound_frame(
    api: _ApiSurface, opened: OpenFrame | None, child_id: str | None
) -> None:
    """What a program frame needs once it exists."""
    if opened is not None and child_id is not None:
        api.fsm_manager._exempt_turn_seconds(child_id, opened.seconds_exempt)


def register(api: _ApiSurface, child_id: str, opened: OpenFrame) -> None:
    """Keep the program of *child_id* and give its states its tools alone."""
    with api._stack_lock:
        api._call_marks.frames[child_id] = opened
    api.fsm_manager._set_frame_scope(child_id, opened.tools)


def forget(api: _ApiSurface, child_ids: list[str]) -> None:
    """Drop the programs and the tools of *child_ids* (frames that are gone)."""
    with api._stack_lock:
        for child_id in child_ids:
            api._call_marks.frames.pop(child_id, None)
            api._call_marks.failures.pop(child_id, None)
    for child_id in child_ids:
        api.fsm_manager._drop_frame_scope(child_id)


def before_turn(api: _ApiSurface, root_id: str) -> bool:
    """The upkeep of the top program frame before its next turn (see the module docstring)."""
    with api._stack_lock:
        frames = api.conversation_stacks.get(root_id) or []
        if len(frames) < 2:
            return False
        top = frames[-1]
        opened = api._call_marks.frames.get(top.conversation_id)
        if opened is None or top.conversation_id in api._call_marks.failures:
            return False
    peek = api.fsm_manager.peek_turn(top.conversation_id)
    if peek is None or peek[1]:  # a turn in flight is refused by the turn itself
        return False
    step = (api.fsm_manager.turn_budget_steps(top.conversation_id) or 0) + 1
    try:
        api.fsm_manager._drop_context_keys(top.conversation_id, opened.transient_keys)
        with event_scope(api, root_id):
            opened.before_step(_FrameView(api, root_id, top), step)
    except Exception as error:
        logger.warning(
            f"The upkeep of the frame {top.conversation_id} failed: "
            f"{type(error).__name__}: {error}"
        )
        with api._stack_lock:
            api._call_marks.failures[top.conversation_id] = opened.failure(error)
        return True
    return False


# DECISION plan-2026-12-14T132332-2a69a4ad/D-004
# A frame whose program is gone (a restart, a resume, a fork) is popped `run_lost`, never run
# on. Do NOT rebuild the program from the registry and continue: its per-run state (the error
# holder, the refusals kept, the deadline) is gone, and without it the frame would run its
# states with the host's tools or ask the host's approver. See decisions.md D-004.
def frame_status(
    api: _ApiSurface,
    top: FSMStackFrame,
    parent: FSMStackFrame,
    target: str | None,
) -> tuple[bool, bool, bool]:
    """``(program, failed, lost)`` of the top frame (see the module docstring)."""
    with api._stack_lock:
        program = top.conversation_id in api._call_marks.frames
        failed = top.conversation_id in api._call_marks.failures
    return program, failed, not program and _is_lost(api, top, parent, target)


def _is_lost(
    api: _ApiSurface,
    top: FSMStackFrame,
    parent: FSMStackFrame,
    target: str | None,
) -> bool:
    """Whether *top* runs a program target whose program is gone (a restart, resume or fork).

    A document target whose mark is gone is kept when its definition is proven again, so it is
    resolved once."""
    with api._stack_lock:
        known = (
            top.conversation_id in api._call_marks.pushed
            or top.conversation_id in api._call_marks.frames
        )
    if known or target is None or api._targets is None:
        return False
    again = api._targets.resolve_target(target, conversation_id=parent.conversation_id)
    return again is not None and again.program is not None


def popped_context(
    api: _ApiSurface,
    root_id: str,
    top: FSMStackFrame,
    state_id: str,
    config: CallStateConfig,
    pushed: ResolvedTarget | None,
    target: str | None,
    *,
    ended: bool,
    spent: str | None,
) -> dict[str, Any]:
    """The merge of a program frame's result into its parent (see the module docstring)."""
    result = _result(api, root_id, top, ended=ended, spent=spent)
    status, reason = result.status, result.reason
    if status not in _CALL_STATUSES:
        status = Status.FAILED
    merged: dict[str, Any] = {}
    if status is Status.OK:
        outputs = {**result.outputs, ANSWER_OUTPUT: result.answer}
        for parent_key, child_key in (config.returns or {}).items():
            value = outputs.get(child_key)
            if value is None or has_internal_prefix(parent_key):
                status, reason, merged = Status.FAILED, Reason.RETURN_KEYS_MISSING, {}
                break
            merged[parent_key] = to_jsonable(value)
    record = final_record(
        state_id,
        status,
        reason,
        target,
        None if pushed is None else pushed.template_identity,
        None if pushed is None else pushed.instance_identity,
    )
    if result.answer is not None:
        record["value"] = bounded_value(result.answer)
    return {**merged, config.result_key: record}


def _result(
    api: _ApiSurface,
    root_id: str,
    top: FSMStackFrame,
    *,
    ended: bool,
    spent: str | None,
) -> FrameResult:
    """The result of the frame: its upkeep's failure, else its verdict, else ``run_lost``."""
    with api._stack_lock:
        failed = api._call_marks.failures.get(top.conversation_id)
        opened = api._call_marks.frames.get(top.conversation_id)
    if failed is not None:
        return failed
    if opened is None:
        return FrameResult(Status.FAILED, Reason.RUN_LOST)
    peek = api.fsm_manager.peek_turn(top.conversation_id)
    end = FrameEnd(
        state_id="" if peek is None else peek[0],
        ended=ended,
        spent=spent,
        steps=api.fsm_manager.turn_budget_steps(top.conversation_id) or 0,
        data=api.fsm_manager.copy_raw_context_data(top.conversation_id) or {},
    )
    try:
        return opened.finish(_FrameView(api, root_id, top), end)
    except Exception as error:
        logger.warning(
            f"The verdict of the frame {top.conversation_id} failed: "
            f"{type(error).__name__}: {error}"
        )
        return opened.failure(error)
