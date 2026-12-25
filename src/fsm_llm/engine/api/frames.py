"""Program frames: a ``call`` target that carries its own tools, upkeep and verdict.

``settle`` (``calls.py``) pushes and pops every frame; this module holds what differs when the
resolved target has a ``program`` (``engine/kinds/frames.py``), and who must grant a tool
call inside a frame. The program of a frame lives in memory only: a restart, a resume or a
fork rebuilds the frame's definition but not its program, and such a frame is never run on:
it is popped ``run_lost``, never resolved or rebuilt again.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterable, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from fsm_llm.constants import has_internal_prefix
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import CallStateConfig, FSMDefinition
from fsm_llm.engine.kinds.call_inputs import InputSide, filter_caller_inputs
from fsm_llm.engine.kinds.call_records import (
    bounded_value,
    chosen_target,
    final_record,
    is_running_in_mode,
)
from fsm_llm.engine.kinds.frames import (
    ANSWER_OUTPUT,
    FrameEnd,
    FrameRefusedError,
    FrameResult,
    OpenFrame,
    PushPlan,
    private_steps_of,
)
from fsm_llm.engine.kinds.targets import (
    TARGET_MODE_FRAME,
    ResolvedTarget,
    tighter,
)
from fsm_llm.logging import logger
from fsm_llm.runtime import to_jsonable

from .events import event_scope
from .frame_stacks import frame_stacks

if TYPE_CHECKING:
    from .stack import FSMStackFrame
    from .surface import _ApiSurface

__all__ = [
    "approver_of",
    "approvers_of",
    "before_turn",
    "bind_frame",
    "frame_status",
    "open_frame",
    "plan_frame",
    "popped_context",
    "resolve_frame",
    "restore_private",
    "ungrantable",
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


def _role_approvers(api: _ApiSurface, conversation_id: str) -> tuple[Any, ...]:
    """The approvers the role frames around *conversation_id* name, outermost first."""
    ambient = api.fsm_manager._bindings.ambient.get(conversation_id)
    return () if ambient is None else ambient.approvers


def approvers_of(
    api: _ApiSurface, conversation_id: str, target: str | None = None
) -> tuple[Any, ...]:
    """Every approver that must grant a call of *target* in the frame *conversation_id*, in
    the order they are asked, each object once: the program's own for a program frame, else
    the ``API``'s and the one a called executable holds, then the ones the role frames around
    it name (not for a program's own step that runs no host tool). Empty: nobody can decide."""
    opened = api.fsm_manager._bindings.frames.get(conversation_id)
    own = api._approver if opened is None else opened.approver
    private = api.fsm_manager._bindings.private.get(conversation_id)
    roles = _role_approvers(api, conversation_id)
    if private is not None:
        roles = (private.approver, *roles)
    if target is not None and private_steps_of(opened).get(target) == frozenset():
        roles = ()  # the program's own step, which reaches no host tool: no role is asked
    found: list[Any] = []
    for one in (own, *roles):
        if one is not None and not any(one is seen for seen in found):
            found.append(one)
    return tuple(found)


# A role's approver is asked inside a program frame too; its yes never grants a flagged tool of a program with no approver, and a self-dispatching step is refused under a role policy.
def ungrantable(
    api: _ApiSurface, conversation_id: str, target: str, flagged: bool
) -> bool:
    """Whether no ask at all may let *target* run in a program frame: a flagged tool of a
    program with no approver of its own (a role's approver is not lent to it), or a step that
    runs host tools by itself under a role approver with a policy (the policy would never see
    those calls)."""
    opened = api.fsm_manager._bindings.frames.get(conversation_id)
    if opened is None:
        return False
    if flagged and opened.approver is None:
        return True
    return bool(private_steps_of(opened).get(target)) and any(
        one.has_approval_policy for one in _role_approvers(api, conversation_id)
    )


def approver_of(
    api: _ApiSurface,
    conversation_id: str,
    targets: Iterable[str | None] = (),
) -> Any:
    """One of ``approvers_of`` over *targets* (none given: the frame as a whole): one with a
    policy when there is one (it may gate any call), else the first, else ``None``. For a form
    that refuses instead of asking (``parallel``)."""
    found: list[Any] = []
    for target in list(targets) or [None]:
        for one in approvers_of(api, conversation_id, target):
            if not any(one is seen for seen in found):
                found.append(one)
    return next(
        (one for one in found if one.has_approval_policy), found[0] if found else None
    )


def resolve_frame(
    api: _ApiSurface, conversation_id: str, target: str
) -> ResolvedTarget | None:
    """The frame target a state of *conversation_id* may push or spawn, or ``None``: the one
    resolution of ``settle``, through the resolver Pass 1 asks (no host target from inside a
    program frame, only the allow-list from inside an evaluated graph)."""
    resolver, _tools = api.fsm_manager._scope_for(conversation_id)
    if resolver is None:
        return None
    found: ResolvedTarget | None = resolver.resolve_target(
        target, conversation_id=conversation_id
    )
    return found


def open_frame(
    api: _ApiSurface,
    resolved: ResolvedTarget,
    inputs: Mapping[str, Any],
    state_id: str,
) -> OpenFrame | Reason:
    """One run of the program of *resolved* (the inputs filtered as any frame input is), or
    the ``Reason`` it cannot be pushed for."""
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
        return resolved.program.build(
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


def plan_frame(
    api: _ApiSurface,
    resolved: ResolvedTarget,
    inputs: Mapping[str, Any],
    config: CallStateConfig,
    state_id: str,
) -> tuple[ResolvedTarget, PushPlan] | Reason:
    """The push of the program target *resolved*, or the ``Reason`` there is none: the target
    as it will be recorded and the plan, whose budgets are the tighter of the call state's and
    the program's."""
    opened = open_frame(api, resolved, inputs, state_id)
    if isinstance(opened, Reason):
        return opened
    plan = PushPlan(
        opened.definition,
        {},
        tighter(config.max_steps, opened.max_steps),
        tighter(config.max_seconds, opened.max_seconds),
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
    """The child id and context of a program frame (``None`` and *handed* with no program).
    The program is bound BEFORE the child starts, so its initial state sees its tools, and its
    seed is laid under the call's inputs."""
    if opened is None:
        return None, handed
    child_id = str(uuid.uuid4())
    api.fsm_manager._bindings.bind(child_id, frame=opened)
    return child_id, {**opened.seed, **handed}


def before_turn(api: _ApiSurface, root_id: str) -> bool:
    """The upkeep of the top program frame before its next turn. ``True`` when it raised: the
    frame is marked failed and ``settle`` must pop it before the turn runs. A frame held
    elsewhere refuses the turn (``FSMError``) and is not failed."""
    frames = frame_stacks(api).snapshot(root_id)
    if len(frames) < 2:
        return False
    top = frames[-1]
    opened = api.fsm_manager._bindings.frames.get(top.conversation_id)
    if opened is None or opened.failed is not None:
        return False
    peek = api.fsm_manager.peek_turn(top.conversation_id)
    if peek is None or peek[1]:  # a turn in flight is refused by the turn itself
        return False
    step = (api.fsm_manager.turn_budget_steps(top.conversation_id) or 0) + 1
    # a frame another thread is reading refuses this turn, as the turn itself would
    with api.fsm_manager._upkeep_hold(top.conversation_id):
        try:
            with event_scope(api, root_id):
                opened.before_step(_FrameView(api, root_id, top), step)
        except Exception as error:
            logger.warning(
                f"The upkeep of the frame {top.conversation_id} failed: "
                f"{type(error).__name__}: {error}"
            )
            opened.failed = opened.failure(error)
            return True
    return False


def frame_status(
    api: _ApiSurface, top: FSMStackFrame, record: Any
) -> tuple[bool, bool, bool]:
    """``(program, failed, lost)`` of the top frame: whether it holds a program, whether its
    upkeep failed, and whether its caller's *record* says it had one that is gone."""
    opened = api.fsm_manager._bindings.frames.get(top.conversation_id)
    if opened is not None:
        return True, opened.failed is not None, False
    # A frame whose program is gone is popped `run_lost` by the mark on the caller's record; never resolve the target again or rebuild the program.
    marked = record if isinstance(record, dict) else {}
    private = top.conversation_id in api.fsm_manager._bindings.private
    return (
        False,
        False,
        marked.get("program") is True
        or (marked.get("private") is True and not private),
    )


def restore_private(api: _ApiSurface, root_id: str, child_id: str) -> None:
    """Bind the private tools of the rebuilt frame *child_id* again, from the registry.

    The target is the one the running call state below names, and it must still be the
    executable the call was made with; otherwise nothing is bound and the frame is lost
    (``frame_status``): its states never run without the tools they were pushed with.
    """
    stack = frame_stacks(api).snapshot(root_id)
    ids = [frame.conversation_id for frame in stack]
    if child_id not in ids or ids.index(child_id) == 0:
        return
    parent = stack[ids.index(child_id) - 1]
    peek = api.fsm_manager.peek_turn(parent.conversation_id)
    state = None if peek is None else parent.fsm_definition.states.get(peek[0])
    if state is None or state.call is None:
        return
    data = api.fsm_manager.copy_raw_context_data(parent.conversation_id) or {}
    record = data.get(state.call.result_key)
    if not is_running_in_mode(record, state.id, TARGET_MODE_FRAME) or (
        record.get("private") is not True
    ):
        return
    target = chosen_target(state.call, data)
    found = target and resolve_frame(api, parent.conversation_id, target)
    if found and found.template_identity == record.get("template_identity"):
        api.fsm_manager._bindings.bind(child_id, private=found.private)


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
    """What the pop of a program frame merges into its parent: the declared ``returns`` of a
    result that is ``ok``, and the final record, which also holds the frame's answer as
    ``value``."""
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
    opened = api.fsm_manager._bindings.frames.get(top.conversation_id)
    if opened is None:
        return FrameResult(Status.FAILED, Reason.RUN_LOST)
    if opened.failed is not None:
        return opened.failed
    peek = api.fsm_manager.peek_turn(top.conversation_id)
    end = FrameEnd(
        state_id="" if peek is None else peek[0],
        ended=ended,
        spent=spent,
        steps=api.fsm_manager.turn_budget_steps(top.conversation_id) or 0,
    )
    try:
        return opened.finish(_FrameView(api, root_id, top), end)
    except Exception as error:
        logger.warning(
            f"The verdict of the frame {top.conversation_id} failed: "
            f"{type(error).__name__}: {error}"
        )
        return opened.failure(error)
