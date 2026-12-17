"""The push side of ``settle``: the frame request of a ``call`` state.

Moved out of ``calls.py`` (plan b437dce8 step 2, a pure move: no body changed) so ``calls.py``
keeps the pop side, the settle loop and the marks. ``calls._round`` calls ``_try_push``;
``_try_push`` decides which kind applies in place (``parallel_run.py``, ``notices.py``,
``primitive_run.py``) and which kind pushes a frame (``_push_plan``). The contract of ``settle``
is in ``calls.py``.

Interface contract (module private to ``engine/api``; callers: ``calls.py`` only):

- ``_SETTLED_KINDS``: the state kinds whose records ``settle`` applies.
- ``_settled_state(frame, state_id)``: the state of that id when its kind is settled, else ``None``.
- ``_try_push(api, root_id, frames, state_id, greetings) -> bool``: ``True`` when the stack or a
  record changed; the greeting of a pushed child is appended to ``greetings``.
- ``_refuse(api, root_id, state_id, config, reason, target, resolved)``: writes the FINAL
  ``failed`` record of a call that cannot run, through ``update_context``; *extra* adds keys to
  it (a push or a spawn refused by the run ledger says ``shared_budget: runs``).
- A ``call`` state that evaluates a graph value is applied by ``eval_run.push_eval``, which
  pushes through ``_push_plan``. A frame pushed from inside an evaluated graph inherits its
  ``EvalScope``; a target outside the scope's allow-list resolves to nothing, and a ``spawn``
  from inside one is refused ``push_failed``.
- The frame of a ``call`` state is one child run: it is charged on the run ledger of the API's
  context (``RunBudget.max_runs``) before it is pushed, and a refused charge ends the call
  ``failed/budget_spent``.
"""

from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Any

from fsm_llm.constants import DEFAULT_MAX_STACK_DEPTH
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import (
    CallStateConfig,
    FSMError,
    LLMResponseError,
    RunBudgetExceededError,
    State,
)
from fsm_llm.core.state_kinds import kind_of
from fsm_llm.engine.kinds.call_inputs import (
    InputSide,
    call_inputs,
    filter_caller_inputs,
)
from fsm_llm.engine.kinds.call_records import (
    chosen_target,
    final_record,
    is_running_in_mode,
    record_belongs,
)
from fsm_llm.engine.kinds.frames import PushPlan
from fsm_llm.engine.kinds.targets import (
    TARGET_MODE_FRAME,
    TARGET_MODE_PRIMITIVE,
    TARGET_MODE_SPAWN,
    EvalScope,
    ResolvedPrimitive,
    ResolvedTarget,
    tighter,
)
from fsm_llm.engine.roles import AmbientRole
from fsm_llm.llm.failures import reason_of_llm_error
from fsm_llm.logging import logger

from .eval_run import push_eval
from .frames import (
    bind_frame,
    plan_frame,
)
from .notices import settle_wait
from .parallel_run import settle_parallel
from .primitive_run import frame_is_top, settle_primitive
from .role_frames import ambient_for_call
from .spawn_run import settle_spawn

if TYPE_CHECKING:
    from .stack import FSMStackFrame
    from .surface import _ApiSurface

#: The state kinds whose records settle applies (``parallel`` and ``wait`` never push a frame:
#: ``parallel_run.py``, ``notices.py``).
_SETTLED_KINDS = frozenset({"call", "parallel", "wait"})


def _settled_state(frame: FSMStackFrame, state_id: str) -> State | None:
    state = frame.fsm_definition.states.get(state_id)
    if state is not None and kind_of(state).name in _SETTLED_KINDS:
        return state
    return None


def _charge_child_run(api: _ApiSurface) -> bool:
    """Count one child run on the run ledger of the API's context (``RunContext.budget``, or
    the ``run_ledger`` a leg's view of its context carries); False when ``max_runs`` is spent."""
    context = getattr(api, "_context", None)
    ledger = getattr(context, "run_ledger", None) or getattr(context, "budget", None)
    if ledger is None:
        return True
    try:
        ledger.charge_run()
    except RunBudgetExceededError:
        return False
    return True


def _is_unknown_mode(record: Any, state_id: str) -> bool:
    """A ``running`` record of this state whose ``mode`` is none of ``frame``, ``primitive`` and
    ``spawn`` (a handler, an older snapshot, a ``delegated`` record of a version that had that
    mode)."""
    modes = (TARGET_MODE_FRAME, TARGET_MODE_PRIMITIVE, TARGET_MODE_SPAWN)
    return (
        record_belongs(record, state_id)
        and record.get("status") == Status.RUNNING.value
        and record.get("mode") not in modes
    )


async def _try_push(
    api: _ApiSurface,
    root_id: str,
    frames: list[FSMStackFrame],
    state_id: str,
    greetings: list[str],
) -> bool:
    top = frames[-1]
    state = _settled_state(top, state_id)
    if state is None:
        return False
    kind = kind_of(state).name
    if kind == "parallel":
        # tools applied in place after the commit, once, never pushed (plan e2f26d0e step 9)
        data = api.fsm_manager.copy_raw_context_data(top.conversation_id) or {}
        assert state.parallel is not None  # kind_of read it
        return await settle_parallel(api, root_id, frames, state, state.parallel, data)
    if kind == "wait":
        # a queued notice taken in place after the commit, never pushed (plan 9ee64bbc step 9)
        data = api.fsm_manager.copy_raw_context_data(top.conversation_id) or {}
        assert state.wait is not None  # kind_of read it
        return await settle_wait(api, root_id, frames, state, state.wait, data)
    config = state.call
    if config is None:
        return False
    data = api.fsm_manager.copy_raw_context_data(top.conversation_id) or {}
    record = data.get(config.result_key)
    if not is_running_in_mode(record, state_id, TARGET_MODE_FRAME):
        if is_running_in_mode(record, state_id, TARGET_MODE_PRIMITIVE):
            # a tool: applied in place after the commit, once, never pushed (plan 31d45e86)
            return await settle_primitive(
                api, root_id, frames, state, config, data, _refuse
            )
        if is_running_in_mode(record, state_id, TARGET_MODE_SPAWN):
            # a run of its own under the Runner, started once after the commit (plan b437dce8
            # step 11, D-001): never pushed, never popped
            manager = api.fsm_manager
            ambient = manager._ambient.get(top.conversation_id)
            if (ambient is not None and len(frames) > 1) or (
                top.conversation_id in manager._eval_scopes
            ):
                # a root run of its own would shed the allow-list of an evaluated graph, and the
                # Runner derives a child's role from the ROOT definition of its spawner, so it
                # cannot hand on the narrowing and approvers of a pushed role frame
                logger.warning(
                    f"State '{state_id}' spawns from inside a role frame or an evaluated graph, "
                    "which a spawned run cannot carry"
                )
                await _refuse(
                    api,
                    root_id,
                    state_id,
                    config,
                    Reason.PUSH_FAILED,
                    chosen_target(config, data),
                    None,
                )
                return True
            return await settle_spawn(
                api, root_id, frames, state, config, data, _refuse
            )
        if _is_unknown_mode(record, state_id):
            # no host of another mode exists (delegated mode was removed): fail, never wait forever
            target = chosen_target(config, data)
            await _refuse(
                api, root_id, state_id, config, Reason.UNKNOWN_TARGET, target, None
            )
            return True
        return False
    # Everything below comes from the parent's own definition and context, never the record.
    if config.eval is not None:
        return await push_eval(
            api,
            root_id,
            frames,
            state,
            config,
            data,
            record,
            greetings,
            _push_plan,
            _charge_child_run,
            _refuse,
        )
    target = chosen_target(config, data)
    if target is None:
        await _refuse(api, root_id, state_id, config, Reason.UNKNOWN_TARGET, None, None)
        return True
    resolver = api._targets
    bound = api.fsm_manager._eval_scopes.get(top.conversation_id)
    resolved: ResolvedTarget | None = (
        None
        # under an evaluated graph a frame outside its allow-list is no target
        if resolver is None or (bound is not None and target not in bound.allow)
        else resolver.resolve_target(target, conversation_id=top.conversation_id)
    )
    if resolved is None:
        await _refuse(
            api, root_id, state_id, config, Reason.UNKNOWN_TARGET, target, None
        )
        return True
    # the request was marked from the lookup of the turn: a frame the mark does not describe
    # (the registry changed in between) would be taken for another kind after a restart
    if (record.get("program") is True) != (resolved.program is not None):
        await _refuse(
            api, root_id, state_id, config, Reason.PUSH_FAILED, target, resolved
        )
        return True
    inputs = call_inputs(config, data, copy_values=True)
    if inputs is None:
        await _refuse(
            api, root_id, state_id, config, Reason.INPUTS_MISSING, target, resolved
        )
        return True

    async def refuse(reason: Reason) -> None:
        await _refuse(api, root_id, state_id, config, reason, target, resolved)

    if resolved.program is None:
        plan = PushPlan(
            resolved.definition,
            inputs,
            config.max_steps,
            config.max_seconds,
            outputs=(*resolved.outputs, *(resolved.returns or {}).values()),
            declared_inputs=resolved.inputs,
        )
    else:
        planned = plan_frame(api, resolved, inputs, config, state_id)
        if isinstance(planned, Reason):
            await refuse(planned)
            return True
        resolved, plan = planned
    # DECISION plan-2026-12-16T004830-b437dce8/D-028
    # The role is read from the PARENT's own call state here, at every push, and never from the
    # record (a forged `call_result` selects nothing). A frame is never pushed with the role
    # dropped: a role the host catalog cannot serve ends `failed/push_failed`. Do NOT keep the role
    # on the record or in a snapshot, and do NOT widen the frame with it: it only narrows.
    try:
        ambient = ambient_for_call(api, top.conversation_id, top.fsm_definition, state)
    except (FSMError, ValueError) as error:
        logger.warning(
            f"State '{state_id}' wears a role its frame cannot take: "
            f"{type(error).__name__}: {error}"
        )
        await refuse(Reason.PUSH_FAILED)
        return True
    if ambient is not None:
        plan = replace(plan, max_seconds=tighter(plan.max_seconds, ambient.max_seconds))
    # a push the depth bound refuses charges nothing: `_push_plan` writes that refusal
    if len(frames) < DEFAULT_MAX_STACK_DEPTH and not _charge_child_run(api):
        spent = {"shared_budget": "runs"}
        await _refuse(
            api, root_id, state_id, config, Reason.BUDGET_SPENT, target, resolved, spent
        )
        return True
    return await _push_plan(
        api,
        root_id,
        frames,
        state,
        plan,
        resolved,
        refuse,
        greetings,
        preserve_history=config.preserve_history,
        ambient=ambient,
    )


async def _push_plan(
    api: _ApiSurface,
    root_id: str,
    frames: list[FSMStackFrame],
    state: State,
    plan: PushPlan,
    resolved: ResolvedTarget | None,
    refuse: Callable[[Reason], Awaitable[None]],
    greetings: list[str],
    *,
    preserve_history: bool = False,
    ambient: AmbientRole | None = None,
    bound: EvalScope | None = None,
) -> bool:
    """The push of a frame: the stack bound, ``apush_fsm`` with ONLY the data of
    ``plan.inputs`` (``filter_caller_inputs``) over the seed of a program frame and
    ``inherit_context=False``, the marks. ``preserve_history`` is the call
    form's flag, handed to the push as ``push_fsm(preserve_history=)`` takes it (the caller's
    exchanges become the child's history; they are no inputs, so the input filter never sees
    them). ``ambient`` is the role of the call state (``role_frames.py``), kept under the
    child's id BEFORE the child starts so its greeting speaks under it. ``bound`` is the scope of
    an evaluated graph value (``eval_run.py``), kept the same way; with none, a frame pushed from
    inside an evaluated graph inherits that graph's scope. ``True`` when the stack or the record
    changed; a refusal is written by ``refuse``, except one that comes after the greeting was
    awaited and finds another frame on top: nothing is written, ``False``."""
    top = frames[-1]
    if len(frames) >= DEFAULT_MAX_STACK_DEPTH:
        await refuse(Reason.DEPTH_REFUSED)
        return True
    outer = api.fsm_manager._eval_scopes.get(top.conversation_id)
    if bound is None and outer is not None:
        bound = outer.inherited()
    handed = filter_caller_inputs(
        plan.inputs,
        side=InputSide.FRAME,
        source=f"FSM '{plan.definition.name}'",
        definition=plan.definition,
        outputs=plan.outputs,
        declared_inputs=plan.declared_inputs,
    )
    child, handed = bind_frame(api, plan.frame, handed)
    if ambient is not None or bound is not None:
        child = child or str(
            uuid.uuid4()
        )  # an id the tables can hold before the child starts
        if ambient is not None:
            api.fsm_manager._ambient[child] = ambient
        if bound is not None:
            api.fsm_manager._eval_scopes[child] = bound
    pushed = False
    try:
        # `_apush` for a frame whose id is already chosen: a host may override the public
        # `apush_fsm` with its public parameters, so it is never handed a private keyword
        push: Any = (
            api.apush_fsm if child is None else partial(api._apush, child_id=child)
        )
        greeting = await push(
            root_id,
            plan.definition,
            context_to_pass=handed,
            preserve_history=preserve_history,
            inherit_context=False,
            max_steps=plan.max_steps,
            max_seconds=plan.max_seconds,
        )
        pushed = True
    except LLMResponseError as error:
        # the push rolled itself back (D-020): an outage of the greeting is a final `failed`
        # record, so the failure edge fires on the next turn (D-026 (6)); it is not asked again
        return await _refused_push(
            api, root_id, top, state, refuse, reason_of_llm_error(error)
        )
    except (FSMError, ValueError) as error:
        logger.warning(
            f"State '{state.id}' could not push its child: "
            f"{type(error).__name__}: {error}"
        )
        return await _refused_push(api, root_id, top, state, refuse, Reason.PUSH_FAILED)
    finally:
        if child is not None and not pushed:
            api.fsm_manager._frames.pop(child, None)
            api.fsm_manager._ambient.pop(child, None)
            api.fsm_manager._eval_scopes.pop(child, None)
    if plan.frame is not None and child is not None:
        api.fsm_manager._exempt_turn_seconds(child, plan.frame.seconds_exempt)
    if greeting:
        greetings.append(greeting)
    if resolved is not None:
        with api._stack_lock:
            child_id = api.conversation_stacks[root_id][-1].conversation_id
            api._call_marks.pushed[child_id] = resolved
    return True


async def _refused_push(
    api: _ApiSurface,
    root_id: str,
    top: FSMStackFrame,
    state: State,
    refuse: Callable[[Reason], Awaitable[None]],
    reason: Reason,
) -> bool:
    """End a push that failed, unless a frame was pushed on top while its greeting was awaited:
    the record would land in that frame, so it stays ``running`` and a later entry asks again."""
    if not frame_is_top(api, root_id, top, state.id):
        logger.warning(
            f"State '{state.id}': the conversation moved on while its child was pushed; "
            "the refusal is not written"
        )
        return False
    await refuse(reason)
    return True


async def _refuse(
    api: _ApiSurface,
    root_id: str,
    state_id: str,
    config: CallStateConfig,
    reason: Reason,
    target: str | None,
    resolved: ResolvedTarget | ResolvedPrimitive | None,
    extra: Mapping[str, Any] | None = None,
) -> None:
    """Write the FINAL ``failed`` record of a call settle cannot run (through ``update_context``,
    so the log holds it like any context write); the failure edge fires on the next turn."""
    final = final_record(
        state_id,
        Status.FAILED,
        reason,
        target,
        None if resolved is None else resolved.template_identity,
        getattr(resolved, "instance_identity", None),  # a primitive has none
    )
    final.update(extra or {})
    api.update_context(root_id, {config.result_key: final})
