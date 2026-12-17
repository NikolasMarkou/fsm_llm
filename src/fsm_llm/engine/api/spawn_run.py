"""The spawn part of ``settle``: start a ``call`` state's target as a run of its own.

The call executor (``engine/kinds/call.py``) DECIDES in Pass 1 or on arrival: for a ``call`` state
with ``spawn: true`` whose target is a frame it writes a ``running`` record of ``mode: spawn`` as
handler-only turn data, which rolls back with the turn, and starts nothing. ``settle`` (``calls.py``)
hands that record to this module after the commit. No frame is pushed and nothing is popped: the
child is a ROOT run (its own conversation tree and event log) that the ``Runner`` hosts, so the
depth-indexed stack fold and the rule that a pushed frame is never resumable (D-042 of plan 9ee64bbc)
are untouched.

Interface contract (``api`` is an ``API``, ``root_id`` its root conversation id):

- ``settle_spawn(api, root_id, frames, state, config, data, refuse) -> bool``: applies such a
  record at the top frame. ``True`` when it wrote a record (final, or the handle marker below);
  ``False`` when the conversation moved on (nothing written). In this order:

  1. Target, inputs and role are derived again from the PARENT's own definition and context, never
     from the record. A target that does not resolve (or resolves to a configured agent frame,
     which a spawned run cannot be), an input that is missing, and a role on a state of a PUSHED
     frame (the Runner reads a role from the root definition of the parent run) end the
     call with their reason and start nothing. A role on a call of the root frame is the ambient
     role of the child run: the runner is given the SITE (``spawn_site``) and derives it. Only the inputs the child's contract declares are
     handed over (a root run refuses any other; one WARNING names what is dropped).
  2. The host: the run context of the API holds a ``runner`` (the ``Runner`` that started the
     run). With none the call ends ``failed/push_failed`` with one WARNING: a spawn needs a host
     that owns the child's task or thread, and the engine owns none.
  3. The HANDLE of the child is minted here and written into the record first (the one write
     that makes a spawn idempotent), then ``runner.aspawn(...)`` starts the child under exactly
     that id. A record that already carries a ``handle`` (a settle that died or was cancelled
     after the marker) asks again with the SAME id: the runner accepts a child whose log already
     holds its ``run/start`` for this parent and target, and starts one only when the log holds
     nothing of that id, so a spawn happens at most once per entry of the state. This is the one
     place a marker does not mean ``run_lost``: the existence of the child is checkable in its
     log.
  4. ONE ``update_context`` writes the FINAL record ``{status: ok, state, mode: spawn, target,
     handle, ...}`` and, with ``handle_key``, the handle under that key. A refusal of the runner
     is its ``Reason`` as a final ``failed`` record (``push_failed``, ``unknown_target``,
     ``inputs_missing``, ``depth_refused``, ``run_lost``, ``budget_spent`` with
     ``shared_budget: "runs"``).
- ``spawn_site(api, frames, state_id, *, branch=None, needed=False) -> dict | None``: where a run
  is spawned from, ``{"state": id, "branch": index}``, when the Runner needs to read the parent's
  definition for it (*needed*: the state or branch wears a role or holds a graph; also when the
  root frame itself wears an ambient role, which the child then inherits), else ``None``.
- ``handed_inputs(state_id, target, resolved, inputs) -> dict``: the inputs a spawned run of
  *resolved* is handed (filtered as a frame's, declared names only, one WARNING for the rest).
- The Runner is duck-typed: ``await runner.aspawn(parent_handle, executable_id, inputs, *, handle,
  inbox, member, context[, site]) -> Reason | None`` (``None``: the child is accepted, its ``run/start``
  is in the log). A ``CancelledError`` (or any ``BaseException``) propagates and leaves the record
  ``running`` with its handle: the next entry asks again with the same id.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from fsm_llm.constants import new_spawned_handle
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import CallStateConfig, State
from fsm_llm.engine.kinds.call_inputs import (
    InputSide,
    call_inputs,
    filter_caller_inputs,
)
from fsm_llm.engine.kinds.call_records import chosen_target, final_record
from fsm_llm.engine.kinds.targets import TARGET_MODE_SPAWN, ResolvedTarget
from fsm_llm.logging import logger

from .primitive_run import frame_is_top

if TYPE_CHECKING:
    from .primitive_run import _Refuse
    from .stack import FSMStackFrame
    from .surface import _ApiSurface

__all__ = ["HANDLE", "handed_inputs", "settle_spawn", "spawn_site"]

#: The key a ``running`` spawn record carries once its child's id is minted (the marker).
HANDLE = "handle"


def spawn_site(
    api: _ApiSurface,
    frames: list[FSMStackFrame],
    state_id: str,
    *,
    branch: int | None = None,
    needed: bool = False,
) -> dict[str, Any] | None:
    """Where a run is spawned from, when its Runner must read the parent's definition for it."""
    worn = api.fsm_manager._ambient.get(frames[-1].conversation_id) is not None
    return {"state": state_id, "branch": branch} if needed or worn else None


def handed_inputs(
    state_id: str, target: str, resolved: ResolvedTarget, inputs: Mapping[str, Any]
) -> dict[str, Any]:
    """What a spawned run of *resolved* is handed of the evaluated *inputs*."""
    handed = filter_caller_inputs(
        inputs,
        side=InputSide.FRAME,
        source=f"FSM '{resolved.definition.name}'",
        definition=resolved.definition,
        outputs=(*resolved.outputs, *(resolved.returns or {}).values()),
        declared_inputs=resolved.inputs,
    )
    # a run takes the inputs its contract declares and no other (a pushed frame keeps any data it
    # is handed in its context, a root run refuses an undeclared key)
    undeclared = sorted(set(handed) - set(resolved.inputs))
    if undeclared:
        logger.warning(
            f"State {state_id!r}: {target!r} declares no input {undeclared}: "
            "not handed to the spawned run"
        )
        handed = {k: v for k, v in handed.items() if k in resolved.inputs}
    return handed


# DECISION plan-2026-12-16T004830-b437dce8/D-001
# A spawned child is a ROOT run that the `Runner` hosts, never a pushed frame and never a task or
# thread of the engine. Do NOT push it as a frame (D-042 of plan 9ee64bbc: a pushed child is not
# resumable and the stack fold is depth-indexed), do NOT start a thread or task here (the engine
# owns none: only the Runner, a host object, does), do NOT hold a lock, the settle mark included,
# across `aspawn` beyond what `settle` already holds (a child start is a model call and a log
# write), do NOT take the target, inputs or member from the record (a forged `call_result` would
# start whatever it names: derive them from the parent's own definition and context), do NOT
# mint a second handle for a record that already has one (a retry would start a second child),
# and do NOT merge `returns` here (nothing exists yet: a `wait` joins the child). See D-001.
async def settle_spawn(
    api: _ApiSurface,
    root_id: str,
    frames: list[FSMStackFrame],
    state: State,
    config: CallStateConfig,
    data: Mapping[str, Any],
    refuse: _Refuse,
) -> bool:
    """Apply the spawn request at the top of the stack (see the module docstring)."""
    top = frames[-1]
    key = config.result_key
    record = data[key]
    target = chosen_target(config, data)
    resolver = api._targets
    resolved: ResolvedTarget | None = (
        None
        if resolver is None or target is None
        else resolver.resolve_target(target, conversation_id=top.conversation_id)
    )

    async def end(reason: Reason, **extra: Any) -> bool:
        await refuse(api, root_id, state.id, config, reason, target, resolved, extra)
        return True

    if state.role is not None and len(frames) > 1:
        return await end(
            Reason.PUSH_FAILED
        )  # the Runner reads a role of the root frame only
    if target is None or resolved is None:
        return await end(Reason.UNKNOWN_TARGET)
    if resolved.program is not None:
        return await end(Reason.PUSH_FAILED)  # a configured agent frame is not a run
    inputs = call_inputs(config, data, copy_values=True)
    if inputs is None:
        return await end(Reason.INPUTS_MISSING)
    context = getattr(api, "_context", None)
    runner = getattr(context, "runner", None)
    if runner is None:
        logger.warning(
            f"Call state {state.id!r} spawns {target!r} but this run has no Runner: a spawned "
            "run needs a host that owns it (start the run through a Runner)"
        )
        return await end(Reason.PUSH_FAILED)
    handed = handed_inputs(state.id, target, resolved, inputs)
    site = spawn_site(api, frames, state.id, needed=state.role is not None)

    handle = record.get(HANDLE)
    if not isinstance(handle, str) or not handle:
        if not frame_is_top(api, root_id, top, state.id):
            return False  # the conversation moved on: the next settle looks again
        handle = new_spawned_handle()
        # the marker: from here on a retry asks for THIS id, never a second child
        api.update_context(root_id, {key: {**record, HANDLE: handle}})
    reason = await runner.aspawn(
        root_id,
        target,
        handed,
        handle=handle,
        inbox=[{"notice": e.notice, "payload": e.payload} for e in config.inbox],
        member=config.member,
        context=context,
        **({} if site is None else {"site": site}),
    )
    # a refusal and a success are both written to the top frame, and the ask was awaited
    if not frame_is_top(api, root_id, top, state.id):
        logger.warning(
            f"Call state {state.id!r}: the conversation moved on while {target!r} started; "
            "the record is not written (the next entry asks again with the same id)"
        )
        return False
    if reason is not None:
        return await end(
            reason,
            **({"shared_budget": "runs"} if reason is Reason.BUDGET_SPENT else {}),
        )
    final = final_record(
        state.id,
        Status.OK,
        None,
        target,
        resolved.template_identity,
        resolved.instance_identity,
    )
    final.update(mode=TARGET_MODE_SPAWN, handle=handle)
    if config.member is not None:
        final["member"] = config.member
    merged = {} if config.handle_key is None else {config.handle_key: handle}
    api.update_context(root_id, {**merged, key: final})
    return True
