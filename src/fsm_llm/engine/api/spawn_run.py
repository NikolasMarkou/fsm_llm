"""The spawn part of ``settle``: start a ``call`` state's target as a run of its own.

For a ``call`` state with ``spawn: true`` the executor only DECIDES (a ``running`` record of
``mode: spawn``); ``settle`` hands that record here after the commit. No frame is pushed and
nothing is popped: the child is a ROOT run (its own conversation tree and event log) that the
``Runner`` hosts.

The handle of the child is minted here and written into the record BEFORE ``runner.aspawn_all``;
a record that already carries a handle asks again with the SAME id, so a spawn happens at
most once per entry of the state. This is the one place a marker does not mean ``run_lost``:
the existence of the child is checkable in its log.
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

from .frames import resolve_frame
from .settle_site import SettleSite

if TYPE_CHECKING:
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
    """Where a run is spawned from, ``{"state": id, "branch": index}``, when its Runner must
    read the parent's definition for it: *needed* (the state or branch wears a role or holds
    a graph), or the frame wears an ambient role, which the child inherits. Else ``None``."""
    worn = api.fsm_manager._bindings.ambient.get(frames[-1].conversation_id) is not None
    return {"state": state_id, "branch": branch} if needed or worn else None


def handed_inputs(
    state_id: str, target: str, resolved: ResolvedTarget, inputs: Mapping[str, Any]
) -> dict[str, Any]:
    """What a spawned run of *resolved* is handed of the evaluated *inputs*: filtered as a
    frame's, then only the names its contract declares (one WARNING names the rest)."""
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


# A spawned child is a root run the Runner hosts, never a frame, task or thread of the engine; derive it from the parent's definition, mint one handle per record, merge no returns.
async def settle_spawn(
    api: _ApiSurface,
    root_id: str,
    frames: list[FSMStackFrame],
    state: State,
    config: CallStateConfig,
    data: Mapping[str, Any],
) -> bool:
    """Apply the spawn request at the top of the stack; True when it wrote a record (final, or
    the handle marker).

    In order:

    1. Target, inputs and role are derived again from the parent's own definition and
       context. A role on a state of a PUSHED frame or a configured agent frame as the
       target ends the call ``push_failed``; a target that does not resolve
       ``unknown_target``; a missing input ``inputs_missing``.
    2. With no ``runner`` on the run context of the API the call ends ``push_failed``: a
       spawn needs a host that owns the child.
    3. The handle marker, then ``runner.aspawn_all`` (``None`` when the child is accepted, else
       the ``Reason`` of the refusal).
    4. ONE write of the final record and, with ``handle_key``, the handle under that key.
       No returns are merged.
    """
    top = frames[-1]
    write_to = SettleSite(api, root_id, top, state.id, config.result_key)
    record = data[config.result_key]
    target = chosen_target(config, data)
    resolved: ResolvedTarget | None = (
        None if target is None else resolve_frame(api, top.conversation_id, target)
    )

    def end(reason: Reason) -> bool:
        return write_to.refuse(reason, target, resolved)

    if state.role is not None and len(frames) > 1:
        return end(Reason.PUSH_FAILED)  # the Runner reads a role of the root frame only
    if target is None or resolved is None:
        return end(Reason.UNKNOWN_TARGET)
    if resolved.program is not None:
        return end(Reason.PUSH_FAILED)  # a configured agent frame is not a run
    inputs = call_inputs(config, data, copy_values=True)
    if inputs is None:
        return end(Reason.INPUTS_MISSING)
    context = getattr(api, "_context", None)
    runner = getattr(context, "runner", None)
    if runner is None:
        logger.warning(
            f"Call state {state.id!r} spawns {target!r} but this run has no Runner: a spawned "
            "run needs a host that owns it (start the run through a Runner)"
        )
        return end(Reason.PUSH_FAILED)
    handed = handed_inputs(state.id, target, resolved, inputs)
    site = spawn_site(api, frames, state.id, needed=state.role is not None)

    handle = record.get(HANDLE)
    if not isinstance(handle, str) or not handle:
        handle = new_spawned_handle()
        # the marker: from here on a retry asks for THIS id, never a second child
        if not write_to.write_marker(record, **{HANDLE: handle}):
            return False  # the conversation moved on: the next settle looks again
    request = {
        "target": target,
        "inputs": handed,
        "handle": handle,
        "site": site,
        "inbox": [{"notice": e.notice, "payload": e.payload} for e in config.inbox],
        "member": config.member,
    }
    (reason,) = await runner.aspawn_all(root_id, [request], context=context)
    # a refusal and a success are both written to the top frame, and the ask was awaited
    if not write_to.is_top():
        logger.warning(
            f"Call state {state.id!r}: the conversation moved on while {target!r} started; "
            "the record is not written (the next entry asks again with the same id)"
        )
        return False
    if reason is not None:
        return end(reason)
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
    return write_to.write_final(final, merged)
