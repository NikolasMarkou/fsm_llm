"""Role frames: the role of a ``call`` state travels with the frame it pushes.

A ``call`` state that wears a role and whose target is a frame runs that frame under an AMBIENT
role (``engine.roles.AmbientRole``): persona and instructions for the conversation states of
the frame that have no role of their own, the default ``model`` connection, ``tools`` that
narrow the names the frame can resolve, an ``approval`` asked in addition to the ``API``'s and
a ``max_seconds`` that narrows the frame's budget. Nothing here widens, and a role grants
nothing: the host ``RoleCatalog`` is the authority. A role is read from the PARENT's own roles
table at the push and derived again at a restore, never from a record, a snapshot or the log.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from fsm_llm.core.definitions import FSMDefinition, FSMError, State
from fsm_llm.core.state_kinds import kind_of
from fsm_llm.engine.kinds.call_records import is_running_in_mode
from fsm_llm.engine.kinds.targets import TARGET_MODE_FRAME
from fsm_llm.engine.roles import AmbientRole, ambient_role

from .frame_stacks import frame_stacks

if TYPE_CHECKING:
    from .stack import FSMStackFrame
    from .surface import _ApiSurface

__all__ = [
    "ambient_below",
    "ambient_for_call",
    "ambient_for_role",
    "calling_state",
    "restore_ambient",
]


def ambient_below(api: _ApiSurface, parent_id: str) -> AmbientRole | None:
    """What a frame pushed on top of *parent_id* by anything but a ``call`` state takes: the
    parent frame's own ambient role without its budget, ``None`` for a frame with none."""
    outer = api.fsm_manager._bindings.ambient.get(parent_id)
    return None if outer is None else replace(outer, max_seconds=None)


def ambient_for_role(
    api: _ApiSurface,
    parent_id: str,
    parent_definition: FSMDefinition,
    role_name: str | None,
) -> AmbientRole | None:
    """The ambient role a frame pushed under *role_name* from frame *parent_id* carries.

    With no role name the ambient role of the parent frame is handed on, so a nested call
    never runs wider than the frame that made it. Otherwise the role is read from
    *parent_definition*, looked up in the API's ``RoleCatalog`` and composed with the ambient
    role of the parent frame (tools intersect, its approvers stay). ``FSMError`` when the role
    cannot be served. The one derivation, shared by a ``call`` state and a ``parallel`` branch.
    """
    outer = api.fsm_manager._bindings.ambient.get(parent_id)
    if role_name is None:
        # nothing wears a role here: a nesting hands the frame's own role on (never wider)
        return ambient_below(api, parent_id)
    role = parent_definition.roles.get(role_name)
    if role is None:  # the loader refuses it; never fall back silently
        raise FSMError(
            f"role '{role_name}' is not in the roles table",
            {"role": role_name},
        )
    return ambient_role(role_name, role, api._roles, outer)


def ambient_for_call(
    api: _ApiSurface, parent_id: str, parent_definition: FSMDefinition, state: State
) -> AmbientRole | None:
    """The ambient role of the frame the call *state* of frame *parent_id* pushes
    (``ambient_for_role`` of the role the state wears)."""
    return ambient_for_role(api, parent_id, parent_definition, state.role)


def calling_state(
    api: _ApiSurface, root_id: str, child_id: str
) -> tuple[FSMStackFrame, FSMStackFrame, State | None] | None:
    """The rebuilt frame *child_id*, the frame below it and the ``call`` state that one rests in
    (``None`` for a state of another kind); ``None`` for a root or a frame that is gone."""
    stack = frame_stacks(api).snapshot(root_id)
    ids = [frame.conversation_id for frame in stack]
    if child_id not in ids or ids.index(child_id) == 0:
        return None
    index = ids.index(child_id)
    child, parent = stack[index], stack[index - 1]
    peek = api.fsm_manager.peek_turn(parent.conversation_id)
    if peek is None:
        return None
    state = parent.fsm_definition.states.get(peek[0])
    is_call = state is not None and kind_of(state).name == "call"
    return child, parent, state if is_call else None


def restore_ambient(api: _ApiSurface, root_id: str, child_id: str) -> None:
    """Re-derive the ambient role of the rebuilt frame *child_id*.

    From the call state of the frame below it while that state holds a ``running`` frame
    request (the same rule ``settle`` pushes by); any other frame takes ``ambient_below``.
    ``FSMError`` (the restore fails closed) when the role cannot be served.
    """
    below = calling_state(api, root_id, child_id)
    if below is None:
        return
    _child, parent, state = below
    config = None if state is None else state.call
    ambient = ambient_below(api, parent.conversation_id)
    if state is not None and config is not None:
        data = api.fsm_manager.copy_raw_context_data(parent.conversation_id) or {}
        if is_running_in_mode(data.get(config.result_key), state.id, TARGET_MODE_FRAME):
            ambient = ambient_for_call(
                api, parent.conversation_id, parent.fsm_definition, state
            )
    if ambient is not None:
        api.fsm_manager._bindings.bind(child_id, ambient=ambient)
