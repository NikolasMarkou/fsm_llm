"""Role frames: the role of a ``call`` state travels with the frame it pushes.

A ``call`` state that wears a role and whose target is a frame (a graph, a built-in pattern with
a frame program, a configured agent) runs that frame under an AMBIENT role (``engine.roles``
``AmbientRole``, design record ``docs/agents_in_fsm.md``): its persona and instructions are a
``<role>`` section of the Pass-2 prompt of every conversation state of the frame that has no role
of its own, its ``model`` is the default connection of the frame, its ``tools`` narrow the names the
frame can resolve (``narrow_scope``, never wider), its ``approval`` names a host approver asked in
addition to the ``API``'s for a tool call inside the frame (``frames.approvers_of``) and its ``max_seconds`` narrows the budget of
the frame, never widening it. A role is a claim: the host ``RoleCatalog`` is the authority and an
ambient role grants nothing.

Interface contract (module private to ``engine/api``; callers: ``call_push`` for the push and
``forks`` for the frames ``fork`` and ``resume`` rebuild):

- ``ambient_for_call(api, parent_id, parent_definition, state) -> AmbientRole | None``: when
  *state* wears no role, the ambient role of the parent frame handed on (``None`` for a frame with
  none), so a nested call never runs wider than the frame that made it. Otherwise the role is read from *parent_definition* (the PARENT's own
  roles table, never a record and never the child's), looked up in ``api._roles`` and composed
  with the ambient role of the parent frame (``AmbientRole`` of the enclosing role frame: tools
  intersect, its approvers stay). ``FSMError`` when the role cannot be served.
- ``ambient_below(api, parent_id) -> AmbientRole | None``: what a frame pushed on top of
  *parent_id* by anything but a ``call`` state (``API.push_fsm``) takes: the parent frame's own
  ambient role without its budget, ``None`` for a frame with none.
- ``restore_ambient(api, root_id, child_id)``: re-derive the ambient role of a frame a restore
  rebuilt, from the call state of the frame below it while that state holds a ``running`` frame
  request (the same rule ``settle`` pushes by); any other frame takes ``ambient_below``. A frame
  under a call state with no role and no role frame gets none. ``FSMError`` (the restore fails
  closed) when the role cannot be served.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from fsm_llm.core.definitions import FSMDefinition, FSMError, State
from fsm_llm.core.state_kinds import kind_of
from fsm_llm.engine.kinds.call_records import is_running_in_mode
from fsm_llm.engine.kinds.targets import TARGET_MODE_FRAME
from fsm_llm.engine.roles import AmbientRole, ambient_role

if TYPE_CHECKING:
    from .surface import _ApiSurface

__all__ = ["ambient_below", "ambient_for_call", "restore_ambient"]


def ambient_below(api: _ApiSurface, parent_id: str) -> AmbientRole | None:
    """The ambient role a frame pushed on top of *parent_id* inherits (see the module docstring)."""
    outer = api.fsm_manager._bindings.ambient.get(parent_id)
    return None if outer is None else replace(outer, max_seconds=None)


def ambient_for_call(
    api: _ApiSurface, parent_id: str, parent_definition: FSMDefinition, state: State
) -> AmbientRole | None:
    """The ambient role of the frame the call *state* of frame *parent_id* pushes (see the module
    docstring)."""
    outer = api.fsm_manager._bindings.ambient.get(parent_id)
    if state.role is None:
        # a call that wears no role inside a role frame hands that frame's role on (never wider)
        return ambient_below(api, parent_id)
    role = parent_definition.roles.get(state.role)
    if role is None:  # the loader refuses it; never fall back silently
        raise FSMError(
            f"state '{state.id}' names role '{state.role}', which the roles table does not hold",
            {"state_id": state.id, "role": state.role},
        )
    return ambient_role(state.role, role, api._roles, outer)


def restore_ambient(api: _ApiSurface, root_id: str, child_id: str) -> None:
    """Re-derive the ambient role of the rebuilt frame *child_id* (see the module docstring)."""
    with api._stack_lock:
        stack = list(api.conversation_stacks.get(root_id) or ())
    ids = [frame.conversation_id for frame in stack]
    if child_id not in ids or ids.index(child_id) == 0:
        return
    parent = stack[ids.index(child_id) - 1]
    peek = api.fsm_manager.peek_turn(parent.conversation_id)
    if peek is None:
        return
    state = parent.fsm_definition.states.get(peek[0])
    config = state.call if state is not None and kind_of(state).name == "call" else None
    ambient = ambient_below(api, parent.conversation_id)
    if state is not None and config is not None:
        data = api.fsm_manager.copy_raw_context_data(parent.conversation_id) or {}
        if is_running_in_mode(data.get(config.result_key), state.id, TARGET_MODE_FRAME):
            ambient = ambient_for_call(
                api, parent.conversation_id, parent.fsm_definition, state
            )
    if ambient is not None:
        api.fsm_manager._bindings.bind(child_id, ambient=ambient)
