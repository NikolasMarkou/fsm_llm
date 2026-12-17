"""What the open frames of one pipeline carry beside their conversations.

A frame may hold a program (``OpenFrame``), an ambient role (``AmbientRole``) and the bound of an
evaluated graph (``EvalScope``). ``FrameBindings`` owns the three tables, so what a frame may
resolve and what goes with it when its conversation is gone are decided in one place.
``MessagePipeline`` owns one instance; ``engine/api`` reaches it through the manager.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .frames import OpenFrame, admitted
from .primitives import ToolSource, frame_targets, narrow_scope
from .targets import EvalScope, TargetResolver

if TYPE_CHECKING:
    from fsm_llm.engine.roles import AmbientRole

__all__ = ["FrameBindings"]


class FrameBindings:
    """The bindings of the open frames of one pipeline, by conversation id.

    Interface contract: ``bind`` writes what it is given and touches nothing else; ``drop``
    removes all three bindings of an id and never raises (an unknown id is a no-op). The three
    tables are attributes for reading; write them through ``bind`` and ``drop``. No lock is taken:
    each write is one dict operation on an id that only its own push, restore or cleanup names.
    """

    def __init__(self) -> None:
        #: The program frames: what a ``call`` target with its own tools carries.
        self.frames: dict[str, OpenFrame] = {}
        #: The ambient role of a frame pushed by a ``call`` state that wears a role (or inside
        #: one). Empty for every definition with no role on a call: the hot paths test it first.
        self.ambient: dict[str, AmbientRole] = {}
        #: The bound of a frame that runs an evaluated graph value or was pushed from inside one.
        self.eval_scopes: dict[str, EvalScope] = {}

    def bind(
        self,
        conversation_id: str,
        *,
        frame: OpenFrame | None = None,
        ambient: AmbientRole | None = None,
        scope: EvalScope | None = None,
    ) -> None:
        """Keep the given bindings under *conversation_id*; ``None`` leaves that table alone."""
        if frame is not None:
            self.frames[conversation_id] = frame
        if ambient is not None:
            self.ambient[conversation_id] = ambient
        if scope is not None:
            self.eval_scopes[conversation_id] = scope

    def drop(self, conversation_id: str) -> None:
        """Forget every binding of *conversation_id* (its conversation is gone or never came)."""
        self.frames.pop(conversation_id, None)
        self.ambient.pop(conversation_id, None)
        self.eval_scopes.pop(conversation_id, None)

    def scope_for(
        self,
        conversation_id: str,
        targets: TargetResolver | None,
        tools: ToolSource | None,
    ) -> tuple[Any, ToolSource | None]:
        """The resolver and the tool source of the states of *conversation_id*.

        A program frame's own tools and no other target, else *targets* and *tools* (the
        pipeline's); narrowed to the tool names of the ambient role of the frame when it names
        some, and to the allow-list (tools AND executables) of the evaluated graph the frame runs
        under (never widened). Both bound the HOST tools: a program's own step stays when every
        host tool it runs is allowed.
        """
        frame = self.frames.get(conversation_id)
        if frame is None:
            scope = targets, tools
        else:
            scope = frame_targets(frame.tools), frame.tools
        ambient = self.ambient.get(conversation_id) if self.ambient else None
        if ambient is not None and ambient.tools is not None:
            scope = narrow_scope(*scope, admitted(frame, ambient.tools))
        bound = self.eval_scopes.get(conversation_id) if self.eval_scopes else None
        if bound is not None:
            scope = narrow_scope(*scope, admitted(frame, bound.allow), frames=True)
        return scope
