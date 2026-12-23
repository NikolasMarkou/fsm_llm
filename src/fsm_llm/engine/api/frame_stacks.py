"""``FrameStacks``: the frame stacks of one ``API`` and the lock over them.

The dict is ``API.conversation_stacks`` (root conversation id to its frames, root first, top last)
and the lock ``API._stack_lock``, a plain non-reentrant lock. A read or a change that is complete in
itself is an operation here; a hold that must also cover something else stays an explicit
``with api._stack_lock:`` at its call site.

Every method takes the lock for itself, once, and only for dict and list work. NEVER call one
while holding the lock. None refreshes an idle timer. A root id with no stack reads as no frames
unless the method says it raises.
"""

from __future__ import annotations

import threading
from collections.abc import Collection
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .stack import FSMStackFrame
    from .surface import _ApiSurface

__all__ = ["FrameStacks", "frame_stacks"]


class FrameStacks:
    """The locked operations on one dict of frame stacks."""

    __slots__ = ("_lock", "_stacks")

    def __init__(
        self, stacks: dict[str, list[FSMStackFrame]], lock: threading.Lock
    ) -> None:
        self._stacks = stacks
        self._lock = lock

    def snapshot(self, root_id: str) -> list[FSMStackFrame]:
        with self._lock:
            return list(self._stacks.get(root_id) or ())

    def depth(self, root_id: str) -> int:
        with self._lock:
            return len(self._stacks.get(root_id) or ())

    def holds(self, root_id: str) -> bool:
        with self._lock:
            return root_id in self._stacks

    def roots(self) -> list[str]:
        with self._lock:
            return list(self._stacks)

    def is_top(self, root_id: str, frame_id: str) -> bool:
        with self._lock:
            frames = self._stacks.get(root_id) or []
            return bool(frames) and frames[-1].conversation_id == frame_id

    def root_frame(self, root_id: str) -> FSMStackFrame:
        """The root frame; ``KeyError`` or ``IndexError`` for no stack."""
        with self._lock:
            return self._stacks[root_id][0]

    def top_and_depth(self, root_id: str) -> tuple[FSMStackFrame, int]:
        """The top frame and the number of frames, read together; raises for no stack."""
        with self._lock:
            frames = self._stacks[root_id]
            return frames[-1], len(frames)

    def remove(self, root_id: str, frame: FSMStackFrame) -> tuple[bool, int]:
        """Take *frame* (that object) off the stack: whether it was there, and the number of
        frames right after, read in the same hold."""
        with self._lock:
            frames = self._stacks.get(root_id) or []
            for index in range(len(frames) - 1, -1, -1):
                if frames[index] is frame:
                    del frames[index]
                    return True, len(frames)
            return False, len(frames)

    def drop(
        self, root_id: str, frame_ids: Collection[str]
    ) -> list[tuple[FSMStackFrame, FSMStackFrame, int]]:
        """Take the frames with those conversation ids off the stack.

        Returns ``(frame, parent, depth)`` for each one above the root, top first, ``depth``
        being the number of frames right after that frame's removal.
        """
        dropped: list[tuple[FSMStackFrame, FSMStackFrame, int]] = []
        with self._lock:
            frames = self._stacks.get(root_id)
            if frames is not None:
                for index in range(len(frames) - 1, 0, -1):
                    if frames[index].conversation_id in frame_ids:
                        dropped.append((frames[index], frames[index - 1], index))
                frames[:] = [f for f in frames if f.conversation_id not in frame_ids]
        return dropped


def frame_stacks(api: _ApiSurface) -> FrameStacks:
    """The frame stacks of *api*, over the dict and the lock it holds NOW: ask again for each
    operation and keep none, so a replaced dict or lock is the one that is used."""
    return FrameStacks(api.conversation_stacks, api._stack_lock)
