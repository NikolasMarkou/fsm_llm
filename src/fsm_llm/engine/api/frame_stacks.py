"""``FrameStacks``: the frame stacks of one ``API`` and the lock over them.

The dict is ``API.conversation_stacks`` (root conversation id to its frames, root first, top last)
and the lock ``API._stack_lock``, a plain non-reentrant lock. A read or a change that is complete in
itself is an operation here, so no call site writes the hold by hand. A hold that must also cover
something else (the idle stamp, the ended cache, the in-flight pushes, the call marks, a depth check
before an append) stays an explicit ``with api._stack_lock:`` at its call site.

Interface contract (module private to ``engine/api``):

- ``frame_stacks(api) -> FrameStacks``: over the dict and the lock *api* holds NOW; ask again for
  each operation and keep none, so a replaced dict or lock is the one that is used.
- Every method takes the lock for itself, once, and only for dict and list work: it makes no
  manager call, awaits nothing and takes no other lock. NEVER call one while holding the lock. None
  refreshes an idle timer. A root id with no stack reads as no frames unless the method says it
  raises.
- ``snapshot(root_id) -> list``: a copy of the frames, the caller's to keep.
- ``depth(root_id) -> int``: the number of frames; 0 for no stack.
- ``holds(root_id) -> bool``: whether the root has an entry.
- ``roots() -> list``: the root ids that have an entry.
- ``is_top(root_id, frame_id) -> bool``: whether the frame of that conversation id is the top.
- ``root_frame(root_id)``: the root frame. ``KeyError`` or ``IndexError`` for no stack.
- ``top_and_depth(root_id) -> (frame, int)``: the top frame and the number of frames, read
  together. ``KeyError`` or ``IndexError`` for no stack.
- ``remove(root_id, frame) -> (bool, int)``: take *frame* (that object) off the stack; whether it
  was there, and the number of frames right after, read in the same hold.
- ``drop(root_id, frame_ids) -> list``: take the frames with those conversation ids off the stack;
  ``(frame, parent, depth)`` for each one above the root, top first, ``depth`` being the number of
  frames right after that frame's removal.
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
    """The locked operations on one dict of frame stacks (see the module docstring)."""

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
        with self._lock:
            return self._stacks[root_id][0]

    def top_and_depth(self, root_id: str) -> tuple[FSMStackFrame, int]:
        with self._lock:
            frames = self._stacks[root_id]
            return frames[-1], len(frames)

    def remove(self, root_id: str, frame: FSMStackFrame) -> tuple[bool, int]:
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
    """The frame stacks of *api*, over the dict and the lock it holds now."""
    return FrameStacks(api.conversation_stacks, api._stack_lock)
