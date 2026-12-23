"""The stores of the runtime layer: where the event log's bytes live and what is read back.

``jsonl`` is the append-only file per conversation tree, ``memory`` its twin with no
directory (lines and blobs in dicts), ``session`` the projection of one
frame and its state rule, ``stack`` the fold of the whole stack and the cut of a fork. This ``__init__`` is the one import surface of the package (a static
``__all__``); a private name is imported from its module.
"""

from __future__ import annotations

from .jsonl import JsonlWriter, check_conversation_id, read_events
from .session import SessionProjection
from .stack import FrameProjection, StackProjection, fold_stack, turn_cut

__all__ = [
    "FrameProjection",
    "JsonlWriter",
    "SessionProjection",
    "StackProjection",
    "check_conversation_id",
    "fold_stack",
    "read_events",
    "turn_cut",
]
