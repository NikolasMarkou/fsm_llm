"""The one guarded write path of ``settle``.

``API.update_context`` writes to the TOP frame of a stack, and ``settle`` awaits between the read
that chose its frame and the write of its record. Every marker, final record and refusal is
therefore written through a ``SettleSite``, whose writers each do ONE ``update_context``, or
write nothing and return ``False`` when the frame is no longer the idle top in that state.

A push and a pop change the stack under its own lock: settle says what it expects with
``expecting(...)`` around the call and the stack compares in the hold that changes it. A push
that claims nothing is the host's; a top that is another frame raises ``FrameMoved``.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import FSMError
from fsm_llm.core.definitions.results import form_record
from fsm_llm.engine.kinds.call_records import final_record, shared_budget_extra
from fsm_llm.engine.kinds.targets import ResolvedPrimitive, ResolvedTarget
from fsm_llm.logging import logger

from .frame_stacks import frame_stacks

if TYPE_CHECKING:
    from .stack import FSMStackFrame
    from .surface import _ApiSurface

__all__ = [
    "FrameMoved",
    "SettleSite",
    "claim_pop",
    "claim_push",
    "expecting",
    "frame_is_top",
]


class FrameMoved(FSMError):
    """The top of a stack is not the frame a settle step decided on."""


@dataclass
class _Expected:
    root_id: str
    frame_id: str
    definition: object  # of the push; ``None`` for a pop
    claimed: bool = False


# A context variable and not a keyword: a host may override ``apush_fsm`` or ``pop_fsm`` with their
# public parameters, and a push by a sibling task must not see what settle expects.
_EXPECTED: ContextVar[_Expected | None] = ContextVar("settle_expected", default=None)


@contextmanager
def expecting(root_id: str, frame_id: str, definition: object = None) -> Iterator[None]:
    """For the push of *definition* onto ``root_id``, or (with none) the pop of ``root_id``, made
    inside the block: *frame_id* must be the top frame when the stack changes."""
    token = _EXPECTED.set(_Expected(root_id, frame_id, definition))
    try:
        yield
    finally:
        _EXPECTED.reset(token)


def claim_push(root_id: str, definition: object) -> str | None:
    """The frame id this push must land on when it is the push settle announced, else ``None``.
    Answered once, to the first matching call."""
    expected = _EXPECTED.get()
    if expected is None or expected.claimed or expected.root_id != root_id:
        return None
    if expected.definition is None or (
        definition is not expected.definition and definition != expected.definition
    ):
        return None
    expected.claimed = True
    return expected.frame_id


def claim_pop(root_id: str) -> str | None:
    """The frame id this pop must take when it is the pop settle announced, else ``None``.
    Answered once, to the first matching call."""
    expected = _EXPECTED.get()
    if expected is None or expected.claimed or expected.root_id != root_id:
        return None
    if expected.definition is not None:
        return None
    expected.claimed = True
    return expected.frame_id


def frame_is_top(
    api: _ApiSurface, root_id: str, top: FSMStackFrame, state_id: str
) -> bool:
    """Whether *top* is still the top frame of ``root_id``'s stack, idle, in the state *state_id*.

    Read before anything is written with ``update_context``: a frame pushed meanwhile would
    otherwise receive the record. Never raises; takes no turn gate.
    """
    peek = api.fsm_manager.peek_turn(top.conversation_id)
    if peek is None or peek[1] or peek[0] != state_id:
        return False
    return frame_stacks(api).is_top(root_id, top.conversation_id)


@dataclass(frozen=True)
class SettleSite:
    """Where one settle step writes: the frame and state it decided on and the context key of
    its record. ``moved``, when given, is the WARNING logged for a write that is skipped
    because the conversation moved on."""

    api: _ApiSurface
    root_id: str
    top: FSMStackFrame
    state_id: str
    result_key: str
    moved: str | None = None

    def is_top(self) -> bool:
        return frame_is_top(self.api, self.root_id, self.top, self.state_id)

    def write(self, values: Mapping[str, Any]) -> bool:
        if not self.is_top():
            if self.moved:
                logger.warning(self.moved)
            return False
        self.api.update_context(self.root_id, dict(values))
        return True

    def write_marker(self, record: Mapping[str, Any], **keys: Any) -> bool:
        """*record* again, with *keys* added: what a later entry reads if this one dies."""
        return self.write({self.result_key: {**record, **keys}})

    def write_final(
        self, final: Mapping[str, Any], merged: Mapping[str, Any] | None = None
    ) -> bool:
        """*final* at the result key, after the *merged* returns, in the same write."""
        return self.write({**(merged or {}), self.result_key: final})

    def fail(self, reason: Reason) -> bool:
        """The FINAL ``failed`` form record of a ``parallel`` state."""
        return self.write_final(form_record(self.state_id, Status.FAILED, reason))

    def refuse(
        self,
        reason: Reason,
        target: str | None = None,
        resolved: ResolvedTarget | ResolvedPrimitive | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> bool:
        """The FINAL ``failed`` record of a call that cannot run; a refusal of the run ledger
        says so (``shared_budget``), after the *extra* keys."""
        identities = (
            getattr(resolved, "template_identity", None),
            getattr(resolved, "instance_identity", None),  # a primitive has none
        )
        final = final_record(self.state_id, Status.FAILED, reason, target, *identities)
        final.update({**(extra or {}), **shared_budget_extra(reason)})
        return self.write_final(final)
