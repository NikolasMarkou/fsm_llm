"""The one guarded write path of ``settle``.

``API.update_context`` writes to the TOP frame of a stack, and ``settle`` awaits between the read
that chose its frame and the write of its record (a tool, a greeting, a Runner). Every marker,
final record and refusal of a settled state is therefore written through a ``SettleSite``, which
looks again first.

Interface contract (module private to ``engine/api``):

- ``frame_is_top(api, root_id, top, state_id) -> bool``: the predicate, see its docstring.
- ``SettleSite(api, root_id, top, state_id, result_key)``: the frame and state one settle step
  decided on and the context key of its record. ``write``, ``write_marker``, ``write_final``,
  ``fail`` and ``refuse`` each do ONE ``update_context`` and return ``True``, or write nothing and
  return ``False`` when the frame is no longer the idle top in that state. They never await.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions.results import form_record
from fsm_llm.engine.kinds.call_records import final_record, shared_budget_extra
from fsm_llm.engine.kinds.targets import ResolvedPrimitive, ResolvedTarget
from fsm_llm.logging import logger

if TYPE_CHECKING:
    from .stack import FSMStackFrame
    from .surface import _ApiSurface

__all__ = ["SettleSite", "frame_is_top"]


def frame_is_top(
    api: _ApiSurface, root_id: str, top: FSMStackFrame, state_id: str
) -> bool:
    """Whether *top* is still the top frame of ``root_id``'s stack, idle, in the state *state_id*.

    Contract: read before anything is written with ``update_context`` (which writes to the TOP
    frame, so a frame pushed on the conversation meanwhile would otherwise receive the record).
    ``False`` for a frame that is gone, has a turn in flight, changed state or is no longer the
    top. Never raises; takes no turn gate.
    """
    peek = api.fsm_manager.peek_turn(top.conversation_id)
    if peek is None or peek[1] or peek[0] != state_id:
        return False
    with api._stack_lock:
        frames = api.conversation_stacks.get(root_id) or []
        return bool(frames) and frames[-1].conversation_id == top.conversation_id


@dataclass(frozen=True)
class SettleSite:
    """Where one settle step writes (see the module docstring). ``moved``, when given, is the
    WARNING logged for a write that is skipped because the conversation moved on."""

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
