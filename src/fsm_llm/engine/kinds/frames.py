"""Frame programs: what a code-bound call target adds to the frame a ``call`` state pushes.

A document target is its definition and nothing else. A target built by host code (a
configured agent pattern) also owns the tools its states apply, the context it starts with,
its budgets, a step of upkeep before each turn and the reading of its result. It hands them
to the engine as a ``FrameProgram`` on the ``ResolvedTarget``; the engine never imports the
package that wrote it.

Interface contract (two call sites: ``engine/api/frames.py`` and the engine tests; one
implementation outside tests, ``fsm_llm.agents.frames``):

- ``FrameProgram.build(inputs, *, llm_interface, approver) -> OpenFrame``: called by ``settle``
  once per push, with the filtered inputs of the call, the root ``API``'s interface and its
  approver. No model call and no tool run. It raises ``FrameRefusedError`` for a host it
  cannot run under (the call then ends with that reason, before any child exists).
- ``OpenFrame``: ONE run. ``definition`` and ``instance_identity`` are what is pushed;
  ``tools`` is the ONLY source the frame's states apply tools from (``None``: none) and
  ``approver`` the only approver asked for them; ``seed`` is engine-side context laid over the
  call's inputs; ``max_steps`` and ``max_seconds`` bound the frame (the call state's own
  limits narrow them) and in a state of ``seconds_exempt`` a spent clock does not stop it.
  The keys of ``transient_keys`` are deleted before each turn of the frame.
  ``before_step(view, step)`` runs before each turn of the frame (``step`` is 1 for the
  first); an exception there ends the frame with ``failure(error)``. ``finish(view, end)`` is
  the result of a frame that ended or spent its budget.
- ``FrameView``: the part of an ``API`` a frame's upkeep and verdict read, scoped to the
  frame (``engine/api/frames.py``); every conversation id it is given means the frame.
- ``FrameResult``: ``status``, ``reason``, ``answer`` and ``outputs`` (what the call's
  ``returns`` read; ``answer`` is one of them).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import FSMDefinition

from .primitives import ToolSource

__all__ = [
    "ANSWER_OUTPUT",
    "FrameEnd",
    "FrameProgram",
    "FrameRefusedError",
    "FrameResult",
    "FrameView",
    "OpenFrame",
]

#: The output of a program frame that holds its answer.
ANSWER_OUTPUT = "answer"


class FrameRefusedError(Exception):
    """A program that cannot run under this host, decided before the frame is pushed."""

    def __init__(self, message: str, *, reason: Reason = Reason.PUSH_FAILED) -> None:
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True)
class FrameEnd:
    """How a frame stopped: ``spent`` names a spent budget, ``None`` for an ended FSM."""

    state_id: str
    ended: bool
    spent: str | None
    steps: int


@dataclass(frozen=True)
class FrameResult:
    """What a finished frame gives its call: see the module docstring."""

    status: Status
    reason: Reason | None = None
    answer: str | None = None
    outputs: Mapping[str, Any] = field(default_factory=dict)


class FrameView(Protocol):
    """The frame as its own program may read and write it."""

    @property
    def fsm_definition(self) -> FSMDefinition: ...

    @property
    def fsm_manager(self) -> Any: ...

    def get_sub_conversation_id(self, conversation_id: str) -> str: ...

    def list_active_conversations(self) -> list[str]: ...

    def get_data(self, conversation_id: str) -> dict[str, Any]: ...

    def update_context(
        self, conversation_id: str, context_update: dict[str, Any]
    ) -> None: ...

    def get_current_state(self, conversation_id: str) -> str: ...

    def get_conversation_history(
        self, conversation_id: str
    ) -> list[dict[str, str]]: ...


class OpenFrame(Protocol):
    """One run of a program. See the module docstring."""

    definition: FSMDefinition
    instance_identity: str | None
    tools: ToolSource | None
    approver: Any
    seed: Mapping[str, Any]
    max_steps: int | None
    max_seconds: float | None
    seconds_exempt: frozenset[str]
    transient_keys: tuple[str, ...]
    #: ``None`` from ``build``; the engine sets it to the result of a frame whose upkeep raised
    failed: FrameResult | None

    def before_step(self, view: FrameView, step: int) -> None: ...

    def failure(self, error: Exception) -> FrameResult: ...

    def finish(self, view: FrameView, end: FrameEnd) -> FrameResult: ...


class FrameProgram(Protocol):
    """What a resolved target carries to run as a frame with its own tools and verdict."""

    def build(
        self, inputs: Mapping[str, Any], *, llm_interface: Any, approver: Any
    ) -> OpenFrame: ...
