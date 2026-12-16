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
- ``OpenFrame.llm_interface`` (optional): the interface the frame's conversation and llm
  states speak on; a run without the attribute, or with ``None``, speaks on the root ``API``'s.
- ``OpenFrame.private_steps`` (optional): the names of ``tools`` that are the program's own
  steps and not tools of the host, each mapped to the host tool names that step runs by itself
  (empty: it runs none). A name the mapping lacks is a host tool. Read through
  ``private_steps_of``; ``admitted(frame, allow)`` is an allow-list of host tool names plus the
  steps of *frame* that run nothing outside it (a role or an evaluated graph bounds host tools,
  never a step that reaches none).
- ``PushPlan``: what ``settle`` pushes for any frame: the definition, ONLY the inputs the child
  may see, the frame budget (``None`` for none), ``outputs`` (the child keys that carry its
  declared outputs) and ``declared_inputs`` (the names it declares to take). The child is handed
  no output that is not also a declared input (``call_inputs.filter_caller_inputs``). ``frame``
  is one run of a program target: its tools and seed go with the push.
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
    "PushPlan",
    "admitted",
    "private_steps_of",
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


def private_steps_of(frame: object) -> Mapping[str, frozenset[str]]:
    """The program's own steps of *frame* (see the module docstring); empty for no frame."""
    steps = getattr(frame, "private_steps", None)
    return steps if isinstance(steps, Mapping) else {}


def admitted(frame: object, allow: frozenset[str]) -> frozenset[str]:
    """*allow* plus the program's own steps of *frame* that run no host tool outside *allow*."""
    steps = private_steps_of(frame)
    return allow | {name for name, runs in steps.items() if runs <= allow}


@dataclass(frozen=True)
class PushPlan:
    """What settle pushes: the definition, the child's only keys, the budget."""

    definition: FSMDefinition
    inputs: Mapping[str, Any]
    max_steps: int | None = None
    max_seconds: float | None = None
    outputs: tuple[str, ...] = ()
    declared_inputs: tuple[str, ...] = ()
    frame: OpenFrame | None = None
