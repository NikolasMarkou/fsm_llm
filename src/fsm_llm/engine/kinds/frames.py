"""Frame programs: what a code-bound call target adds to the frame a ``call`` state pushes.

A document target is its definition and nothing else. A target built by host code (a
configured agent pattern) also owns the tools its states apply, the context it starts with,
its budgets, a step of upkeep before each turn and the reading of its result. It hands them
to the engine as a ``FrameProgram`` on the ``ResolvedTarget``; the engine never imports the
package that wrote it.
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
    """What a finished frame gives its call. ``outputs`` are what the call's ``returns`` read;
    ``answer`` is one of them."""

    status: Status
    reason: Reason | None = None
    answer: str | None = None
    outputs: Mapping[str, Any] = field(default_factory=dict)


class FrameView(Protocol):
    """The frame as its own program may read and write it: the part of an ``API`` scoped to
    the frame. Every conversation id it is given means the frame."""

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
    """ONE run of a program.

    - ``definition``, ``instance_identity``: what is pushed.
    - ``tools``: the ONLY source the frame's states apply tools from (``None``: none);
      ``approver``: the only approver asked for them.
    - ``seed``: engine-side context laid over the call's inputs.
    - ``max_steps``, ``max_seconds``: bound the frame (the call state's own limits narrow
      them); in a state of ``seconds_exempt`` a spent clock does not stop it.
    - ``transient_keys``: deleted before each turn of the frame.
    - ``before_step(view, step)``: runs before each turn (``step`` is 1 for the first); an
      exception there ends the frame with ``failure(error)``.
    - ``finish(view, end)``: the result of a frame that ended or spent its budget.

    Optional attributes: ``llm_interface`` (the interface the frame's states speak on;
    absent or ``None`` is the root ``API``'s) and ``private_steps`` (the names of ``tools``
    that are the program's own steps, each mapped to the host tool names that step runs by
    itself; a name the mapping lacks is a host tool).
    """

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
    """What a resolved target carries to run as a frame with its own tools and verdict.

    ``build`` is called by ``settle`` once per push, with the filtered inputs of the call,
    the root ``API``'s interface and its approver. It makes no model call and runs no tool,
    and raises ``FrameRefusedError`` for a host it cannot run under (the call then ends with
    that reason, before any child exists).
    """

    def build(
        self, inputs: Mapping[str, Any], *, llm_interface: Any, approver: Any
    ) -> OpenFrame: ...


def private_steps_of(frame: object) -> Mapping[str, frozenset[str]]:
    """The program's own steps of *frame* (``OpenFrame.private_steps``); empty for no frame."""
    steps = getattr(frame, "private_steps", None)
    return steps if isinstance(steps, Mapping) else {}


def admitted(frame: object, allow: frozenset[str]) -> frozenset[str]:
    """*allow* plus the program's own steps of *frame* that run no host tool outside *allow*:
    a role or an evaluated graph bounds host tools, never a step that reaches none."""
    steps = private_steps_of(frame)
    return allow | {name for name, runs in steps.items() if runs <= allow}


@dataclass(frozen=True)
class PushPlan:
    """What settle pushes for any frame: the definition, ONLY the inputs the child may see and
    the frame budget.

    ``outputs`` are the child keys that carry its declared outputs and ``declared_inputs`` the
    names it declares to take: the child is handed no output that is not also a declared
    input. ``frame`` is one run of a program target: its tools and seed go with the push.
    """

    definition: FSMDefinition
    inputs: Mapping[str, Any]
    max_steps: int | None = None
    max_seconds: float | None = None
    outputs: tuple[str, ...] = ()
    declared_inputs: tuple[str, ...] = ()
    frame: OpenFrame | None = None
