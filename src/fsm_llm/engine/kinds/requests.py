"""The values ``settle`` and a state executor exchange about a child frame.

``settle`` (``engine/api/calls.py``) applies the request a kind's executor wrote in Pass 1: it
pushes the child and, when the child ends or its budget is spent, pops it with ONE merge. It
judges the ``call`` kind itself (a registry resolves the target); any other settled kind
(``synthesize``) it asks through the hooks of ``StateExecutor`` (``aplan_push``,
``arefusal``, ``aplan_pop``, ``on_child_turn``). ``engine/kinds`` imports no API, turn or
manager, so all an executor may know of the stack crosses here as a plain value.

Interface contract: every class is a frozen dataclass of copies (no field aliases a live
conversation).

- ``PushContext``: the root id, the parent frame's conversation id, its state, its definition,
  a copy of its raw context and the ``running`` record the state wrote.
- ``PushPlan``: the definition to push, ONLY the inputs the child may see, the frame budget
  (``None`` for none), ``outputs`` (the child keys that carry its declared outputs) and
  ``declared_inputs`` (the names it declares to take). The child is handed no output that is
  not also a declared input (``call_inputs.filter_caller_inputs``). ``frame`` is one run of a
  program target (``frames.py``): its tools and seed go with the push.
- ``ChildView``: a child frame as it is now: its conversation id, ``fsm_id``, current state, a
  copy of its raw context, ``ended`` (its state has no transition), ``spent`` (``"steps"`` or
  ``"seconds"`` for a spent lifetime budget, else ``None``), ``steps`` (the engine's count of
  its turns, ``None`` when unknown), ``errors`` (provider errors since the push, ``0`` unless
  the executor sets ``watches_outage``) and ``signals`` (a frozen ``FrameSignals`` read once,
  at the child's end, from the event log; ``None`` before the end, with the log off, and after
  a restart or a fork that lost the reader).
- ``PopContext``: the root and parent ids, the parent's state and definition, the ``running``
  record and the ``ChildView``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from fsm_llm.core.definitions import FSMDefinition, State
from fsm_llm.runtime.signals import FrameSignals

from .frames import OpenFrame


@dataclass(frozen=True)
class PushContext:
    """What an executor sees of the parent frame when settle is about to push its child."""

    root_id: str
    parent_id: str
    state: State
    definition: FSMDefinition
    data: dict[str, Any]
    record: Mapping[str, Any]


@dataclass(frozen=True)
class PushPlan:
    """What an executor asks settle to push: the definition, the child's only keys, the budget."""

    definition: FSMDefinition
    inputs: Mapping[str, Any]
    max_steps: int | None = None
    max_seconds: float | None = None
    outputs: tuple[str, ...] = ()
    declared_inputs: tuple[str, ...] = ()
    frame: OpenFrame | None = None


@dataclass(frozen=True)
class ChildView:
    """A child frame as settle read it (copies; see the module docstring)."""

    conversation_id: str
    fsm_id: str | None
    state_id: str
    data: dict[str, Any]
    ended: bool
    spent: str | None
    steps: int | None
    errors: int = 0
    signals: FrameSignals | None = None


@dataclass(frozen=True)
class PopContext:
    """What an executor sees when settle is about to pop a child, or sees it take a turn."""

    root_id: str
    parent_id: str
    state: State
    definition: FSMDefinition
    record: Mapping[str, Any]
    child: ChildView
