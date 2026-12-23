"""The executor of each state kind: one closed table, read by every pipeline."""

from __future__ import annotations

from fsm_llm.core.definitions import State
from fsm_llm.core.state_kinds import kind_of

from .base import StateExecutor
from .call import CallExecutor
from .conversation import ConversationExecutor
from .llm import LLMExecutor
from .parallel import ParallelExecutor
from .wait import WaitExecutor

# The forms are a closed set: do not add a registration function or a per-API override here.
_EXECUTORS: dict[str, StateExecutor] = {
    "conversation": ConversationExecutor(),
    "llm": LLMExecutor(),
    "call": CallExecutor(),
    "parallel": ParallelExecutor(),
    "wait": WaitExecutor(),
}


def executor_for(state: State) -> StateExecutor:
    """The executor of ``state``'s kind."""
    return _EXECUTORS[kind_of(state).name]
