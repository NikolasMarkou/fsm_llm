"""FSM-LLM Testing
===============

Public test doubles, a scripted user and assertions for code built on
``fsm_llm``: fake LLM interfaces that need no network, a scripted user that
drives a conversation, and assertion helpers that name a state, a context
value, a visited path or a run result in one line.

Import it by name, ``from fsm_llm.testing import ...``; ``import fsm_llm`` never
loads it and no library module imports it. It never imports ``pytest``,
``litellm`` or another subpackage, and importing it has no side effect (no
clock, no randomness, no socket).
"""

from __future__ import annotations

from .__version__ import __version__  # noqa: F401
from .assertions import (
    PathRecorder,
    assert_context,
    assert_path,
    assert_result,
    assert_state,
)
from .builders import final_reply, malformed_reply, tool_call_reply
from .doubles import (
    MockLLM2Interface,
    PromptGroundedLLM,
    ScriptedLLM,
    UnscriptedCallError,
    hash_embed,
    state_in_prompt,
)
from .user import ConversationRun, ScriptedUser, advance_until_terminal

__all__ = [
    "ConversationRun",
    "MockLLM2Interface",
    "PathRecorder",
    "PromptGroundedLLM",
    "ScriptedLLM",
    "ScriptedUser",
    "UnscriptedCallError",
    "advance_until_terminal",
    "assert_context",
    "assert_path",
    "assert_result",
    "assert_state",
    "final_reply",
    "hash_embed",
    "malformed_reply",
    "state_in_prompt",
    "tool_call_reply",
]
