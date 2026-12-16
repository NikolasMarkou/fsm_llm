"""
Memory management tools for FSM-LLM agents.

Provides tool functions that allow agents to explicitly manage their
working memory: remember facts, recall by query, forget keys, and
list stored memories. Implements the "memory management is an action"
principle from CoALA and Letta/MemGPT research.

Usage::

    from fsm_llm.memory import WorkingMemory
    from fsm_llm.agents.memory_tools import create_memory_tools

    memory = WorkingMemory()
    tools = create_memory_tools(memory)

    # Register with a ToolRegistry
    registry = ToolRegistry()
    for tool_def in tools:
        registry.register(tool_def)

The bodies live in ``fsm_llm.tools.memory``, which the team memory tools of a tree of runs share.
"""

from __future__ import annotations

from fsm_llm.memory import WorkingMemory
from fsm_llm.tools import ToolDefinition
from fsm_llm.tools.memory import memory_tool_definitions


def create_memory_tools(
    memory: WorkingMemory,
) -> list[ToolDefinition]:
    """Create the memory tools bound to *memory*.

    Returns four ``ToolDefinition`` objects ready to register with a ``ToolRegistry``:
    ``remember``, ``recall``, ``forget`` and ``list_memories``.

    Hidden buffers (``memory.hidden_buffers``, e.g. ``metadata``) are never listed,
    forgotten or written, and secret-looking values are shown as ``<redacted>``
    (``redact_secret_entries``).
    """
    return memory_tool_definitions(memory)
