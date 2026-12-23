"""Working-memory tools for agents: remember, recall, forget and list.

The bodies live in ``fsm_llm.tools.memory``, which the team memory tools share.
"""

from __future__ import annotations

from fsm_llm.memory import WorkingMemory
from fsm_llm.tools import ToolDefinition
from fsm_llm.tools.memory import memory_tool_definitions


def create_memory_tools(
    memory: WorkingMemory,
) -> list[ToolDefinition]:
    """Create the tools ``remember``, ``recall``, ``forget`` and ``list_memories``.

    Hidden buffers of *memory* are never listed, forgotten or written, and
    secret-looking values are shown as ``<redacted>``.
    """
    return memory_tool_definitions(memory)
