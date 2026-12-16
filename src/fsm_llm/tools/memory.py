"""The four memory tools over one ``WorkingMemory``: remember, recall, forget, list_memories.

The one body behind ``fsm_llm.agents.memory_tools.create_memory_tools`` (the tools an agent gives
itself) and the ``team_*`` memory tools of ``fsm_llm.engine.executables.team`` (the memory a tree
of runs shares), which differ in their names, in whether what they read back is labelled and in
what happens after a write.

Interface contract: ``memory_tool_definitions(memory, *, prefix="", present=None,
recall_annotations=READ_ONLY_ANNOTATIONS, changed=None) -> list[ToolDefinition]`` returns the four
definitions bound to *memory*, in the order remember, recall, forget, list_memories, each named
``prefix + name``. Hidden buffers (``memory.hidden_buffers``, e.g. ``metadata``) are never listed,
searched, forgotten or written, and secret-looking values are shown as ``<redacted>``
(``redact_secret_entries``). *present* is applied to every text ``recall`` and ``list_memories``
return (``None``: as is); *recall_annotations* are the annotations of those two; *changed* is
called with no argument after a ``remember`` or a ``forget`` changed the memory, and what it raises
is the failure of the tool call.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated

from fsm_llm.memory import BUFFER_CORE, WorkingMemory

from .arguments import redact_secret_entries
from .decorator import tool
from .models import READ_ONLY_ANNOTATIONS, ToolAnnotations, ToolDefinition

__all__ = ["memory_tool_definitions"]


def _preview(value: object, cap: int) -> str:
    """``str(value)`` cut to *cap* characters with a ``...`` tail."""
    text = str(value)
    return text[:cap] + "..." if len(text) > cap else text


def memory_tool_definitions(
    memory: WorkingMemory,
    *,
    prefix: str = "",
    present: Callable[[str], str] | None = None,
    recall_annotations: ToolAnnotations = READ_ONLY_ANNOTATIONS,
    changed: Callable[[], None] | None = None,
) -> list[ToolDefinition]:
    """The four memory tools bound to *memory* (see the module docstring)."""

    def shown_text(text: str) -> str:
        return text if present is None else present(text)

    def wrote() -> None:
        if changed is not None:
            changed()

    def visible_buffers() -> list[str]:
        return [b for b in memory.list_buffers() if b not in memory.hidden_buffers]

    @tool(name=f"{prefix}remember")
    def remember(
        key: Annotated[str, "The key/name to store the value under"],
        value: Annotated[str, "The value to remember"],
        buffer: Annotated[
            str,
            "Which memory buffer to store in (core, scratch, environment, reasoning)",
        ] = BUFFER_CORE,
    ) -> str:
        """Store a key-value pair in working memory.

        Use this to remember important facts, intermediate results,
        or user preferences for later use.
        """
        if buffer in memory.hidden_buffers:
            raise ValueError(f"Buffer '{buffer}' is hidden and cannot be written.")
        memory.set(buffer, key, value)
        wrote()
        return f"Remembered '{key}' in {buffer} buffer."

    @tool(name=f"{prefix}recall", annotations=recall_annotations)
    def recall(
        query: Annotated[str, "Search query to find matching memories"],
    ) -> str:
        """Search working memory for entries matching a query.

        Searches across all memory buffers by key name and value content.
        Returns matching entries with their buffer location.
        """
        results = memory.search(query, limit=10)
        if not results:
            return f"No memories found matching '{query}'."

        lines = [f"Found {len(results)} matching memories:"]
        for buffer_name, key, raw in results:
            value = redact_secret_entries({key: raw})[key]
            lines.append(f"  [{buffer_name}] {key} = {_preview(value, 200)}")
        return shown_text("\n".join(lines))

    @tool(name=f"{prefix}forget")
    def forget(
        key: Annotated[str, "The key/name to remove from memory"],
    ) -> str:
        """Remove a key from working memory.

        Searches all buffers and removes the first match found.
        """
        for buffer_name in visible_buffers():
            if memory.delete(buffer_name, key):
                wrote()
                return f"Forgot '{key}' from {buffer_name} buffer."
        return f"Key '{key}' not found in any memory buffer."

    @tool(name=f"{prefix}list_memories", annotations=recall_annotations)
    def list_memories(
        buffer: Annotated[
            str,
            "Which buffer to list (core, scratch, environment, reasoning, or 'all')",
        ] = "all",
    ) -> str:
        """List all keys stored in working memory.

        Shows key names and value previews organized by buffer.
        """
        if buffer != "all":
            if not memory.has_buffer(buffer) or buffer in memory.hidden_buffers:
                return f"Buffer '{buffer}' does not exist."
            data = redact_secret_entries(memory.get_buffer(buffer))
            if not data:
                return f"Buffer '{buffer}' is empty."
            lines = [f"Buffer '{buffer}' ({len(data)} entries):"]
            lines.extend(f"  {key} = {_preview(v, 100)}" for key, v in data.items())
            return shown_text("\n".join(lines))

        # List all buffers
        all_buffers = visible_buffers()
        if not all_buffers:
            return "No memory buffers exist."

        shown = {
            name: redact_secret_entries(memory.get_buffer(name)) for name in all_buffers
        }
        total = sum(len(data) for data in shown.values())
        if total == 0:
            return "All memory buffers are empty."

        lines = [f"Working memory ({total} total entries):"]
        for buf_name, data in shown.items():
            lines.append(f"\n  [{buf_name}] ({len(data)} entries):")
            lines.extend(f"    {key} = {_preview(v, 100)}" for key, v in data.items())
        return shown_text("\n".join(lines))

    return [fn._tool_definition for fn in (remember, recall, forget, list_memories)]
