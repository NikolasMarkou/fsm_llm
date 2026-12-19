"""Tests for agent memory management tools."""

from fsm_llm.agents.memory_tools import create_memory_tools
from fsm_llm.memory import WorkingMemory


class TestCreateMemoryTools:
    """Test create_memory_tools factory."""

    def test_tool_names(self):
        memory = WorkingMemory()
        tools = create_memory_tools(memory)
        names = {t.name for t in tools}
        assert names == {"remember", "recall", "forget", "list_memories"}


class TestRememberTool:
    """Test the remember tool."""

    def _get_tool(self, memory):
        tools = create_memory_tools(memory)
        return next(t for t in tools if t.name == "remember")


class TestRecallTool:
    """Test the recall tool."""

    def _get_tool(self, memory):
        tools = create_memory_tools(memory)
        return next(t for t in tools if t.name == "recall")


class TestForgetTool:
    """Test the forget tool."""

    def _get_tool(self, memory):
        tools = create_memory_tools(memory)
        return next(t for t in tools if t.name == "forget")


class TestListMemoriesTool:
    """Test the list_memories tool."""

    def _get_tool(self, memory):
        tools = create_memory_tools(memory)
        return next(t for t in tools if t.name == "list_memories")

    def test_list_all_empty(self):
        memory = WorkingMemory()
        tool = self._get_tool(memory)
        result = tool.execute_fn()
        assert "empty" in result

    def test_list_empty_buffer(self):
        memory = WorkingMemory()
        tool = self._get_tool(memory)
        result = tool.execute_fn(buffer="scratch")
        assert "empty" in result

    def test_list_nonexistent_buffer(self):
        memory = WorkingMemory()
        tool = self._get_tool(memory)
        result = tool.execute_fn(buffer="nonexistent")
        assert "does not exist" in result


class TestMemoryToolsWithRegistry:
    """Test memory tools work with ToolRegistry."""
