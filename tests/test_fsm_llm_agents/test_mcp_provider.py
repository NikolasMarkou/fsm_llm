"""MCPToolProvider with mocked sessions: result formatting, reconnect per call, timeouts, name collisions.

Needs no ``mcp`` SDK (sessions are stand-ins); the real stdio round trip is ``test_mcp_stdio.py``.
The async tests rely on ``asyncio_mode = "auto"`` in ``pyproject.toml``.
"""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest
from pydantic import BaseModel

from fsm_llm.agents.mcp import _format_mcp_result


class _FakeResult(BaseModel):
    content: list[Any] = []
    isError: bool = False
    structuredContent: dict[str, Any] | None = None


class TestFormatMcpResultWithoutContent:
    """F-AI-14: an empty ``content`` showed the model a pydantic repr."""

    def test_nothing_at_all_is_empty_text(self):
        assert _format_mcp_result(_FakeResult()) == ""


class TestMCPSchemaFallback:
    """The 2.x ``input_schema`` is read when the 1.x ``inputSchema`` is absent or None."""

    _SCHEMA: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"q": {"type": "string"}},
    }

    def _convert(self, **attrs: Any):
        from fsm_llm.agents.mcp import MCPToolProvider

        provider = MCPToolProvider.__new__(MCPToolProvider)
        provider._server_params = "mock_params"
        provider._server_url = None
        tool = SimpleNamespace(name="t", description="d", **attrs)
        return provider._convert_mcp_tool(tool)

    def test_a_none_input_schema_falls_back_to_input_schema(self):
        tool_def = self._convert(inputSchema=None, input_schema=self._SCHEMA)
        assert "q" in tool_def.parameter_schema["properties"]


class TestMCPSessionLifecycle:
    """Verify MCP executors reconnect per-call instead of using closed session."""

    def test_format_mcp_result_fallback(self):
        """_format_mcp_result falls back to str() for non-content results."""
        from fsm_llm.agents.mcp import _format_mcp_result

        assert _format_mcp_result("plain string") == "plain string"


class TestMCPToolProvider:
    """Tests for MCPToolProvider."""

    def test_empty_schema_conversion(self):
        """Empty schema converts to empty dict."""
        from fsm_llm.agents.mcp import _mcp_schema_to_parameter_schema

        assert _mcp_schema_to_parameter_schema({}) == {}
        assert _mcp_schema_to_parameter_schema(None) == {}


class _FakeMCPSession:
    """Stand-in for ``mcp.ClientSession``; sleeps are set per test."""

    init_delay = 0.0
    call_delay = 0.0

    def __init__(self, read, write):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def initialize(self):
        await asyncio.sleep(self.init_delay)

    async def list_tools(self):
        tool = SimpleNamespace(
            name="echo",
            description="Echo tool",
            inputSchema={"properties": {"text": {"type": "string"}}},
        )
        return SimpleNamespace(tools=[tool])

    async def call_tool(self, name, arguments=None):
        await asyncio.sleep(self.call_delay)
        return SimpleNamespace(content=[SimpleNamespace(text=f"{name}:ok")])


@asynccontextmanager
async def _fake_stdio_client(params):
    yield ("read", "write")


class TestMCPTimeouts:
    """MM-06: MCP discovery and tool calls are bounded by a timeout."""

    HANG = 5.0

    def _provider(self, monkeypatch, init_delay=0.0, call_delay=0.0, **kwargs):
        import fsm_llm.agents.mcp as mcp_mod

        session_cls = type(
            "Session",
            (_FakeMCPSession,),
            {"init_delay": init_delay, "call_delay": call_delay},
        )
        monkeypatch.setattr(mcp_mod, "_HAS_MCP", True)
        monkeypatch.setattr(mcp_mod, "stdio_client", _fake_stdio_client, raising=False)
        monkeypatch.setattr(mcp_mod, "ClientSession", session_cls, raising=False)
        return mcp_mod.MCPToolProvider(server_params=object(), **kwargs)

    async def test_hung_discovery_raises_agent_timeout(
        self, monkeypatch, timing_factor
    ):
        from fsm_llm.agents.exceptions import AgentTimeoutError

        provider = self._provider(
            monkeypatch, init_delay=self.HANG * timing_factor, timeout=0.05
        )
        start = time.monotonic()
        with pytest.raises(AgentTimeoutError) as info:
            await asyncio.wait_for(provider.discover_tools(), 1.0 * timing_factor)
        assert time.monotonic() - start < 2.0 * timing_factor
        assert isinstance(info.value.__cause__, asyncio.TimeoutError)

    async def test_timeout_none_is_unbounded(self, monkeypatch, timing_factor):
        provider = self._provider(
            monkeypatch, init_delay=0.1 * timing_factor, timeout=None
        )
        tools = await asyncio.wait_for(provider.discover_tools(), 1.0 * timing_factor)
        assert [t.name for t in tools] == ["echo"]

    async def test_hung_call_raises_tool_execution_error(
        self, monkeypatch, timing_factor
    ):
        from fsm_llm.tools import ToolExecutionError

        provider = self._provider(monkeypatch, timeout=0.05)
        tools = await provider.discover_tools()
        import fsm_llm.agents.mcp as mcp_mod

        # Discovery was fast; now make the call hang (per-test subclass).
        mcp_mod.ClientSession.call_delay = self.HANG * timing_factor
        start = time.monotonic()
        with pytest.raises(ToolExecutionError) as info:
            await asyncio.wait_for(tools[0].execute_fn(text="hi"), 1.0 * timing_factor)
        assert time.monotonic() - start < 2.0 * timing_factor
        assert info.value.tool_name == "echo"

    def test_hung_call_via_registry_is_failed_result(self, monkeypatch, timing_factor):
        import fsm_llm.agents.mcp as mcp_mod
        from fsm_llm.tools import ToolCall, ToolRegistry

        provider = self._provider(monkeypatch, timeout=0.05)
        asyncio.run(provider.discover_tools())
        mcp_mod.ClientSession.call_delay = self.HANG * timing_factor
        registry = ToolRegistry()
        provider.register_tools(registry)
        start = time.monotonic()
        result = registry.execute(ToolCall(tool_name="echo", parameters={"text": "hi"}))
        assert time.monotonic() - start < 2.0 * timing_factor
        assert result.success is False
        assert "echo" in (result.error or "")

    def test_new_built_instance_has_default_timeout(self):
        from fsm_llm.agents.constants import Defaults
        from fsm_llm.agents.mcp import MCPToolProvider

        provider = MCPToolProvider.__new__(MCPToolProvider)
        assert provider._timeout == Defaults.MCP_TIMEOUT_SECONDS


class TestMCPRegisterNameCollision:
    """plan-2026-11-05T134105-5ed71cf2/D-014: skip, warn, count only registered."""

    @staticmethod
    def _provider(*tools):
        from fsm_llm.agents.mcp import MCPToolProvider

        provider = MCPToolProvider.__new__(MCPToolProvider)
        provider._tools = list(tools)
        return provider

    def test_no_collision_emits_no_warning_and_empty_skipped(self):
        import warnings

        from fsm_llm.agents.mcp import MCPToolProvider
        from fsm_llm.tools import ToolRegistry

        provider = self._provider(MCPToolProvider.create_mock_tool("a", "A"))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert provider.register_tools(ToolRegistry()) == 1
        assert provider.skipped_tools == ()
