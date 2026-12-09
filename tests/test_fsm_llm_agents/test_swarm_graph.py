"""SwarmAgent: hand-offs, shared memory, iteration counts, cancel and the ``_register_handlers`` signature.

``TestSwarmAgent`` is the base coverage; the other classes pin review findings (F-AI-01 empty caller
containers, F-AI-07 iteration counts, memory sharing, the ``_register_handlers`` signature).
"""

from __future__ import annotations

from typing import Any
from unittest.mock import Mock

import pytest

from fsm_llm.agents import PythonToolLoader, ToolRegistry
from fsm_llm.agents.definitions import AgentResult, AgentTrace
from fsm_llm.agents.swarm import SwarmAgent
from fsm_llm.core.codes import Status
from fsm_llm.engine.context import RunCancelledError
from fsm_llm.memory import WorkingMemory
from fsm_llm.tools import ToolCall


def _agent(
    answer: str = "done",
    *,
    iterations: int = 1,
    calls: int = 0,
    context: dict[str, Any] | None = None,
) -> Mock:
    agent = Mock()
    agent.run = Mock(
        return_value=AgentResult(
            answer=answer,
            status=Status.OK,
            trace=AgentTrace(
                total_iterations=iterations,
                tool_calls=[ToolCall(tool_name="t", parameters={})] * calls,
            ),
            final_context=context or {},
        )
    )
    return agent


class TestEmptyCallerContainerIsKept:
    """F-AI-01: ``x or Default()`` replaced an empty (falsy) caller-owned one."""

    def test_swarm_writes_to_an_empty_caller_memory(self):
        memory = WorkingMemory()
        swarm = SwarmAgent(agents={"a": _agent()}, entry_agent="a", memory=memory)
        swarm.run("task")
        assert swarm._memory is memory
        assert memory.get("metadata", "current_agent") == "a"

    def test_to_tool_registry_fills_an_empty_caller_registry(self):
        def echo(text: str) -> str:
            """Echo."""
            return text

        from fsm_llm.agents import tool

        tools = PythonToolLoader.from_functions(tool(echo))
        registry = ToolRegistry()
        returned = PythonToolLoader.to_tool_registry(tools, registry=registry)
        assert returned is registry
        assert len(registry) == 1


class TestSwarmIterations:
    """F-AI-07: a swarm sums the iterations of its members, not the agents run."""

    def test_total_iterations_sums_member_iterations(self):
        a = _agent("one", iterations=5, context={"next_agent": "b"})
        b = _agent("two", iterations=5)
        result = SwarmAgent(agents={"a": a, "b": b}, entry_agent="a").run("task")
        assert result.trace.total_iterations == 10

    def test_failure_keeps_what_already_ran(self):
        a = _agent("one", iterations=4, calls=1, context={"next_agent": "b"})
        b = Mock()
        b.run = Mock(side_effect=RuntimeError("boom"))
        result = SwarmAgent(agents={"a": a, "b": b}, entry_agent="a").run("task")
        assert result.success is False
        assert result.trace.total_iterations == 4
        assert len(result.trace.tool_calls) == 1
        assert [t["agent"] for t in result.final_context["_swarm_traces"]] == ["a"]
        assert result.final_context["_swarm_handoff_count"] == 1


class TestSwarmMemorySharing:
    """Verify swarm memory is accessible but not in serializable context."""

    def test_swarm_memory_not_in_context(self):
        """_swarm_memory key NOT in sub-agent context (not serializable)."""
        from fsm_llm.agents.swarm import SwarmAgent

        agent = Mock()
        agent.run = Mock(
            return_value=AgentResult(
                answer="done",
                status=Status.OK,
                trace=AgentTrace(total_iterations=1),
                final_context={},
            )
        )

        swarm = SwarmAgent(agents={"a": agent}, entry_agent="a")
        swarm.run("test task")

        call_kwargs = agent.run.call_args
        ctx = call_kwargs[1]["initial_context"]
        assert "_swarm_memory" not in ctx
        # Memory is still accessible on the swarm instance
        assert swarm._memory is not None

    def test_swarm_context_is_serializable(self):
        """Sub-agent context dict is JSON-serializable."""
        import json

        from fsm_llm.agents.swarm import SwarmAgent

        agent = Mock()
        agent.run = Mock(
            return_value=AgentResult(
                answer="done",
                status=Status.OK,
                trace=AgentTrace(total_iterations=1),
                final_context={},
            )
        )

        swarm = SwarmAgent(agents={"a": agent}, entry_agent="a")
        swarm.run("test task")

        call_kwargs = agent.run.call_args
        ctx = call_kwargs[1]["initial_context"]
        # Should not raise
        json.dumps(ctx)


class TestCancelledMemberAbortsTheRun:
    """A member whose RunContext was cancelled raises RunCancelledError: it ends
    the swarm like a spent budget, it is not one more failed member."""

    @staticmethod
    def _cancelled() -> Mock:
        agent = Mock()
        agent.run = Mock(side_effect=RunCancelledError())
        return agent

    def test_swarm_propagates_a_cancelled_member(self):
        swarm = SwarmAgent(agents={"a": self._cancelled()}, entry_agent="a")
        with pytest.raises(RunCancelledError):
            swarm.run("task")

    def test_add_agent_does_not_mutate_the_callers_dict(self):
        mine = {"a": _agent()}
        swarm = SwarmAgent(agents=mine, entry_agent="a")
        swarm.add_agent("b", _agent())
        assert list(mine) == ["a"]
        assert sorted(swarm.agents) == ["a", "b"]


class TestSwarmRegisterHandlersSignature:
    """Verify SwarmAgent._register_handlers matches BaseAgent signature."""

    def test_register_handlers_accepts_single_arg(self):
        """_register_handlers(api) works without extra args."""
        from fsm_llm.agents.swarm import SwarmAgent

        agent = Mock()
        swarm = SwarmAgent(agents={"a": agent}, entry_agent="a")
        # Should not raise TypeError
        swarm._register_handlers(Mock())


def _make_mock_agent(answer: str, context: dict | None = None):
    """Create a mock agent that returns a fixed answer."""
    agent = Mock()
    agent.run = Mock(
        return_value=AgentResult(
            answer=answer,
            status=Status.OK,
            trace=AgentTrace(total_iterations=1),
            final_context=context or {},
        )
    )
    return agent


class TestSwarmAgent:
    """Tests for SwarmAgent."""

    def test_basic_swarm_no_handoff(self):
        """Swarm with single agent, no handoff."""
        from fsm_llm.agents.swarm import SwarmAgent

        agent_a = _make_mock_agent("Done!", {})
        swarm = SwarmAgent(
            agents={"a": agent_a},
            entry_agent="a",
        )
        result = swarm.run("test task")
        assert result.success
        assert result.answer == "Done!"
        assert result.final_context["_swarm_handoff_count"] == 0

    def test_swarm_handoff(self):
        """Swarm with handoff from agent A to agent B."""
        from fsm_llm.agents.swarm import SwarmAgent

        agent_a = _make_mock_agent(
            "Routing to billing",
            {"next_agent": "b", "handoff_message": "Handle billing"},
        )
        agent_b = _make_mock_agent("Billing resolved", {})

        swarm = SwarmAgent(
            agents={"a": agent_a, "b": agent_b},
            entry_agent="a",
        )
        result = swarm.run("billing issue")
        assert result.success
        assert result.answer == "Billing resolved"
        assert result.final_context["_swarm_handoff_count"] == 1
        assert result.final_context["_swarm_handoff_chain"] == ["a", "b"]

    def test_swarm_max_handoffs(self):
        """Swarm stops at max_handoffs."""
        from fsm_llm.agents.swarm import SwarmAgent

        # Agent always hands off to itself
        agent_a = _make_mock_agent(
            "Loop",
            {"next_agent": "a"},
        )

        swarm = SwarmAgent(
            agents={"a": agent_a},
            entry_agent="a",
            max_handoffs=3,
        )
        result = swarm.run("loop task")
        # max_handoffs=N allows exactly N handoffs (PAT-08).
        assert result.final_context["_swarm_handoff_count"] == 3
        assert agent_a.run.call_count == 4

    def test_swarm_invalid_handoff_target(self):
        """Swarm stops when handoff target doesn't exist."""
        from fsm_llm.agents.swarm import SwarmAgent

        agent_a = _make_mock_agent(
            "Go to unknown",
            {"next_agent": "nonexistent"},
        )
        swarm = SwarmAgent(
            agents={"a": agent_a},
            entry_agent="a",
        )
        result = swarm.run("test")
        assert result.answer == "Go to unknown"

    def test_swarm_empty_agents_raises(self):
        """Empty agents dict raises ValueError."""
        from fsm_llm.agents.swarm import SwarmAgent

        with pytest.raises(ValueError, match="at least one agent"):
            SwarmAgent(agents={}, entry_agent="a")

    def test_swarm_invalid_entry_raises(self):
        """Invalid entry agent raises ValueError."""
        from fsm_llm.agents.swarm import SwarmAgent

        with pytest.raises(ValueError, match="not found"):
            SwarmAgent(
                agents={"a": Mock()},
                entry_agent="nonexistent",
            )

    def test_swarm_agent_failure(self):
        """Swarm handles agent failure gracefully."""
        from fsm_llm.agents.swarm import SwarmAgent

        agent_a = Mock()
        agent_a.run = Mock(side_effect=RuntimeError("Agent crashed"))

        swarm = SwarmAgent(agents={"a": agent_a}, entry_agent="a")
        result = swarm.run("test")
        assert not result.success
        assert "crashed" in result.answer

    def test_swarm_add_agent(self):
        """add_agent() adds agents to swarm."""
        from fsm_llm.agents.swarm import SwarmAgent

        agent_a = _make_mock_agent("A", {})
        agent_b = _make_mock_agent("B", {})

        swarm = SwarmAgent(agents={"a": agent_a}, entry_agent="a")
        swarm.add_agent("b", agent_b)
        assert "b" in swarm.agents

    def test_swarm_wall_clock_timeout(self):
        """Swarm raises AgentTimeoutError if wall-clock budget is exceeded,
        even though each individual sub-agent hand-off completes quickly
        enough to never trip its own per-call timeout and handoff_count
        never reaches max_handoffs."""
        import time

        from fsm_llm.agents.definitions import AgentConfig
        from fsm_llm.agents.exceptions import AgentTimeoutError
        from fsm_llm.agents.swarm import SwarmAgent

        def _slow_handoff(*args, **kwargs):
            time.sleep(0.05)
            return AgentResult(
                answer="Handing off",
                status=Status.OK,
                trace=AgentTrace(total_iterations=1),
                final_context={"next_agent": "a"},
            )

        agent_a = Mock()
        agent_a.run = Mock(side_effect=_slow_handoff)

        swarm = SwarmAgent(
            agents={"a": agent_a},
            entry_agent="a",
            max_handoffs=10_000,
            config=AgentConfig(timeout_seconds=0.01),
        )
        with pytest.raises(AgentTimeoutError):
            swarm.run("loop forever")


class TestSwarmNeedsNoModel:
    """Review gate 1 sweep: a swarm builds no API, so it owns no model.

    The root autouse fixture sets ``LLM_MODEL``; this test deletes it. The
    swarm reads its own config for ``timeout_seconds`` only, and its members
    hold their own interfaces.
    """

    def test_a_swarm_of_mock_members_builds_and_runs_without_llm_model(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.delenv("LLM_MODEL", raising=False)
        swarm = SwarmAgent(agents={"a": _agent("hello")}, entry_agent="a")
        assert swarm.config.timeout_seconds > 0
        assert swarm.run("task").answer == "hello"

    def test_a_given_config_is_kept_as_is(self, monkeypatch: pytest.MonkeyPatch):
        from fsm_llm.agents import AgentConfig

        monkeypatch.delenv("LLM_MODEL", raising=False)
        config = AgentConfig(model="provider/own", timeout_seconds=7.0)
        swarm = SwarmAgent(agents={"a": _agent()}, entry_agent="a", config=config)
        assert swarm.config is config
