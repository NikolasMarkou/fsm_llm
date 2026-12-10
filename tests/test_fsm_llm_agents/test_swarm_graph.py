"""SwarmAgent: hand-offs, shared memory, iteration counts, stops as values and the member contract.

``TestSwarmAgent`` is the base coverage; the other classes pin review findings (F-AI-01 empty caller
containers, F-AI-07 iteration counts, memory sharing) and the plan f2de25c6 rules (D-008, D-029): the
members are ``Agent`` objects whose ``RunResult`` is read through ``outputs`` and ``detail``, a stop is a value.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from fsm_llm.agents import PythonToolLoader, ToolRegistry
from fsm_llm.agents.swarm import SwarmAgent
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.results import RunResult
from fsm_llm.memory import WorkingMemory


def _result(
    answer: str = "done",
    *,
    iterations: int = 1,
    calls: int = 0,
    context: dict[str, Any] | None = None,
    status: Status = Status.OK,
    reason: Reason | None = None,
    stop_reason: str = "answered",
) -> RunResult:
    """The ``RunResult`` an ``Agent`` run returns: the public context is ``outputs``, the trace is in ``detail``."""
    tool_calls = [{"tool_name": "t", "parameters": {}, "reasoning": ""}] * calls
    return RunResult(
        status=status,
        reason=reason,
        answer=answer,
        outputs=dict(context or {}),
        detail={
            "stop_reason": stop_reason,
            "iterations_used": iterations,
            "tools_used": sorted({c["tool_name"] for c in tool_calls}),
            "trace": {"tool_calls": tool_calls, "total_iterations": iterations},
        },
    )


def _agent(
    answer: str = "done",
    *,
    iterations: int = 1,
    calls: int = 0,
    context: dict[str, Any] | None = None,
) -> Mock:
    agent = Mock()
    agent.run = Mock(
        return_value=_result(
            answer, iterations=iterations, calls=calls, context=context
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
        assert result.detail["iterations_used"] == 10

    def test_failure_keeps_what_already_ran(self):
        a = _agent("one", iterations=4, calls=1, context={"next_agent": "b"})
        b = Mock()
        b.run = Mock(side_effect=RuntimeError("boom"))
        result = SwarmAgent(agents={"a": a, "b": b}, entry_agent="a").run("task")
        assert result.success is False
        assert result.detail["iterations_used"] == 4
        assert len(result.detail["trace"]["tool_calls"]) == 1
        assert [t["agent"] for t in result.outputs["_swarm_traces"]] == ["a"]
        assert result.outputs["_swarm_handoff_count"] == 1


class TestSwarmMemorySharing:
    """Verify swarm memory is accessible but not in serializable context."""

    def test_swarm_memory_not_in_context(self):
        """_swarm_memory key NOT in sub-agent context (not serializable)."""
        from fsm_llm.agents.swarm import SwarmAgent

        agent = Mock()
        agent.run = Mock(return_value=_result("done"))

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
        agent.run = Mock(return_value=_result("done"))

        swarm = SwarmAgent(agents={"a": agent}, entry_agent="a")
        swarm.run("test task")

        call_kwargs = agent.run.call_args
        ctx = call_kwargs[1]["initial_context"]
        # Should not raise
        json.dumps(ctx)


class TestAMemberThatStopsEndsTheSwarmWithTheValue:
    """A member that stopped on a budget or a cancel (its ``RunResult``), or raised a run-ending error, ends
    the swarm like a spent budget (D-004, D-029): a value, never a raise, and not one more failed member."""

    def test_a_member_that_returns_a_cancel_ends_the_swarm_cancelled(self):
        stopped = _result(
            "", status=Status.ABORTED, reason=Reason.CANCELLED, stop_reason="cancelled"
        )
        member = Mock()
        member.run = Mock(return_value=stopped)
        result = SwarmAgent(agents={"a": member}, entry_agent="a").run("task")
        assert (result.status, result.reason) == (Status.ABORTED, Reason.CANCELLED)

    def test_a_member_that_returns_a_spent_budget_ends_the_swarm_budget_spent(self):
        stopped = _result("", status=Status.ABORTED, reason=Reason.BUDGET_SPENT)
        a = _agent("one", context={"next_agent": "b"})
        b = Mock()
        b.run = Mock(return_value=stopped)
        result = SwarmAgent(agents={"a": a, "b": b}, entry_agent="a").run("task")
        assert (result.status, result.reason) == (Status.ABORTED, Reason.BUDGET_SPENT)

    def test_a_member_that_raises_a_cancel_ends_the_swarm_with_the_value(self):
        from fsm_llm.engine.context import RunCancelledError

        member = Mock()
        member.run = Mock(side_effect=RunCancelledError())
        result = SwarmAgent(agents={"a": member}, entry_agent="a").run("task")
        assert (result.status, result.reason) == (Status.ABORTED, Reason.CANCELLED)

    def test_add_agent_does_not_mutate_the_callers_dict(self):
        mine = {"a": _agent()}
        swarm = SwarmAgent(agents=mine, entry_agent="a")
        swarm.add_agent("b", _agent())
        assert list(mine) == ["a"]
        assert sorted(swarm.agents) == ["a", "b"]


class TestTheMemberContract:
    """D-008, D-029: a member is an ``Agent``; its ``next_agent`` is read from ``outputs``."""

    def test_a_member_that_returns_anything_but_a_run_result_is_a_type_error(self):

        member = Mock()
        # the shape of a result a host object might return: it has the fields but is no ``RunResult``
        member.run = Mock(
            return_value=SimpleNamespace(
                answer="x", status=Status.OK, outputs={"next_agent": "b"}
            )
        )
        swarm = SwarmAgent(agents={"a": member, "b": _agent()}, entry_agent="a")
        with pytest.raises(TypeError, match="not a RunResult"):
            swarm.run("task")

    def test_the_result_is_a_run_result_with_the_keys_an_agent_result_has(self):
        a = _agent("one", iterations=2, calls=1, context={"next_agent": "b"})
        b = _agent("two", iterations=3)
        result = SwarmAgent(agents={"a": a, "b": b}, entry_agent="a").run("task")
        assert isinstance(result, RunResult) and result.success
        assert result.detail["stop_reason"] == "answered"
        assert result.detail["iterations_used"] == 5
        assert result.detail["tools_used"] == ["t"]
        assert result.detail["trace"]["total_iterations"] == 5
        assert result.outputs["_swarm_handoff_chain"] == ["a", "b"]

    def test_a_swarm_of_real_agents_runs_and_hands_the_next_agent_over(self):
        """Plan f2de25c6 step 5.1 (R5): ``create_agent`` builds ``Agent`` members. Red on the parent: the
        swarm read ``result.trace`` and ``result.final_context`` of a ``RunResult`` and raised. A member
        whose handler writes ``next_agent`` into its context hands over (the swarm reads ``outputs``); a
        member that writes none ends the swarm."""
        from fsm_llm import create_handler
        from fsm_llm.agents import Agent
        from fsm_llm.handlers import HandlerTiming
        from tests.pattern_runs import ScriptedModel

        hand_over = (
            create_handler("hand_over")
            .at(HandlerTiming.POST_PROCESSING)
            .do(lambda ctx: {"next_agent": "b"})
        )
        first = Agent("debate", llm_interface=ScriptedModel(), handlers=[hand_over])
        second = Agent("debate", llm_interface=ScriptedModel())
        swarm = SwarmAgent(agents={"a": first, "b": second}, entry_agent="a")
        result = swarm.run("a question")
        assert isinstance(result, RunResult)
        assert result.outputs["_swarm_handoff_chain"] == ["a", "b"]
        assert result.outputs["_swarm_handoff_count"] == 1
        assert result.detail["iterations_used"] > 0
        alone = SwarmAgent(agents={"a": second}, entry_agent="a").run("a question")
        assert alone.outputs["_swarm_handoff_chain"] == [
            "a"
        ]  # a member that writes none ends it


def _make_mock_agent(answer: str, context: dict | None = None):
    """Create a mock agent that returns a fixed answer."""
    agent = Mock()
    agent.run = Mock(return_value=_result(answer, context=context))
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
        assert result.outputs["_swarm_handoff_count"] == 0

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
        assert result.outputs["_swarm_handoff_count"] == 1
        assert result.outputs["_swarm_handoff_chain"] == ["a", "b"]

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
        assert result.outputs["_swarm_handoff_count"] == 3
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
        """A swarm whose wall-clock budget is spent ends ``aborted/budget_spent`` as a VALUE (D-004,
        D-029; it raised ``AgentTimeoutError``), even though each individual sub-agent hand-off
        completes quickly enough to never trip its own per-call timeout and handoff_count never
        reaches max_handoffs."""
        import time

        from fsm_llm.agents.swarm import SwarmAgent

        def _slow_handoff(*args, **kwargs):
            time.sleep(0.05)
            return _result("Handing off", context={"next_agent": "a"})

        agent_a = Mock()
        agent_a.run = Mock(side_effect=_slow_handoff)

        swarm = SwarmAgent(
            agents={"a": agent_a},
            entry_agent="a",
            max_handoffs=10_000,
            timeout_seconds=0.01,
        )
        result = swarm.run("loop forever")
        assert (result.status, result.reason) == (Status.ABORTED, Reason.BUDGET_SPENT)
        assert result.detail["budget"] == "seconds" and result.detail["limit"] == 0.01

    def test_a_bad_timeout_is_refused(self, subtests):
        for bad in [0, -1, float("inf"), float("nan"), True, "9"]:
            with subtests.test(bad=bad):
                with pytest.raises(ValueError, match="timeout_seconds"):
                    SwarmAgent(
                        agents={"a": _agent()}, entry_agent="a", timeout_seconds=bad
                    )

    def test_config_is_no_keyword_any_more(self):
        with pytest.raises(TypeError, match="config"):
            SwarmAgent(agents={"a": _agent()}, entry_agent="a", config=object())  # type: ignore[call-arg]


class TestSwarmNeedsNoModel:
    """Review gate 1 sweep: a swarm builds no API, so it owns no model.

    The root autouse fixture sets ``LLM_MODEL``; this test deletes it. The
    swarm keeps its own ``timeout_seconds`` only, and its members hold their own interfaces.
    """

    def test_a_swarm_of_mock_members_builds_and_runs_without_llm_model(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.delenv("LLM_MODEL", raising=False)
        swarm = SwarmAgent(agents={"a": _agent("hello")}, entry_agent="a")
        assert swarm.timeout_seconds > 0
        assert swarm.run("task").answer == "hello"

    def test_a_given_timeout_is_kept_as_is(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.delenv("LLM_MODEL", raising=False)
        swarm = SwarmAgent(agents={"a": _agent()}, entry_agent="a", timeout_seconds=7.0)
        assert swarm.timeout_seconds == 7.0
