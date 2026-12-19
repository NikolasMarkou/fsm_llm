from __future__ import annotations

"""Tests for fsm_llm.agents.reasoning_react module."""


from unittest.mock import MagicMock, patch

import pytest

from fsm_llm.agents import Agent
from fsm_llm.agents.constants import ContextKeys
from fsm_llm.core.codes import Status
from fsm_llm.core.results import RunResult
from fsm_llm.tools import ToolCall, ToolRegistry
from fsm_llm.tools.errors import ToolExecutionError
from tests.test_fsm_llm_agents.support import (
    SequenceMockLLM,
    _bug_fixes_make_registry,
)


def _dummy_tool(params):
    """Dummy tool for testing."""
    return "dummy result"


class TestReasoningReactAgentImport:
    """Tests for optional import handling."""


class TestReasonReToolAutoRegistration:
    """Tests for auto-registration of the reason pseudo-tool."""


class TestReasoningReactAgentConfig:
    """Tests for reasoning_react agent configuration."""

    def test_custom_config(self):
        """Should accept custom config."""

        registry = ToolRegistry()
        registry.register_function(_dummy_tool, name="search", description="Search")

        agent = Agent("reasoning_react", registry, max_iterations=5)

        assert agent.config.max_iterations == 5

    def test_empty_registry_gets_only_reason_tool(self):
        """An empty registry does not raise: 'reason' is auto-registered before
        Agent's non-empty check, so the agent holds exactly that tool."""

        agent = Agent("reasoning_react", ToolRegistry())

        assert [t.name for t in agent.tools.list_tools()] == ["reason"]


def _answered(answer="solved", **detail):
    """A stand-in for the agent's solve, answering *answer*."""
    return MagicMock(
        return_value=RunResult(status=Status.OK, answer=answer, detail=detail)
    )


def _run(tool_input, *, registry=None, tool="reason", solve=None, task="Is 97 prime?"):
    """One run that picks *tool* once, then concludes. Returns (agent, solve, result)."""

    llm = SequenceMockLLM(
        [
            {"tool_name": tool, "tool_input": tool_input, "reasoning": "use it"},
            {"tool_name": "none", "should_terminate": True, "reasoning": "done"},
            {"final_answer": "Yes, it is a prime number."},
        ]
    )
    solve = solve or _answered()
    agent = Agent(
        "reasoning_react",
        registry if registry is not None else ToolRegistry(),
        max_iterations=6,
        model="mock/model",
        llm_interface=llm,
    )
    agent._solve = solve
    return agent, solve, agent.run(task)


def _observations(result):
    return " ".join(result.outputs.get(ContextKeys.OBSERVATIONS) or [])


class TestReasonToolInputAndShadowing:
    """The engine reasons on the model's ``problem`` or not at all (D-010 of plan 86494fb1)."""

    @pytest.mark.parametrize(
        "tool_input", [None, {}, {"problem": ""}, {"problem": "  "}]
    )
    def test_a_blank_problem_is_refused_and_the_task_is_not_used(self, tool_input):
        _agent, solve, result = _run(tool_input)
        solve.assert_not_called()
        assert "[TOOL FAILED]" in _observations(result)
        assert "inputs_missing" in _observations(result)

    def test_the_named_problem_is_what_the_engine_receives(self):
        _agent, solve, result = _run({"problem": "Is 91 prime?"})
        solve.assert_called_once_with("Is 91 prime?")
        assert "Structured reasoning result" in _observations(result)
        assert "solved" in _observations(result)

    def test_the_callers_registry_is_not_changed(self):
        registry = _bug_fixes_make_registry()
        before = list(registry.list_tools())
        agent, _solve, _result = _run({"problem": "p"}, registry=registry)
        assert list(registry.list_tools()) == before
        assert "reason" not in registry and "reason" in agent.tools

    def test_registry_subclass_behaviour_is_kept(self):
        """A CachingToolRegistry still caches through the agent's view."""
        from fsm_llm.agents.tool_registries import CachingToolRegistry

        runs: list[object] = []

        def lookup(params):
            runs.append(params)
            return "found"

        registry = CachingToolRegistry()
        registry.register_function(lookup, name="lookup", description="Lookup")
        agent = Agent("reasoning_react", registry)
        assert "reason" not in registry  # caller registry not mutated
        for _ in range(2):
            call = ToolCall(tool_name="lookup", parameters={"q": "x"})
            assert agent.tools.execute(call).success
        assert len(runs) == 1
        assert registry.cache_hits == 1


class TestReasonToolSolveFailure:
    """A solve that raises or does not end ``ok`` (e.g. a spent budget, D-014 of plan
    944e2692) becomes a failed tool call, never a crash of the run."""


class TestReasonToolRunsASolve:
    """The ``reason`` tool runs a real solve on the agent's interface."""


class TestTheSolveIsFoundByName:
    """Plan e2f26d0e step 6.6: `agents` imports no `reasoning`; the entry point serves it."""

    def test_a_registry_without_the_solve_is_a_failed_tool_call_and_one_warning(self):
        from fsm_llm.engine.executables import ExecutableRegistry

        agent = Agent(
            "reasoning_react",
            ToolRegistry(),
            llm_interface=SequenceMockLLM([]),
            reasoning_registry=ExecutableRegistry(),
        )
        with (
            patch("fsm_llm.agents.reasoning_tool.logger") as logger,
            pytest.raises(
                ToolExecutionError, match=r"reasoning\.solve is not available"
            ),
        ):
            agent._solve("Is 91 prime?")
        logger.warning.assert_called_once()


def _agent_run(tool_input, *, registry=None, tool="reason", solve=None, **kw):
    """The ``_run`` of the class, on ``Agent("reasoning_react")``: one run that picks *tool* once, then concludes."""
    from fsm_llm.agents import Agent

    llm = SequenceMockLLM(
        [
            {"tool_name": tool, "tool_input": tool_input, "reasoning": "use it"},
            {"tool_name": "none", "should_terminate": True, "reasoning": "done"},
            {"final_answer": "Yes, it is a prime number."},
        ]
    )
    solve = solve or _answered()
    agent = Agent(
        "reasoning_react",
        registry if registry is not None else ToolRegistry(),
        llm_interface=llm,
        max_iterations=6,
        **kw,
    )
    agent._solve = solve
    return agent, solve, agent.run("Is 97 prime?")


def _agent_observations(result):
    return " ".join(result.outputs.get(ContextKeys.OBSERVATIONS) or [])


class TestReasoningReactOnAgent:
    """``Agent("reasoning_react")`` (plan f2de25c6 step 4.3, D-028): the rows of the class above on the engine body."""

    def test_an_empty_registry_gets_only_the_reason_tool_and_runs_as_reasoning_react(
        self,
    ):
        from fsm_llm.agents import Agent

        agent = Agent("reasoning_react", llm_interface=SequenceMockLLM([]))
        assert [t.name for t in agent.tools.list_tools()] == ["reason"]
        assert agent.envelope.id == "react"
        assert agent._agent_type == "reasoning_react"

    @pytest.mark.parametrize(
        "tool_input", [None, {}, {"problem": ""}, {"problem": "  "}]
    )
    def test_a_blank_problem_is_refused_and_the_task_is_not_used(self, tool_input):
        _agent, solve, result = _agent_run(tool_input)
        solve.assert_not_called()
        assert "[TOOL FAILED]" in _agent_observations(result)
        assert "inputs_missing" in _agent_observations(result)

    def test_the_named_problem_is_what_the_engine_receives(self):
        _agent, solve, result = _agent_run({"problem": "Is 91 prime?"})
        solve.assert_called_once_with("Is 91 prime?")
        assert "Structured reasoning result" in _agent_observations(result)
        assert "solved" in _agent_observations(result)

    def test_registry_subclass_behaviour_is_kept(self):
        from fsm_llm.agents import Agent
        from fsm_llm.agents.tool_registries import CachingToolRegistry

        runs: list[object] = []

        def lookup(params):
            runs.append(params)
            return "found"

        registry = CachingToolRegistry()
        registry.register_function(lookup, name="lookup", description="Lookup")
        agent = Agent("reasoning_react", registry, llm_interface=SequenceMockLLM([]))
        for _ in range(2):
            call = ToolCall(tool_name="lookup", parameters={"q": "x"})
            assert agent.tools.execute(call).success
        assert len(runs) == 1 and registry.cache_hits == 1

    def test_a_registry_without_the_solve_is_a_failed_tool_call_and_one_warning(self):
        from fsm_llm.agents import Agent
        from fsm_llm.engine.executables import ExecutableRegistry

        agent = Agent(
            "reasoning_react",
            ToolRegistry(),
            llm_interface=SequenceMockLLM([]),
            reasoning_registry=ExecutableRegistry(),
        )
        with (
            patch("fsm_llm.agents.reasoning_tool.logger") as logger,
            pytest.raises(
                ToolExecutionError, match=r"reasoning\.solve is not available"
            ),
        ):
            agent._solve("Is 91 prime?")
        logger.warning.assert_called_once()

    def test_an_interface_is_built_from_the_model_when_none_was_given(self):
        from fsm_llm.agents import Agent

        agent = Agent(
            "reasoning_react",
            ToolRegistry(),
            model="mock/model",
            reasoning_model="mock/reasoner",
        )
        interface = agent._solve_context.resolve_llm()
        assert interface.model == "mock/reasoner"
