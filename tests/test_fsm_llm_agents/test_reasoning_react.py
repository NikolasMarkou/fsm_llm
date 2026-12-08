from __future__ import annotations

"""Tests for fsm_llm.agents.reasoning_react module."""


from unittest.mock import MagicMock, patch

import pytest

from fsm_llm.agents.constants import ContextKeys, ReasoningIntegrationKeys
from fsm_llm.agents.definitions import AgentConfig
from fsm_llm.tools import ToolCall, ToolRegistry
from tests.test_fsm_llm_agents.support import (
    SequenceMockLLM,
    _bug_fixes_make_registry,
)


def _dummy_tool(params):
    """Dummy tool for testing."""
    return "dummy result"


class TestReasoningIntegrationKeys:
    def test_reason_tool_name_is_the_one_name(self):
        names = [k for k in vars(ReasoningIntegrationKeys) if not k.startswith("_")]
        assert names == ["REASONING_TOOL_NAME"]
        assert ReasoningIntegrationKeys.REASONING_TOOL_NAME == "reason"


class TestReasoningReactAgentImport:
    """Tests for optional import handling."""

    def test_import_succeeds_when_reasoning_available(self):
        """fsm_llm.reasoning ships in every install, so the import never fails."""
        from fsm_llm.agents.reasoning_react import ReasoningReactAgent

        assert ReasoningReactAgent is not None

    def test_conditional_import_in_init(self):
        """ReasoningReactAgent is imported unconditionally (reasoning always ships)."""
        import fsm_llm.agents
        from fsm_llm.agents.reasoning_react import ReasoningReactAgent

        assert "ReasoningReactAgent" in fsm_llm.agents.__all__
        assert fsm_llm.agents.ReasoningReactAgent is ReasoningReactAgent


class TestReasonReToolAutoRegistration:
    """Tests for auto-registration of the reason pseudo-tool."""

    def test_reason_tool_auto_registered(self):
        """ReasoningReactAgent should auto-register a 'reason' tool."""
        from fsm_llm.agents.reasoning_react import ReasoningReactAgent

        registry = ToolRegistry()
        registry.register_function(_dummy_tool, name="search", description="Search")

        assert "reason" not in registry

        agent = ReasoningReactAgent(tools=registry)

        assert "reason" in agent.tools
        assert len(agent.tools) == 2

    def test_existing_reason_tool_not_overwritten(self):
        """If 'reason' already exists in registry, don't overwrite it."""
        from fsm_llm.agents.reasoning_react import ReasoningReactAgent

        def custom_fn(params):
            return "custom reason"

        registry = ToolRegistry()
        registry.register_function(_dummy_tool, name="search", description="Search")
        registry.register_function(
            custom_fn, name="reason", description="Custom reason"
        )

        agent = ReasoningReactAgent(tools=registry)

        # Should keep the original function
        assert agent.tools.get("reason").execute_fn is custom_fn


class _StubRunError(Exception):
    """Raised by the stubbed ``_standard_run`` so run() never reaches an LLM."""


class TestReasoningReactOutputSchema:
    """run() builds the loop FSM with the config's ``output_schema``, as
    ``ReactAgent`` does, so ``conclude`` extracts the schema fields."""

    def _built_fsm(self, config):
        from fsm_llm.agents.reasoning_react import ReasoningReactAgent

        registry = ToolRegistry()
        registry.register_function(_dummy_tool, name="search", description="Search")
        agent = ReasoningReactAgent(tools=registry, config=config)
        built = []

        def capture(task, fsm_def, *args, **kwargs):
            built.append(fsm_def)
            raise _StubRunError

        with patch.object(agent, "_standard_run", side_effect=capture):
            with pytest.raises(_StubRunError):
                agent.run("test task")
        return built[0]

    def test_conclude_requires_the_schema_fields(self):
        from pydantic import BaseModel

        class Verdict(BaseModel):
            verdict_label: str
            confidence_score: float

        fsm_def = self._built_fsm(AgentConfig(output_schema=Verdict))
        required = fsm_def["states"]["conclude"].get("required_context_keys") or []
        assert {"verdict_label", "confidence_score"} <= set(required)

    def test_no_schema_adds_no_field_keys(self):
        fsm_def = self._built_fsm(AgentConfig())
        required = fsm_def["states"]["conclude"].get("required_context_keys") or []
        assert "verdict_label" not in required


class TestReasoningReactAgentConfig:
    """Tests for ReasoningReactAgent configuration."""

    def test_default_config(self):
        """Should accept default config."""
        from fsm_llm.agents.reasoning_react import ReasoningReactAgent

        registry = ToolRegistry()
        registry.register_function(_dummy_tool, name="search", description="Search")

        agent = ReasoningReactAgent(tools=registry)

        assert agent.config.max_iterations == 10  # default

    def test_custom_config(self):
        """Should accept custom config."""
        from fsm_llm.agents.reasoning_react import ReasoningReactAgent

        registry = ToolRegistry()
        registry.register_function(_dummy_tool, name="search", description="Search")
        config = AgentConfig(max_iterations=5)

        agent = ReasoningReactAgent(tools=registry, config=config)

        assert agent.config.max_iterations == 5

    def test_empty_registry_gets_only_reason_tool(self):
        """An empty registry does not raise: 'reason' is auto-registered before
        BaseAgent's non-empty check, so the agent holds exactly that tool."""
        from fsm_llm.agents.reasoning_react import ReasoningReactAgent

        agent = ReasoningReactAgent(tools=ToolRegistry())

        assert [t.name for t in agent.tools.list_tools()] == ["reason"]


_ENGINE = "fsm_llm.agents.reasoning_react.ReasoningEngine"


def _run(tool_input, *, registry=None, tool="reason", engine=None, task="Is 97 prime?"):
    """One run that picks *tool* once, then concludes. Returns (agent, engine, result)."""
    from fsm_llm.agents.reasoning_react import ReasoningReactAgent

    llm = SequenceMockLLM(
        [
            {"tool_name": tool, "tool_input": tool_input, "reasoning": "use it"},
            {"tool_name": "none", "should_terminate": True, "reasoning": "done"},
            {"final_answer": "Yes, it is a prime number."},
        ]
    )
    if engine is None:
        engine = MagicMock()
        engine.solve_problem.return_value = ("solved", {})
    with patch(_ENGINE, return_value=engine):
        agent = ReasoningReactAgent(
            tools=registry if registry is not None else ToolRegistry(),
            config=AgentConfig(max_iterations=6, model="mock/model"),
            llm_interface=llm,
        )
    return agent, engine, agent.run(task)


def _observations(result):
    return " ".join(result.final_context.get(ContextKeys.OBSERVATIONS) or [])


class TestReasonToolInputAndShadowing:
    """The engine reasons on the model's ``problem`` or not at all (D-010 of plan 86494fb1)."""

    @pytest.mark.parametrize(
        "tool_input", [None, {}, {"problem": ""}, {"problem": "  "}]
    )
    def test_a_blank_problem_is_refused_and_the_task_is_not_used(self, tool_input):
        _agent, engine, result = _run(tool_input)
        engine.solve_problem.assert_not_called()
        assert "[TOOL FAILED]" in _observations(result)
        assert "inputs_missing" in _observations(result)

    def test_the_named_problem_is_what_the_engine_receives(self):
        _agent, engine, result = _run({"problem": "Is 91 prime?"})
        engine.solve_problem.assert_called_once_with("Is 91 prime?")
        assert "Structured reasoning result" in _observations(result)
        assert "solved" in _observations(result)

    def test_user_reason_tool_is_the_one_invoked(self):
        calls: list[object] = []

        def user_reason(params):
            calls.append(params)
            return "user reasoning"

        registry = ToolRegistry()
        registry.register_function(
            user_reason, name="reason", description="The user's own reason tool"
        )
        agent, engine, result = _run({"problem": "p"}, registry=registry)
        assert agent.tools is registry
        assert len(agent.tools) == 1  # no reasoning tool added
        engine.solve_problem.assert_not_called()
        assert len(calls) == 1
        assert "user reasoning" in _observations(result)

    def test_the_callers_registry_is_not_changed(self):
        registry = _bug_fixes_make_registry()
        before = list(registry.list_tools())
        agent, _engine, _result = _run({"problem": "p"}, registry=registry)
        assert list(registry.list_tools()) == before
        assert "reason" not in registry and "reason" in agent.tools

    def test_registry_subclass_behaviour_is_kept(self):
        """A CachingToolRegistry still caches through the agent's view."""
        from fsm_llm.agents.reasoning_react import ReasoningReactAgent
        from fsm_llm.agents.tool_registries import CachingToolRegistry

        runs: list[object] = []

        def lookup(params):
            runs.append(params)
            return "found"

        registry = CachingToolRegistry()
        registry.register_function(lookup, name="lookup", description="Lookup")
        agent = ReasoningReactAgent(tools=registry)
        assert "reason" not in registry  # caller registry not mutated
        for _ in range(2):
            call = ToolCall(tool_name="lookup", parameters={"q": "x"})
            assert agent.tools.execute(call).success
        assert len(runs) == 1
        assert registry.cache_hits == 1


class TestReasonToolEngineFailure:
    """An engine that raises (e.g. a spent solve budget, D-014 of plan
    944e2692) becomes a failed tool call, never a crash of the run."""

    def test_spent_budget_is_a_failed_tool_call(self):
        from fsm_llm import RunBudgetExceededError
        from fsm_llm.reasoning import ReasoningExecutionError

        error = ReasoningExecutionError(
            "Reasoning did not finish within 170 steps",
            details={"conversation_id": "c", "partial_context": {}},
        )
        error.__cause__ = RunBudgetExceededError("steps", 170, 170)
        engine = MagicMock()
        engine.solve_problem.side_effect = error
        _agent, _engine, result = _run({"problem": "Is 91 prime?"}, engine=engine)

        assert "[TOOL FAILED]" in _observations(result)
        assert "Structured reasoning result" not in _observations(result)
        assert result.success is True


class TestReasoningReactIsAReactAgent:
    def test_it_is_the_graph_react_with_its_own_agent_type(self):
        from fsm_llm.agents import ReactAgent
        from fsm_llm.agents.reasoning_react import ReasoningReactAgent

        agent = ReasoningReactAgent(tools=ToolRegistry())
        assert isinstance(agent, ReactAgent)
        assert agent._graph and agent.envelope.id == "react"
        assert agent._agent_type == "reasoning_react"
        states = agent._fsm_for_run("t", None)["states"]
        assert states["run_tool"]["call"]["choose"]["targets"] == ["reason"]


class TestReasoningReactAgentInterception:
    """The ``reason`` tool calls ``ReasoningEngine.solve_problem``; every other
    tool runs as the registry has it."""

    def test_reasoning_engine_invoked_for_reason_tool(self):
        """When the LLM picks tool_name='reason', ReasoningEngine.solve_problem
        must be called."""
        from fsm_llm.agents.reasoning_react import ReasoningReactAgent

        registry = _bug_fixes_make_registry()

        # Only states with required_context_keys trigger extract_field.
        # Flow: think -> run_<tool> -> think -> conclude
        extraction_sequence = [
            # 1. think: select the "reason" tool (has required_context_keys)
            {
                "tool_name": "reason",
                "tool_input": {"problem": "Is 97 prime?"},
                "reasoning": "I need structured reasoning",
            },
            # 2. think: terminate after reasoning (has required_context_keys)
            {"tool_name": "none", "should_terminate": True, "reasoning": "done"},
            # 3. conclude: final answer (has required_context_keys)
            {"final_answer": "Yes, 97 is a prime number."},
        ]

        mock_llm = SequenceMockLLM(extraction_sequence)
        config = AgentConfig(max_iterations=10, timeout_seconds=30.0)

        # Patch ReasoningEngine to track if solve_problem is called
        with patch(
            "fsm_llm.agents.reasoning_react.ReasoningEngine"
        ) as MockReasoningEngine:
            mock_engine_instance = MagicMock()
            mock_engine_instance.solve_problem.return_value = (
                "97 is prime because it has no divisors other than 1 and itself.",
                {
                    "reasoning_trace": {
                        "reasoning_types_used": ["analytical"],
                        "final_confidence": 0.95,
                    }
                },
            )
            MockReasoningEngine.return_value = mock_engine_instance

            agent = ReasoningReactAgent(
                tools=registry,
                config=config,
                llm_interface=mock_llm,
            )

            result = agent.run("Is 97 prime?")

            # The critical assertion: solve_problem was called, not the placeholder
            mock_engine_instance.solve_problem.assert_called_once()
            call_args = mock_engine_instance.solve_problem.call_args
            assert "97" in call_args[0][0] or "97" in str(call_args)

            assert result.success is True

    def test_non_reason_tool_delegates_normally(self):
        """When the LLM picks a regular tool (not 'reason'), the engine is not
        asked."""
        from fsm_llm.agents.reasoning_react import ReasoningReactAgent

        # Only states with required_context_keys trigger extract_field.
        # Flow: think -> run_<tool> -> think -> conclude
        extraction_sequence = [
            # 1. think: select regular "search" tool (has required_context_keys)
            {
                "tool_name": "search",
                "tool_input": {"query": "hello world"},
                "reasoning": "need to search first",
            },
            # 2. think: terminate (has required_context_keys)
            {"tool_name": "none", "should_terminate": True, "reasoning": "done"},
            # 3. conclude: final answer (has required_context_keys)
            {"final_answer": "Hello world results."},
        ]

        registry = _bug_fixes_make_registry()
        mock_llm = SequenceMockLLM(extraction_sequence)
        config = AgentConfig(max_iterations=10, timeout_seconds=30.0)

        with patch(
            "fsm_llm.agents.reasoning_react.ReasoningEngine"
        ) as MockReasoningEngine:
            mock_engine_instance = MagicMock()
            MockReasoningEngine.return_value = mock_engine_instance

            agent = ReasoningReactAgent(
                tools=registry,
                config=config,
                llm_interface=mock_llm,
            )

            result = agent.run("Search hello world")

            # ReasoningEngine.solve_problem should NOT have been called
            mock_engine_instance.solve_problem.assert_not_called()
            assert result.success is True
