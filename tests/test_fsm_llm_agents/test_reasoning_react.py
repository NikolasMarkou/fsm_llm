from __future__ import annotations

"""Tests for fsm_llm.agents.reasoning_react module."""


from unittest.mock import MagicMock, patch

import pytest

from fsm_llm.agents.constants import ContextKeys, ReasoningIntegrationKeys
from fsm_llm.agents.definitions import AgentConfig
from fsm_llm.core.codes import Reason, Status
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


class TestReasoningIntegrationKeys:
    def test_reason_tool_name_is_the_one_name(self):
        names = [k for k in vars(ReasoningIntegrationKeys) if not k.startswith("_")]
        assert names == ["REASONING_TOOL_NAME", "SOLVE_EXECUTABLE_ID"]
        assert ReasoningIntegrationKeys.REASONING_TOOL_NAME == "reason"

    def test_the_solve_id_is_the_one_the_reasoning_package_registers(self):
        from fsm_llm.reasoning.constants import SOLVE_ID

        assert ReasoningIntegrationKeys.SOLVE_EXECUTABLE_ID == SOLVE_ID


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

    def test_a_reason_tool_registered_after_construction_stays_behind_the_agents(self):
        """REACT-05 holds at construction; a late tool of that name is hidden (D-052, plan e2f26d0e)."""
        from fsm_llm.agents.reasoning_react import ReasoningReactAgent

        registry = ToolRegistry()
        registry.register_function(_dummy_tool, name="search", description="Search")
        agent = ReasoningReactAgent(tools=registry)
        agent_reason = agent.tools.get("reason")

        registry.register_function(
            lambda params: "late", name="reason", description="Late", replace=True
        )

        assert (
            agent.tools.get("reason") is agent_reason
        )  # fails safe, no warning needed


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


def _answered(answer="solved", **detail):
    """A stand-in for the agent's solve, answering *answer*."""
    return MagicMock(
        return_value=RunResult(status=Status.OK, answer=answer, detail=detail)
    )


def _run(tool_input, *, registry=None, tool="reason", solve=None, task="Is 97 prime?"):
    """One run that picks *tool* once, then concludes. Returns (agent, solve, result)."""
    from fsm_llm.agents.reasoning_react import ReasoningReactAgent

    llm = SequenceMockLLM(
        [
            {"tool_name": tool, "tool_input": tool_input, "reasoning": "use it"},
            {"tool_name": "none", "should_terminate": True, "reasoning": "done"},
            {"final_answer": "Yes, it is a prime number."},
        ]
    )
    solve = solve or _answered()
    agent = ReasoningReactAgent(
        tools=registry if registry is not None else ToolRegistry(),
        config=AgentConfig(max_iterations=6, model="mock/model"),
        llm_interface=llm,
    )
    agent._solve = solve
    return agent, solve, agent.run(task)


def _observations(result):
    return " ".join(result.final_context.get(ContextKeys.OBSERVATIONS) or [])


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

    def test_user_reason_tool_is_the_one_invoked(self):
        calls: list[object] = []

        def user_reason(params):
            calls.append(params)
            return "user reasoning"

        registry = ToolRegistry()
        registry.register_function(
            user_reason, name="reason", description="The user's own reason tool"
        )
        agent, solve, result = _run({"problem": "p"}, registry=registry)
        assert agent.tools is registry
        assert len(agent.tools) == 1  # no reasoning tool added
        solve.assert_not_called()
        assert len(calls) == 1
        assert "user reasoning" in _observations(result)

    def test_the_callers_registry_is_not_changed(self):
        registry = _bug_fixes_make_registry()
        before = list(registry.list_tools())
        agent, _solve, _result = _run({"problem": "p"}, registry=registry)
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


class TestReasonToolSolveFailure:
    """A solve that raises or does not end ``ok`` (e.g. a spent budget, D-014 of plan
    944e2692) becomes a failed tool call, never a crash of the run."""

    @pytest.mark.parametrize(
        "solve",
        [
            MagicMock(
                return_value=RunResult(
                    status=Status.ABORTED, reason=Reason.BUDGET_SPENT
                )
            ),
            MagicMock(side_effect=RuntimeError("boom")),
        ],
        ids=["spent_budget", "raises"],
    )
    def test_it_is_a_failed_tool_call(self, solve):
        solve.reset_mock()
        _agent, _solve, result = _run({"problem": "Is 91 prime?"}, solve=solve)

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


class TestReasonToolRunsASolve:
    """The ``reason`` tool runs a real solve on the agent's interface."""

    def test_the_observation_is_the_answer_and_its_strategy(self):
        from fsm_llm.agents.reasoning_react import ReasoningReactAgent
        from tests.test_fsm_llm_reasoning.test_engine_scripted import (
            _VALID_SCRIPT,
            _ScriptedLLM,
        )

        llm = _ScriptedLLM(_VALID_SCRIPT)
        agent = ReasoningReactAgent(tools=ToolRegistry(), llm_interface=llm)

        text = agent._reason("Is Socrates mortal?")

        assert text == (
            "Structured reasoning result (type=['deductive']): "
            f"{_VALID_SCRIPT['final_solution']}"
        )
        assert llm.requests and llm.completions

    def test_non_reason_tool_delegates_normally(self):
        _agent, solve, result = _run(
            {"query": "hello world"},
            registry=_bug_fixes_make_registry(),
            tool="search",
        )
        solve.assert_not_called()
        assert result.success is True


class TestTheSolveIsFoundByName:
    """Plan e2f26d0e step 6.6: `agents` imports no `reasoning`; the entry point serves it."""

    def test_a_fresh_process_finds_the_solve_without_importing_reasoning(self):
        import subprocess
        import sys

        code = (
            "import sys\n"
            "import fsm_llm.agents\n"
            "assert 'fsm_llm.reasoning' not in sys.modules\n"
            "from fsm_llm.engine.executables import ExecutableRegistry\n"
            "r = ExecutableRegistry(); r.load_sources()\n"
            "assert r.get('reasoning.solve').kind == 'fsm'\n"
        )
        done = subprocess.run(
            [sys.executable, "-I", "-c", code], capture_output=True, text=True
        )
        assert done.returncode == 0, done.stderr

    def test_a_registry_without_the_solve_is_a_failed_tool_call_and_one_warning(self):
        from fsm_llm.agents.reasoning_react import ReasoningReactAgent
        from fsm_llm.engine.executables import ExecutableRegistry

        agent = ReasoningReactAgent(
            tools=ToolRegistry(),
            llm_interface=SequenceMockLLM([]),
            registry=ExecutableRegistry(),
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

    def test_the_view_holds_the_reason_tool_and_the_callers_registry_is_not_changed(
        self,
    ):
        from fsm_llm.agents import Agent

        registry = _bug_fixes_make_registry()
        before = list(registry.list_tools())
        agent = Agent("reasoning_react", registry, llm_interface=SequenceMockLLM([]))
        assert list(registry.list_tools()) == before
        assert "reason" not in registry and "reason" in agent.tools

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

    def test_a_user_reason_tool_is_the_one_invoked(self):
        calls: list[object] = []

        def user_reason(params):
            calls.append(params)
            return "user reasoning"

        registry = ToolRegistry()
        registry.register_function(
            user_reason, name="reason", description="The user's own reason tool"
        )
        agent, solve, result = _agent_run({"problem": "p"}, registry=registry)
        assert agent.tools is registry and len(agent.tools) == 1
        solve.assert_not_called()
        assert len(calls) == 1
        assert "user reasoning" in _agent_observations(result)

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

    @pytest.mark.parametrize(
        "solve",
        [
            MagicMock(
                return_value=RunResult(
                    status=Status.ABORTED, reason=Reason.BUDGET_SPENT
                )
            ),
            MagicMock(side_effect=RuntimeError("boom")),
        ],
        ids=["spent_budget", "raises"],
    )
    def test_a_solve_that_fails_is_a_failed_tool_call(self, solve):
        solve.reset_mock()
        _agent, _solve, result = _agent_run({"problem": "Is 91 prime?"}, solve=solve)
        assert "[TOOL FAILED]" in _agent_observations(result)
        assert "Structured reasoning result" not in _agent_observations(result)
        assert result.success is True

    def test_a_tool_of_the_caller_delegates_normally(self):
        _agent, solve, result = _agent_run(
            {"query": "hello world"},
            registry=_bug_fixes_make_registry(),
            tool="search",
        )
        solve.assert_not_called()
        assert result.success is True

    def test_the_observation_is_the_answer_and_its_strategy_on_the_agents_interface(
        self,
    ):
        from fsm_llm.agents import Agent
        from tests.test_fsm_llm_reasoning.test_engine_scripted import (
            _VALID_SCRIPT,
            _ScriptedLLM,
        )

        llm = _ScriptedLLM(_VALID_SCRIPT)
        agent = Agent("reasoning_react", ToolRegistry(), llm_interface=llm)

        text = agent._reason("Is Socrates mortal?")

        assert text == (
            "Structured reasoning result (type=['deductive']): "
            f"{_VALID_SCRIPT['final_solution']}"
        )
        assert llm.requests and llm.completions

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

    def test_the_solve_keywords_belong_to_this_id_only(self):
        from fsm_llm.agents import Agent

        for keyword in ("reasoning_model", "reasoning_registry"):
            with pytest.raises(TypeError, match=keyword):
                Agent(
                    "react",
                    _bug_fixes_make_registry(),
                    llm_interface=SequenceMockLLM([]),
                    **{keyword: None},
                )

    def test_the_solve_runs_under_the_agents_context(self):
        # one cancel stops the inner solve too and a shared ledger counts its steps (plan 7efd5cb4 D-009)
        from fsm_llm.agents import Agent
        from fsm_llm.engine.context import CancelToken, RunContext

        token = CancelToken()
        llm = SequenceMockLLM([])
        agent = Agent(
            "reasoning_react",
            ToolRegistry(),
            llm_interface=llm,
            context=RunContext(cancel=token),
        )
        assert agent._solve_context.cancel is token
        assert agent._solve_context.llm_interface is llm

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

    def test_the_requests_and_the_outcome_equal_those_of_the_class(self):
        """The same scripted run on the class and on ``Agent``: every request and the ending are equal (no
        golden row of their own: ``reasoning_react`` has no entry in ``pattern_graph_request_bytes.json``)."""
        from fsm_llm.agents import Agent
        from fsm_llm.agents.reasoning_react import ReasoningReactAgent
        from tests import pattern_runs as runs

        def drive(build):
            model = runs.ScriptedModel("reason", terminate_at=2)
            with runs._frozen_today():
                result = build(model).run(runs._TASK)
            return [runs._request_row(c, r) for c, r in model.log], result

        old_requests, old = drive(
            lambda m: ReasoningReactAgent(
                ToolRegistry(),
                config=AgentConfig(model="m", max_iterations=5),
                llm_interface=m,
            )
        )
        new_requests, new = drive(
            lambda m: Agent(
                "reasoning_react", ToolRegistry(), llm_interface=m, max_iterations=5
            )
        )

        assert len(new_requests) > 3 and new_requests == old_requests
        assert new.answer == old.answer
        assert new.detail["stop_reason"] == old.stop_reason.value
        assert new.detail["iterations_used"] == old.trace.total_iterations

    def test_the_solve_writes_to_the_agents_event_log(self, tmp_path):
        from fsm_llm.agents import Agent
        from fsm_llm.runtime import EventLog

        log = EventLog(tmp_path)
        try:
            agent = Agent(
                "reasoning_react",
                ToolRegistry(),
                llm_interface=SequenceMockLLM([]),
                event_log=log,
            )
            assert agent._solve_context.event_log is log
        finally:
            log.close()
