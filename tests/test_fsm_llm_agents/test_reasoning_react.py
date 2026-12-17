from __future__ import annotations

"""Tests for fsm_llm.agents.reasoning_react module."""


from unittest.mock import MagicMock, patch

import pytest

from fsm_llm.agents import Agent
from fsm_llm.agents.constants import ContextKeys, ReasoningIntegrationKeys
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
        """fsm_llm.reasoning ships in every install, so the import never fails: the agent of the id builds."""
        agent = Agent("reasoning_react", ToolRegistry(), model="mock/model")

        assert agent.envelope.id == "react"


class TestReasonReToolAutoRegistration:
    """Tests for auto-registration of the reason pseudo-tool."""

    def test_reason_tool_auto_registered(self):
        """reasoning_react agent should auto-register a 'reason' tool."""

        registry = ToolRegistry()
        registry.register_function(_dummy_tool, name="search", description="Search")

        assert "reason" not in registry

        agent = Agent("reasoning_react", registry)

        assert "reason" in agent.tools
        assert len(agent.tools) == 2

    def test_existing_reason_tool_not_overwritten(self):
        """If 'reason' already exists in registry, don't overwrite it."""

        def custom_fn(params):
            return "custom reason"

        registry = ToolRegistry()
        registry.register_function(_dummy_tool, name="search", description="Search")
        registry.register_function(
            custom_fn, name="reason", description="Custom reason"
        )

        agent = Agent("reasoning_react", registry)

        # Should keep the original function
        assert agent.tools.get("reason").execute_fn is custom_fn

    def test_a_reason_tool_registered_after_construction_stays_behind_the_agents(self):
        """REACT-05 holds at construction; a late tool of that name is hidden (D-052, plan e2f26d0e)."""

        registry = ToolRegistry()
        registry.register_function(_dummy_tool, name="search", description="Search")
        agent = Agent("reasoning_react", registry)
        agent_reason = agent.tools.get("reason")

        registry.register_function(
            lambda params: "late", name="reason", description="Late", replace=True
        )

        assert (
            agent.tools.get("reason") is agent_reason
        )  # fails safe, no warning needed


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


class TestReasonToolRunsASolve:
    """The ``reason`` tool runs a real solve on the agent's interface."""

    def test_the_observation_is_the_answer_and_its_strategy(self):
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

    @pytest.mark.parametrize(
        ("keywords", "model"),
        [({}, "gpt-4o-mini"), ({"reasoning_model": "gpt-4o"}, "gpt-4o")],
    )
    def test_the_solve_sends_the_agents_interface_settings(
        self, monkeypatch, keywords, model
    ):
        """The request the inner solve makes, through the ``reason`` tool, with no interface given."""
        from fsm_llm.agents import Agent

        monkeypatch.setenv("OPENAI_API_KEY", "sk-not-a-real-key")
        sent: list[dict] = []

        def refuse(**kwargs):
            sent.append(kwargs)
            raise RuntimeError("no provider in this test")

        monkeypatch.setattr("fsm_llm.llm.providers.litellm.completion", refuse)
        agent = Agent(
            "reasoning_react",
            ToolRegistry(),
            model="gpt-4o-mini",
            temperature=0.11,
            max_tokens=77,
            seed=7,
            enable_prompt_cache=True,
            **keywords,
        )
        result = agent.tools.execute(
            ToolCall(tool_name="reason", parameters={"problem": "Is 91 prime?"})
        )

        assert not result.success and sent
        first = sent[0]
        assert first["model"] == model
        assert first["temperature"] == 0.11
        assert first["max_tokens"] == 77
        assert first["seed"] == 7
        assert first["caching"] is True

    def test_two_runs_of_the_same_script_send_the_same_requests_and_end_the_same(self):
        """``reasoning_react`` has no entry in ``pattern_graph_request_bytes.json``: the one thing held here is
        that a scripted run is repeatable (the comparison with the deleted class went with it, plan f2de25c6)."""
        from fsm_llm.agents import Agent
        from tests import pattern_runs as runs

        def drive():
            model = runs.ScriptedModel("reason", terminate_at=2)
            agent = Agent(
                "reasoning_react",
                ToolRegistry(),
                model="m",
                max_iterations=5,
                llm_interface=model,
            )
            with runs._frozen_today():
                result = agent.run(runs._TASK)
            return [runs._request_row(c, r) for c, r in model.log], result

        first_requests, first = drive()
        second_requests, second = drive()

        assert len(first_requests) > 3 and first_requests == second_requests
        assert first.answer == second.answer
        assert first.detail["stop_reason"] == second.detail["stop_reason"]
        assert first.detail["iterations_used"] == second.detail["iterations_used"]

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
