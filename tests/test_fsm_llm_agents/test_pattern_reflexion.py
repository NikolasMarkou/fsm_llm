"""The file-backed ``reflexion`` (plan a555dcfe step 10, D-018; a graph since plan b6b24aef step 5).

``ReflexionAgent`` is thin on ``PatternAgent``: the loop is ``patterns/reflexion.json``, a GRAPH template
with no handler (step 5). The library factories ``agents.reflexion_*`` of ``TestTheFactories`` are the
handler form of the old loop; they stay until step 7 deletes them with their tests. Census rows: D1 (the
approval variant is the agent's choice and a flagged tool with nobody to approve it is refused at
construction and at run start: the HITL files hold the rest, unedited), D4 (the seed of a run is a
copy, nothing per run is kept), D5 (the FSM, the registration order and the request bytes are the
builder's: the differential of step 10 is recorded in progress.md, the goldens hold the bytes).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from fsm_llm.agents import ReflexionAgent, create_agent
from fsm_llm.agents.base import BaseAgent, accepts_tools
from fsm_llm.agents.constants import ContextKeys, StopReason
from fsm_llm.agents.definitions import EvaluationResult
from fsm_llm.agents.handlers import library_react as lib
from fsm_llm.agents.handlers.context import HandlerContext
from fsm_llm.agents.pattern_agent import PatternAgent
from fsm_llm.core.definitions import AgentError
from fsm_llm.engine.executables import ExecutableRegistry
from tests import pattern_runs as runs
from tests.pattern_fsms import build_reflexion_fsm
from tests.test_fsm_llm_agents.support import _FakeApi


def _agent(**kw: Any) -> ReflexionAgent:
    return ReflexionAgent(
        runs._tools(flagged=kw.pop("flagged", False)),
        config=runs._config(),
        llm_interface=kw.pop("llm", runs.ScriptedModel()),
        **kw,
    )


def _ctx(**kw: Any) -> HandlerContext:
    return HandlerContext(tools=runs._tools(), **kw)


class TestReflexionIsAPatternAgent:
    def test_the_hierarchy_the_names_and_the_attributes_callers_read(self):
        assert ReflexionAgent.__mro__[:3] == (ReflexionAgent, PatternAgent, BaseAgent)
        assert "run" not in vars(ReflexionAgent)
        agent = _agent(max_reflections=2)
        assert agent.max_reflections == 2 and agent._graph is True
        assert not hasattr(agent, "evaluation_fn")
        assert accepts_tools(ReflexionAgent)
        assert type(create_agent("reflexion", runs._tools())) is ReflexionAgent

    def test_the_evaluation_function_is_refused_by_name_and_never_dropped(self):
        with pytest.raises(AgentError, match=r"evaluation_fn=\) was removed"):
            _agent(evaluation_fn=lambda ctx: None)

    def test_the_fsm_of_a_run_is_the_graph_file_and_lists_the_episodic_memory(self):
        from fsm_llm.agents.constants import Defaults

        # the helper instantiates with the default budget, so the agent takes the default budget too
        agent = _agent()
        agent.config = agent.config.model_copy(
            update={"max_iterations": Defaults.MAX_ITERATIONS}
        )
        agent._options["max_iterations"] = Defaults.MAX_ITERATIONS

        fsm = agent._fsm_for_run("a task", {"hint": "x"})

        assert fsm == build_reflexion_fsm(agent.tools, "a task", False, ("hint",))
        keys = fsm["states"]["think"]["field_extractions"][0]["context_keys"]
        assert keys == [
            "task",
            "observations",
            "agent_feedback",
            "episodic_memory",
            "hint",
        ]

    def test_max_reflections_is_an_option_of_the_instance_and_the_run_budget_follows_it(
        self,
    ):
        assert _agent(max_reflections=1)._options["max_reflections"] == 1
        assert _agent(max_reflections=9)._options["max_reflections"] == 9

    def test_the_graph_registers_no_handler(self):
        agent = _agent(hitl=runs._hitl())
        api = _FakeApi()

        agent._register_handlers(api, agent._handler_context())

        assert api.handlers == []


class TestTheFactories:
    def test_the_evaluator_runs_the_callable_when_the_run_has_one(self):
        fn = lambda ctx: EvaluationResult(passed=True, score=0.5, feedback="ok")  # noqa: E731
        with_fn = lib.reflexion_evaluator(_ctx(callables={"evaluation_fn": fn}))[0]
        without = lib.reflexion_evaluator(_ctx())[0]

        assert with_fn.execute({}) == {
            ContextKeys.EVALUATION_PASSED: True,
            ContextKeys.EVALUATION_SCORE: 0.5,
            ContextKeys.EVALUATION_FEEDBACK: "ok",
        }
        stale = {ContextKeys.EVALUATION_PASSED: True, ContextKeys.EVALUATION_SCORE: 1}
        cleared = without.execute(dict(stale))
        assert all(cleared.get(key) is None for key in stale)

    def test_the_reflector_reads_its_cap_from_the_runs_options(self):
        handler = lib.reflexion_reflector(_ctx(options={"max_reflections": 2}))[0]

        first = handler.execute({ContextKeys.REFLECTION: "r"})
        second = handler.execute(
            {ContextKeys.REFLECTION: "r", ContextKeys.REFLECTION_COUNT: 1}
        )

        assert ContextKeys.SHOULD_TERMINATE not in first
        assert second[ContextKeys.SHOULD_TERMINATE] is True
        assert second[ContextKeys.FORCED_STOP_REASON] == StopReason.FORCED_PASS.value

    @pytest.mark.parametrize("bad", [0, -1, True, "3", 1.5])
    def test_a_cap_below_one_or_not_an_int_is_refused(self, bad):
        with pytest.raises(AgentError, match="max_reflections"):
            lib.reflexion_reflector(_ctx(options={"max_reflections": bad}))

    def test_a_binding_cannot_name_a_driver_key(self):
        named = SimpleNamespace(
            states=(), keys=("_approval_granted",), priority=None, params={}
        )

        with pytest.raises(AgentError, match="never named by a pattern file"):
            lib.reflexion_evaluator(_ctx(), named)


class TestFailClosedAndPerRun:
    def test_a_flagged_tool_with_nobody_to_approve_is_refused_at_both_places(self):
        with pytest.raises(AgentError, match="nobody can approve"):
            _agent(flagged=True)
        agent = _agent()
        agent.tools.register_function(
            lambda params: "x", name="danger", description="d", requires_approval=True
        )

        with pytest.raises(AgentError, match="nobody can approve"):
            agent.run("go")

    def test_two_runs_share_neither_the_context_nor_the_handler_context(self):
        agent = _agent()
        _, first, ctx_one = agent._run_inputs("a", None)
        first["scratch"] = "kept?"
        _, second, ctx_two = agent._run_inputs("a", None)

        assert "scratch" not in second
        assert ctx_one is not ctx_two and ctx_one.scope is not ctx_two.scope
        assert "_handlers" not in vars(agent)

    def test_the_graph_seeds_its_memory_and_counters_in_the_start_state_not_in_the_caller_context(
        self,
    ):
        agent = _agent()
        fsm, context, _ = agent._run_inputs("a", None)

        start_set = fsm["states"]["start"]["set"]
        assert {"episodic_memory", "reflection_count"} <= set(start_set)
        assert ContextKeys.EPISODIC_MEMORY not in context


class TestTheReflexionExecutableIsTheFile:
    def _exe(self):
        registry = ExecutableRegistry()
        registry.load_sources()
        return registry.get("reflexion")

    def test_the_row_keeps_its_id_and_declares_no_evaluation_function(self):
        executable = self._exe()

        assert executable.template_identity
        assert executable.optional_callables == ("hitl", "config")
        assert list(executable.requires.callables) == ["tools"]
        assert [c.value for c in executable.capabilities] == ["tools", "hitl"]

    def test_a_host_evaluation_function_is_not_a_callable_of_the_row(self):
        assert "evaluation_fn" not in self._exe().optional_callables
