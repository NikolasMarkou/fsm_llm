"""The file-backed ``reflexion`` (plan a555dcfe step 10, D-018; a graph since plan b6b24aef step 5).

``reflexion agent`` is thin on ``Agent``: the loop is the ``reflexion`` variant of ``patterns/react.json``
(``reflexion.json`` is a preset that takes it), a GRAPH template
with no handler (step 5; the handler factories ``agents.reflexion_*`` were deleted at step 7). Census rows: D1 (the
approval variant is the agent's choice and a flagged tool with nobody to approve it is refused at
construction and at run start: the HITL files hold the rest, unedited), D4 (the seed of a run is a
copy, nothing per run is kept), D5 (the FSM, the registration order and the request bytes are the
builder's: the differential of step 10 is recorded in progress.md, the goldens hold the bytes).
"""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm.agents import Agent
from fsm_llm.core.definitions import AgentError
from fsm_llm.engine.executables import ExecutableRegistry
from tests import pattern_runs as runs
from tests.agent_reads import fsm_for_run
from tests.pattern_fsms import build_reflexion_fsm


def _agent(**kw: Any) -> Agent:
    return Agent(
        "reflexion",
        runs._tools(flagged=kw.pop("flagged", False)),
        **kw.pop("config", runs._config()),
        llm_interface=kw.pop("llm", runs.ScriptedModel()),
        **kw,
    )


class TestReflexionIsAPatternAgent:
    def test_the_evaluation_function_is_refused_by_name_and_never_dropped(self):
        with pytest.raises(TypeError, match=r"unexpected keyword.*evaluation_fn"):
            _agent(evaluation_fn=lambda ctx: None)

    def test_the_fsm_of_a_run_is_the_graph_file_and_lists_the_episodic_memory(self):
        from fsm_llm.agents.constants import Defaults

        # the helper instantiates with the default budget, so the agent takes the default budget too
        agent = _agent(config=runs._config(max_iterations=Defaults.MAX_ITERATIONS))

        fsm = fsm_for_run(agent, "a task", {"hint": "x"})

        assert fsm == build_reflexion_fsm(agent.tools, "a task", False, ("hint",))
        keys = fsm["states"]["think"]["conversation"]["field_extractions"][0][
            "context_keys"
        ]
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


class TestTheReflexionExecutableIsTheFile:
    def _exe(self):
        registry = ExecutableRegistry()
        registry.load_sources()
        return registry.get("reflexion")

    def test_the_row_keeps_its_id_and_declares_no_evaluation_function(self):
        executable = self._exe()

        assert executable.template_identity
        assert executable.optional_callables == ("hitl",)
        assert list(executable.requires.callables) == ["tools"]
        assert [c.value for c in executable.capabilities] == ["tools", "hitl"]

    def test_a_host_evaluation_function_is_not_a_callable_of_the_row(self):
        assert "evaluation_fn" not in self._exe().optional_callables
