from __future__ import annotations

"""Tests for fsm_llm.agents.reflexion module and Reflexion FSM definition."""

import pytest

from fsm_llm.agents import Agent
from fsm_llm.core.codes import Status
from fsm_llm.core.definitions import (
    FSMDefinition,
)
from tests import pattern_runs as runs
from tests.agent_reads import watch
from tests.pattern_fsms import build_reflexion_fsm
from tests.test_fsm_llm_agents.support import (
    _make_registry,
)

# ---------------------------------------------------------------------------
# reflexion agent creation
# ---------------------------------------------------------------------------


class TestReflexionAgentCreation:
    """Tests for reflexion agent initialization."""

    def test_create_with_tools(self):
        registry = _make_registry()
        agent = Agent("reflexion", registry)
        assert agent.tools is registry
        assert agent.config is not None
        assert agent.hitl is None

    def test_create_with_hitl(self):
        from fsm_llm.policy import HumanInTheLoop

        registry = _make_registry()
        hitl = HumanInTheLoop(
            approval_policy=lambda call, ctx: True,
            approval_callback=lambda req: True,
        )
        agent = Agent("reflexion", registry, hitl=hitl)
        assert agent.hitl is hitl


# ---------------------------------------------------------------------------
# Reflexion FSM definition
# ---------------------------------------------------------------------------


class TestReflexionFSM:
    """The reflexion graph the agent runs (``build_reflexion_fsm`` of the tests helper instantiates the
    shipped ``reflexion.json`` as a run does). The five-state handler FSM these tests used to pin is
    gone; its edges are held for the graph by ``test_graph_templates.py`` and
    ``test_graph_pattern_bytes.py``.
    """

    def test_basic_fsm_structure(self):
        fsm = build_reflexion_fsm(_make_registry())

        assert fsm["name"] == "reflexion_graph"
        assert fsm["initial_state"] == "start"
        assert "persona" in fsm
        assert "states" in fsm

    def test_fsm_is_valid_definition(self):
        """The generated FSM should be parseable as an FSMDefinition."""
        fsm_def = FSMDefinition(**build_reflexion_fsm(_make_registry()))
        assert fsm_def.name == "reflexion_graph"

    def test_task_never_changes_the_definition(self):
        registry = _make_registry()
        assert build_reflexion_fsm(registry, "task one") == build_reflexion_fsm(
            registry, "task two"
        )


# ---------------------------------------------------------------------------
# conclude needs tool evidence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pattern", ["react", "reflexion"])
@pytest.mark.parametrize("tool", ["none", "no-such-tool"])
def test_a_stop_before_any_tool_ran_is_no_answer(pattern, tool):
    states: list[str] = []
    agent = Agent(
        pattern,
        runs._tools(),
        max_iterations=6,
        llm_interface=runs.ScriptedModel(tool, terminate_at=1),
    )
    watch(
        agent,
        on_step=lambda api, conversation_id, _: states.append(
            api.get_current_state(conversation_id)
        ),
    )
    result = agent.run("What is 2 + 2?")
    assert "premature" in states
    assert result.status is Status.FAILED
    assert result.detail["tools_used"] == []
