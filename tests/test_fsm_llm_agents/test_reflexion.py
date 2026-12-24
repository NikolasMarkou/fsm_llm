from __future__ import annotations

"""Tests for fsm_llm.agents.reflexion module and Reflexion FSM definition."""

from typing import Any

from fsm_llm.agents import Agent
from fsm_llm.core.definitions import (
    FSMDefinition,
)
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
    gone (plan b6b24aef step 5); its edges are held for the graph by ``test_graph_templates.py`` and
    ``test_graph_pattern_bytes.py``."""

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
# Reflexion constants
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# D-008: conclude needs tool evidence (plan-2026-09-24T091842-c1d5bfbc)
# ---------------------------------------------------------------------------


def _run_recording_states(agent: Any) -> tuple[Any, list[str]]:
    """Run the agent; return (result, state before each loop turn)."""
    states: list[str] = []

    def _hook(api: Any, conversation_id: str, iteration: int) -> None:
        states.append(api.get_current_state(conversation_id))

    watch(agent, on_step=_hook)
    return agent.run("What is 2 + 2?"), states
