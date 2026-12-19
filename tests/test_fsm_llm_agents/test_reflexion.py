from __future__ import annotations

"""Tests for fsm_llm.agents.reflexion module and Reflexion FSM definition."""

from typing import Any

from fsm_llm.agents import Agent
from fsm_llm.agents.constants import (
    ContextKeys,
)
from fsm_llm.core.definitions import (
    DataExtractionResponse,
    FieldExtractionRequest,
    FieldExtractionResponse,
    FSMDefinition,
    ResponseGenerationRequest,
    ResponseGenerationResponse,
)
from fsm_llm.core.expressions import evaluate_logic
from fsm_llm.llm import LLMInterface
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


class TestReflexionModels:
    """Tests for Reflexion-specific Pydantic models."""


# ---------------------------------------------------------------------------
# Reflexion constants
# ---------------------------------------------------------------------------


class TestReflexionConstants:
    """Tests for Reflexion-specific constants."""


# ---------------------------------------------------------------------------
# D-008: conclude needs tool evidence (plan-2026-09-24T091842-c1d5bfbc)
# ---------------------------------------------------------------------------


class _FieldMapLLM(LLMInterface):
    """Mock LLM returning ``field_map[name]`` for every extracted field."""

    def __init__(self, field_map: dict[str, Any]) -> None:
        self.model = "mock-model"
        self.field_map = field_map

    def extract_field(self, request: FieldExtractionRequest) -> FieldExtractionResponse:
        value = self.field_map.get(request.field_name)
        return FieldExtractionResponse(
            field_name=request.field_name,
            value=value,
            confidence=0.9 if value is not None else 0.0,
            reasoning="mock",
            is_valid=value is not None,
        )

    def generate_response(
        self, request: ResponseGenerationRequest
    ) -> ResponseGenerationResponse:
        return ResponseGenerationResponse(
            message="final answer", message_type="response", reasoning="mock"
        )


def _run_recording_states(agent: Any) -> tuple[Any, list[str]]:
    """Run the agent; return (result, state before each loop turn)."""
    states: list[str] = []

    def _hook(api: Any, conversation_id: str, iteration: int) -> None:
        states.append(api.get_current_state(conversation_id))

    watch(agent, on_step=_hook)
    return agent.run("What is 2 + 2?"), states


def _conclude_conditions(fsm: dict[str, Any], state: str) -> list[dict[str, Any]]:
    for transition in fsm["states"][state]["transitions"]:
        if transition["target_state"] == "conclude":
            return transition["conditions"]
    raise AssertionError(f"{state} has no conclude edge")


def _conclude_passes(fsm: dict[str, Any], state: str, ctx: dict[str, Any]) -> bool:
    return all(
        bool(evaluate_logic(c["logic"], ctx)) for c in _conclude_conditions(fsm, state)
    )


_ANSWER_FROM_MEMORY: dict[str, Any] = {
    ContextKeys.TOOL_NAME: ContextKeys.NO_TOOL,
    ContextKeys.TOOL_INPUT: {},
    ContextKeys.SHOULD_TERMINATE: True,
    ContextKeys.EVALUATION_PASSED: False,
    ContextKeys.EVALUATION_SCORE: 0.1,
    ContextKeys.REFLECTION: "use a tool",
    ContextKeys.FINAL_ANSWER: "4",
}


class TestReflexionConcludeNeedsEvidence:
    """Turn-1 ``should_terminate=True`` with no tool must not conclude (D-008), on the graph: the
    ``premature`` state sends the run back to think with the instruction to use a tool first."""


_BUDGET_MODES: dict[str, dict[str, Any]] = {
    "memory": {
        "tool_name": "none",
        "should_terminate": True,
        "evaluation_passed": True,
    },
    "tool_fail_eval": {
        "tool_name": "search",
        "tool_input": {"q": "a"},
        "should_terminate": False,
        "evaluation_passed": False,
    },
    "tool_pass": {
        "tool_name": "search",
        "tool_input": {"q": "a"},
        "should_terminate": True,
        "evaluation_passed": True,
    },
    "none_noterm": {
        "tool_name": "none",
        "should_terminate": False,
        "evaluation_passed": False,
    },
    "missing_eval": {
        "tool_name": "search",
        "tool_input": {"q": "a"},
        "should_terminate": True,
    },
}


class _ScriptedBehaviourLLM(LLMInterface):
    """One fixed model behaviour; a field outside the script is not extracted."""

    def __init__(self, script: dict[str, Any]) -> None:
        self.model = "mock"
        self.values = {
            "evaluation_score": 0.5,
            "final_answer": "ANS",
            "reasoning": "r",
            "reflection": "x",
            **script,
        }

    def extract_field(self, request: FieldExtractionRequest) -> FieldExtractionResponse:
        name = request.field_name
        known = name in self.values
        return FieldExtractionResponse(
            field_name=name,
            value=self.values.get(name),
            confidence=0.9 if known else 0.0,
            reasoning="m",
            is_valid=known,
        )

    def extract_bulk_data(self, request: Any) -> DataExtractionResponse:
        return DataExtractionResponse(extracted_data={})

    def generate_response(
        self, request: ResponseGenerationRequest
    ) -> ResponseGenerationResponse:
        return ResponseGenerationResponse(
            message="R", message_type="response", reasoning="m"
        )


class TestForcedStopFromEvaluate:
    """DECISION plan-2026-09-24T091842-c1d5bfbc/D-008 (review P2-W3): every
    budget ends cleanly. Pre-fix, ``max_iterations=1`` raised
    BudgetExhaustedError in 3 of these 5 behaviours: ``evaluate`` had no exit
    on the forced stop alone, so the run cycled evaluate -> reflect -> think
    to the 3-turn ceiling."""


class TestThinkTurnsPerLimit:
    """A graph run counts think turns, as ``AgentSettings.max_iterations`` says (D-017 of plan
    b6b24aef): a run that never concludes gets N think turns and N - 1 tool turns."""


class _RecordingBehaviourLLM(_ScriptedBehaviourLLM):
    """A scripted model that records the fields it was asked to extract."""

    def __init__(self, script: dict[str, Any]) -> None:
        super().__init__(script)
        self.asked: list[str] = []

    def extract_field(self, request: FieldExtractionRequest) -> FieldExtractionResponse:
        self.asked.append(request.field_name)
        return super().extract_field(request)
