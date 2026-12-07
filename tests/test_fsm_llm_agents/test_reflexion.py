from __future__ import annotations

"""Tests for fsm_llm.agents.reflexion module and Reflexion FSM definition."""

from typing import Any

import pytest

from fsm_llm.agents import pattern_graph as pg
from fsm_llm.agents.constants import (
    ContextKeys,
    Defaults,
    HandlerNames,
    ReflexionStates,
)
from fsm_llm.agents.definitions import (
    AgentConfig,
    EvaluationResult,
    ReflexionMemory,
)
from fsm_llm.agents.handlers.limiters import ThinkTurnLimiter
from fsm_llm.agents.react import ReactAgent
from fsm_llm.agents.reflexion import ReflexionAgent
from fsm_llm.agents.verified_react import VerifiedReactAgent
from fsm_llm.core.definitions import (
    AgentError,
    DataExtractionResponse,
    FieldExtractionRequest,
    FieldExtractionResponse,
    FSMDefinition,
    ResponseGenerationRequest,
    ResponseGenerationResponse,
)
from fsm_llm.core.expressions import evaluate_logic
from fsm_llm.llm import LLMInterface
from fsm_llm.tools import ToolRegistry
from tests.pattern_fsms import build_reflexion_fsm
from tests.test_fsm_llm_agents.support import (
    _make_registry,
)

# ---------------------------------------------------------------------------
# ReflexionAgent creation
# ---------------------------------------------------------------------------


class TestReflexionAgentCreation:
    """Tests for ReflexionAgent initialization."""

    def test_create_with_tools(self):
        registry = _make_registry()
        agent = ReflexionAgent(tools=registry)
        assert agent.tools is registry
        assert agent.config is not None
        assert agent.hitl is None

    def test_create_with_config(self):
        registry = _make_registry()
        config = AgentConfig(max_iterations=5, model="gpt-4o-mini")
        agent = ReflexionAgent(tools=registry, config=config)
        assert agent.config.max_iterations == 5
        assert agent.config.model == "gpt-4o-mini"

    def test_create_empty_registry_raises(self):
        registry = ToolRegistry()
        with pytest.raises(AgentError, match="empty tool registry"):
            ReflexionAgent(tools=registry)

    def test_create_default_config(self):
        registry = _make_registry()
        agent = ReflexionAgent(tools=registry)
        assert isinstance(agent.config, AgentConfig)
        assert agent.config.max_iterations == Defaults.MAX_ITERATIONS

    def test_evaluation_fn_is_refused_by_name(self):
        """Plan b6b24aef D-002: the evaluation is the model's own ``evaluate`` state of the graph and a
        graph holds no callable, so the keyword is refused (it was a callable the handler path ran)."""
        registry = _make_registry()
        eval_fn = lambda ctx: EvaluationResult(passed=True, score=1.0)  # noqa: E731
        with pytest.raises(AgentError, match=r"evaluation_fn.*removed"):
            ReflexionAgent(tools=registry, evaluation_fn=eval_fn)
        with pytest.raises(AgentError, match=r"evaluation_fn.*removed"):
            ReflexionAgent(tools=registry, evaluation_fn=None)

    def test_create_without_evaluation_fn(self):
        agent = ReflexionAgent(tools=_make_registry())
        assert not hasattr(agent, "evaluation_fn")

    def test_create_with_custom_max_reflections(self):
        registry = _make_registry()
        agent = ReflexionAgent(tools=registry, max_reflections=5)
        assert agent.max_reflections == 5

    @pytest.mark.parametrize("value", [0, -1])
    def test_max_reflections_below_one_is_refused(self, value):
        # Parent: 0 and -1 behaved exactly like 1 (the cap check runs on reflect
        # exit, after one reflection is written).
        with pytest.raises(
            AgentError, match=r"max_reflections must be an int from 1 to"
        ):
            ReflexionAgent(tools=_make_registry(), max_reflections=value)

    def test_max_reflections_one_is_accepted(self):
        agent = ReflexionAgent(tools=_make_registry(), max_reflections=1)
        assert agent.max_reflections == 1

    def test_create_default_max_reflections(self):
        registry = _make_registry()
        agent = ReflexionAgent(tools=registry)
        assert agent.max_reflections == Defaults.MAX_REFLECTIONS

    def test_create_with_hitl(self):
        from fsm_llm.policy import HumanInTheLoop

        registry = _make_registry()
        hitl = HumanInTheLoop(
            approval_policy=lambda call, ctx: True,
            approval_callback=lambda req: True,
        )
        agent = ReflexionAgent(tools=registry, hitl=hitl)
        assert agent.hitl is hitl

    def test_has_register_handlers_method(self):
        registry = _make_registry()
        agent = ReflexionAgent(tools=registry)
        assert hasattr(agent, "_register_handlers")
        assert callable(agent._register_handlers)

    def test_has_run_method(self):
        registry = _make_registry()
        agent = ReflexionAgent(tools=registry)
        assert hasattr(agent, "run")
        assert callable(agent.run)

    def test_stores_tools_reference(self):
        registry = _make_registry()
        agent = ReflexionAgent(tools=registry)
        assert agent.tools is registry
        assert len(agent.tools) == 2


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

    def test_fsm_has_the_reflexion_states(self):
        states = set(build_reflexion_fsm(_make_registry())["states"])
        assert {"think", "evaluate", "reflect", "remember", "conclude"} <= states
        # one call state per tool, nothing named act
        assert {"run_search", "run_calculate"} <= states and "act" not in states

    def test_think_selects_a_tool_or_concludes_and_reflect_goes_on_to_remember(self):
        fsm = build_reflexion_fsm(_make_registry())
        think = {t["target_state"] for t in fsm["states"]["think"]["transitions"]}
        assert think == {"select", "conclude"}
        reflect = {t["target_state"] for t in fsm["states"]["reflect"]["transitions"]}
        assert reflect == {"remember"}

    def test_conclude_leads_only_to_the_silent_ending_states(self):
        fsm = build_reflexion_fsm(_make_registry())
        targets = {t["target_state"] for t in fsm["states"]["conclude"]["transitions"]}
        assert targets <= {"done_ok", "done_forced", "done_stalled"} and targets

    def test_task_never_changes_the_definition(self):
        registry = _make_registry()
        assert build_reflexion_fsm(registry, "task one") == build_reflexion_fsm(
            registry, "task two"
        )


class TestReflexionModels:
    """Tests for Reflexion-specific Pydantic models."""

    def test_evaluation_result_passed(self):
        result = EvaluationResult(passed=True, score=0.95, feedback="Good answer")
        assert result.passed is True
        assert result.score == 0.95
        assert result.feedback == "Good answer"

    def test_evaluation_result_failed(self):
        result = EvaluationResult(passed=False, score=0.3, feedback="Incomplete")
        assert result.passed is False
        assert result.score == 0.3

    def test_evaluation_result_defaults(self):
        result = EvaluationResult(passed=True)
        assert result.score == 0.0
        assert result.feedback == ""
        assert result.criteria_met == []

    def test_evaluation_result_with_criteria(self):
        result = EvaluationResult(
            passed=True,
            score=1.0,
            criteria_met=["accuracy", "completeness"],
        )
        assert len(result.criteria_met) == 2
        assert "accuracy" in result.criteria_met

    def test_reflexion_memory_creation(self):
        mem = ReflexionMemory(episode=1, task_summary="Find X", outcome="Success")
        assert mem.episode == 1
        assert mem.task_summary == "Find X"
        assert mem.outcome == "Success"

    def test_reflexion_memory_timestamp_default(self):
        mem = ReflexionMemory(episode=1)
        assert mem.timestamp is not None

    def test_reflexion_memory_defaults(self):
        mem = ReflexionMemory(episode=1)
        assert mem.task_summary == ""
        assert mem.outcome == ""
        assert mem.reflection == ""
        assert mem.lessons == []

    def test_reflexion_memory_with_lessons(self):
        mem = ReflexionMemory(
            episode=2,
            reflection="Should have searched first",
            lessons=["Search before calculating", "Verify sources"],
        )
        assert len(mem.lessons) == 2
        assert "Search before calculating" in mem.lessons

    def test_reflexion_memory_serialization(self):
        """ReflexionMemory should be serializable to dict."""
        mem = ReflexionMemory(
            episode=1,
            task_summary="test",
            outcome="done",
            reflection="looks good",
            lessons=["lesson1"],
        )
        data = mem.model_dump(mode="json")
        assert data["episode"] == 1
        assert data["task_summary"] == "test"
        assert "timestamp" in data


# ---------------------------------------------------------------------------
# Reflexion constants
# ---------------------------------------------------------------------------


class TestReflexionConstants:
    """Tests for Reflexion-specific constants."""

    def test_reflexion_states_exist(self):
        assert ReflexionStates.THINK == "think"
        assert ReflexionStates.ACT == "act"
        assert ReflexionStates.EVALUATE == "evaluate"
        assert ReflexionStates.REFLECT == "reflect"
        assert ReflexionStates.CONCLUDE == "conclude"

    def test_reflexion_context_keys_exist(self):
        assert hasattr(ContextKeys, "EVALUATION_PASSED")
        assert hasattr(ContextKeys, "EVALUATION_SCORE")
        assert hasattr(ContextKeys, "EVALUATION_FEEDBACK")
        assert hasattr(ContextKeys, "EPISODIC_MEMORY")
        assert hasattr(ContextKeys, "REFLECTION_COUNT")

    def test_reflexion_context_key_values(self):
        assert ContextKeys.EVALUATION_PASSED == "evaluation_passed"
        assert ContextKeys.EVALUATION_SCORE == "evaluation_score"
        assert ContextKeys.EVALUATION_FEEDBACK == "evaluation_feedback"
        assert ContextKeys.EPISODIC_MEMORY == "episodic_memory"
        assert ContextKeys.REFLECTION_COUNT == "reflection_count"

    def test_reflexion_defaults(self):
        assert Defaults.MAX_REFLECTIONS == 3

    def test_reflexion_handler_names(self):
        assert HandlerNames.REFLEXION_EVALUATOR == "ReflexionEvaluator"
        assert HandlerNames.REFLEXION_REFLECTOR == "ReflexionReflector"

    def test_reflexion_state_constants_that_the_graph_shares_keep_their_names(self):
        """``ReflexionStates`` is the handler vocabulary (deleted with the handler code at step 7 of plan
        b6b24aef); the states the graph shares with it keep their names."""
        graph = set(build_reflexion_fsm(_make_registry())["states"])
        assert {
            ReflexionStates.THINK,
            ReflexionStates.EVALUATE,
            ReflexionStates.REFLECT,
            ReflexionStates.CONCLUDE,
        } <= graph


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
    real_hook = agent._on_loop_iteration

    def _hook(api: Any, conversation_id: str, iteration: int) -> None:
        states.append(api.get_current_state(conversation_id))
        real_hook(api, conversation_id, iteration)

    agent._on_loop_iteration = _hook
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

    def test_turn_one_terminate_without_tool_does_not_conclude(self):
        agent = ReflexionAgent(
            tools=_make_registry(),
            config=AgentConfig(max_iterations=6),
            llm_interface=_FieldMapLLM(_ANSWER_FROM_MEMORY),
        )
        result, states = _run_recording_states(agent)

        assert len(states) >= 2, "Reflexion concluded on turn 1 with no tool"
        assert "premature" in states[:6]
        assert result.answer
        assert result.success is False
        assert len(states) <= pg.graph_step_ceiling(6)[0]

    def test_a_terminate_after_a_tool_ran_may_conclude(self):
        agent = ReflexionAgent(
            tools=_make_registry(),
            config=AgentConfig(max_iterations=6),
            llm_interface=_FieldMapLLM(
                {
                    **_ANSWER_FROM_MEMORY,
                    ContextKeys.TOOL_NAME: "search",
                    ContextKeys.TOOL_INPUT: {"q": "a"},
                    ContextKeys.EVALUATION_PASSED: True,
                }
            ),
        )
        result, states = _run_recording_states(agent)
        assert "premature" not in states
        assert result.success is True and result.trace.tools_used == ["search"]

    def test_self_passed_memory_answer_reflects_until_the_forced_stop(self):
        """Pre-fix: think, act, evaluate, conclude with zero tools (3 turns)."""
        field_map = {**_ANSWER_FROM_MEMORY, ContextKeys.EVALUATION_PASSED: True}
        agent = ReflexionAgent(
            tools=_make_registry(),
            config=AgentConfig(max_iterations=8),
            llm_interface=_FieldMapLLM(field_map),
        )
        result, states = _run_recording_states(agent)

        assert result.success is False
        assert result.stop_reason != "answered"
        assert result.trace.tools_used == []
        assert len(states) <= pg.graph_step_ceiling(8)[0]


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

    @pytest.mark.parametrize("budget", [1, 2, 3, 4, 5])
    @pytest.mark.parametrize("mode", sorted(_BUDGET_MODES))
    def test_every_budget_terminates(self, mode, budget):
        ran: list[str] = []
        registry = ToolRegistry()
        registry.register_function(
            lambda q="": ran.append(q) or "res",
            name="search",
            description="d",
            parameter_schema={"properties": {"q": {"type": "string"}}},
        )
        agent = ReflexionAgent(
            tools=registry,
            config=AgentConfig(max_iterations=budget, model="mock/m"),
            llm_interface=_ScriptedBehaviourLLM(_BUDGET_MODES[mode]),
        )
        result = agent.run("t")  # pre-fix: BudgetExhaustedError at budget 1

        assert result.trace.total_iterations <= 3 * budget
        if mode in ("memory", "none_noterm"):
            assert ran == [] and result.success is False


class TestThinkTurnsPerLimit:
    """Plan bae35b90 step 13, D-012 (agents audit bug 10): a run that never concludes gets N think turns
    and N - 1 tool turns in the ReAct family on the HANDLER path (the private base, reached through
    ``VerifiedReactAgent``); the reflexion handler path got fewer (its cycle was four transitions against
    the three per unit of N), and N = 2 never reflected. The graph counts think turns, as
    ``AgentConfig.max_iterations`` says (D-017 of plan b6b24aef): pinned below, and no endorsement of
    the handler's shortfall remains."""

    @pytest.mark.parametrize(
        ("budget", "exits", "tools"),
        [
            (2, "think act* think", 1),
            (3, "think act think act* think", 2),
        ],
        ids=["handler-react-2", "handler-react-3"],
    )
    def test_exits_and_tool_runs_of_a_run_that_never_concludes(
        self, monkeypatch, budget, exits, tools
    ):
        ran: list[str] = []
        registry = ToolRegistry()
        registry.register_function(
            lambda q="": ran.append(q) or "res",
            name="search",
            description="d",
            parameter_schema={"properties": {"q": {"type": "string"}}},
        )
        seen: list[str] = []
        real = ThinkTurnLimiter.check_iteration_limit

        def spy(self: ThinkTurnLimiter, context: dict[str, Any]) -> dict[str, Any]:
            out = real(self, context)
            state = context.get(ContextKeys.CURRENT_STATE) or "think"
            flag = out.get(ContextKeys.MAX_ITERATIONS_REACHED)
            seen.append(state + ("*" if flag else ""))
            return out

        monkeypatch.setattr(ThinkTurnLimiter, "check_iteration_limit", spy)
        agent = VerifiedReactAgent(
            tools=registry,
            config=AgentConfig(max_iterations=budget, model="mock/m"),
            llm_interface=_ScriptedBehaviourLLM(_BUDGET_MODES["tool_fail_eval"]),
        )

        result = agent.run("t")

        assert " ".join(seen) == exits
        assert len(ran) == tools
        assert result.success is False

    @pytest.mark.parametrize("cls", [ReactAgent, ReflexionAgent])
    @pytest.mark.parametrize("budget", [1, 2, 3, 4])
    def test_a_graph_run_that_never_concludes_runs_the_tool_on_all_but_the_last_think_turn(
        self, cls, budget
    ):
        ran: list[str] = []
        registry = ToolRegistry()
        registry.register_function(
            lambda q="": ran.append(q) or "res",
            name="search",
            description="d",
            parameter_schema={"properties": {"q": {"type": "string"}}},
        )
        agent = cls(
            tools=registry,
            config=AgentConfig(max_iterations=budget, model="mock/m"),
            llm_interface=_ScriptedBehaviourLLM(_BUDGET_MODES["tool_fail_eval"]),
        )

        result = agent.run("t")

        assert result.success is False
        # N think turns, the last one concludes: N - 1 tool runs (one when N is 1, the graph still
        # runs the tool of the first turn before it counts the budget spent)
        assert len(ran) == max(1, budget - 1)


class _RecordingBehaviourLLM(_ScriptedBehaviourLLM):
    """A scripted model that records the fields it was asked to extract."""

    def __init__(self, script: dict[str, Any]) -> None:
        super().__init__(script)
        self.asked: list[str] = []

    def extract_field(self, request: FieldExtractionRequest) -> FieldExtractionResponse:
        self.asked.append(request.field_name)
        return super().extract_field(request)
