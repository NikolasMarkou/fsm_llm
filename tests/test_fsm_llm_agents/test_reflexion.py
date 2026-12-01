from __future__ import annotations

"""Tests for fsm_llm.agents.reflexion module and Reflexion FSM definition."""

from typing import Any, ClassVar

import pytest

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
from fsm_llm.agents.fsm_definitions import build_reflexion_fsm
from fsm_llm.agents.handlers.limiters import ThinkTurnLimiter
from fsm_llm.agents.react import ReactAgent
from fsm_llm.agents.reflexion import ReflexionAgent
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
from tests.test_fsm_llm_agents.support import (
    SequenceMockLLM,
    _bug_fixes_make_registry,
)


def _search(params):
    return f"Results for: {params.get('query', '')}"


def _calculate(params):
    return eval(params.get("expression", "0"))


def _make_registry() -> ToolRegistry:
    """Create a registry with dummy tools."""
    registry = ToolRegistry()
    registry.register_function(_search, name="search", description="Search the web")
    registry.register_function(
        _calculate, name="calculate", description="Calculate expression"
    )
    return registry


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

    def test_create_with_custom_evaluation_fn(self):
        registry = _make_registry()
        eval_fn = lambda ctx: EvaluationResult(passed=True, score=1.0)  # noqa: E731
        agent = ReflexionAgent(tools=registry, evaluation_fn=eval_fn)
        assert agent.evaluation_fn is eval_fn

    def test_create_without_evaluation_fn(self):
        registry = _make_registry()
        agent = ReflexionAgent(tools=registry)
        assert agent.evaluation_fn is None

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
    """Tests for build_reflexion_fsm function."""

    def test_basic_fsm_structure(self):
        registry = _make_registry()
        fsm = build_reflexion_fsm(registry)

        assert fsm["name"] == "reflexion_agent"
        assert fsm["initial_state"] == "think"
        assert "persona" in fsm
        assert "states" in fsm

    def test_fsm_is_valid_definition(self):
        """The generated FSM should be parseable as an FSMDefinition."""
        registry = _make_registry()
        fsm = build_reflexion_fsm(registry)
        fsm_def = FSMDefinition(**fsm)
        assert fsm_def.name == "reflexion_agent"

    def test_fsm_has_all_required_states(self):
        registry = _make_registry()
        fsm = build_reflexion_fsm(registry)
        expected_states = {"think", "act", "evaluate", "reflect", "conclude"}
        assert set(fsm["states"].keys()) == expected_states

    def test_fsm_has_exactly_five_states(self):
        registry = _make_registry()
        fsm = build_reflexion_fsm(registry)
        assert len(fsm["states"]) == 5

    def test_think_transitions_to_act_and_conclude(self):
        registry = _make_registry()
        fsm = build_reflexion_fsm(registry)
        targets = {t["target_state"] for t in fsm["states"]["think"]["transitions"]}
        assert targets == {"act", "conclude"}

    def test_act_transitions(self):
        registry = _make_registry()
        fsm = build_reflexion_fsm(registry)
        targets = {t["target_state"] for t in fsm["states"]["act"]["transitions"]}
        assert targets == {"evaluate", "conclude"}

    def test_evaluate_transitions_to_conclude_and_reflect(self):
        registry = _make_registry()
        fsm = build_reflexion_fsm(registry)
        targets = {t["target_state"] for t in fsm["states"]["evaluate"]["transitions"]}
        assert targets == {"conclude", "reflect"}

    def test_reflect_transitions_to_think(self):
        registry = _make_registry()
        fsm = build_reflexion_fsm(registry)
        targets = {t["target_state"] for t in fsm["states"]["reflect"]["transitions"]}
        assert targets == {"think"}

    def test_conclude_is_terminal(self):
        registry = _make_registry()
        fsm = build_reflexion_fsm(registry)
        assert fsm["states"]["conclude"]["transitions"] == []

    def test_states_have_extraction_instructions(self):
        """States that extract data carry typed fields; conclude extracts nothing."""
        registry = _make_registry()
        fsm = build_reflexion_fsm(registry)
        assert "extraction_instructions" not in fsm["states"]["conclude"]
        # think, evaluate and reflect extract only typed per-field values
        # (D-009 of plan 06a5ec0a) and write no Pass-2 prose.
        expected = {
            "think": {"tool_name", "tool_input", "should_terminate"},
            "evaluate": {
                "evaluation_passed",
                "evaluation_score",
                "evaluation_feedback",
            },
            "reflect": {"reflection", "lessons"},
        }
        for state_name, fields in expected.items():
            state = fsm["states"][state_name]
            assert state["extraction_instructions"] == ""
            assert state["response_instructions"] == ""
            assert {fc["field_name"] for fc in state["field_extractions"]} == fields
            for fc in state["field_extractions"]:
                assert "agent_trace" not in fc["context_keys"]
        # Every key a state requires has an explicit typed config (no
        # auto-minted "any" config reading all context).
        for state_name in ("evaluate", "reflect"):
            state = fsm["states"][state_name]
            typed = {fc["field_name"] for fc in state["field_extractions"]}
            assert set(state["required_context_keys"]) <= typed
        reflect_cfgs = fsm["states"]["reflect"]["field_extractions"]
        assert all("episodic_memory" in fc["context_keys"] for fc in reflect_cfgs)

    def test_states_have_response_instructions(self):
        """Terminal states should have non-empty response_instructions.
        Intermediate states (think, act) may use empty string to skip Pass 2."""
        registry = _make_registry()
        fsm = build_reflexion_fsm(registry)
        for state_name in fsm["states"]:
            state = fsm["states"][state_name]
            if state_name in ("conclude",):
                assert "response_instructions" in state, (
                    f"State '{state_name}' is missing response_instructions"
                )
                assert len(state["response_instructions"]) > 0

    def test_think_state_has_tool_info(self):
        registry = _make_registry()
        fsm = build_reflexion_fsm(registry)
        think = fsm["states"]["think"]
        tool_name_cfg = think["field_extractions"][0]
        assert tool_name_cfg["field_name"] == "tool_name"
        assert "search" in tool_name_cfg["extraction_instructions"]
        assert "calculate" in tool_name_cfg["extraction_instructions"]
        # The episodic memory stays visible to every think field prompt.
        assert all(
            "episodic_memory" in fc["context_keys"] for fc in think["field_extractions"]
        )

    def test_task_never_changes_the_definition(self):
        # The task is only a semantic registry's retrieval query: a plain
        # registry gives one definition, one description (D-002 and D-008
        # of plan a555dcfe).
        registry = _make_registry()
        fsm = build_reflexion_fsm(registry, task_description="Some task")
        assert fsm == build_reflexion_fsm(registry)

    def test_default_task_description(self):
        registry = _make_registry()
        fsm = build_reflexion_fsm(registry)
        assert (
            "reflexion" in fsm["description"].lower()
            or "evaluation" in fsm["description"].lower()
        )

    def test_persona_mentions_reflect(self):
        registry = _make_registry()
        fsm = build_reflexion_fsm(registry)
        assert (
            "reflect" in fsm["persona"].lower() or "critique" in fsm["persona"].lower()
        )


# ---------------------------------------------------------------------------
# Reflexion models
# ---------------------------------------------------------------------------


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

    def test_reflexion_states_match_fsm_state_names(self):
        """Constants should match the actual FSM state names."""
        registry = _make_registry()
        fsm = build_reflexion_fsm(registry)
        state_names = set(fsm["states"].keys())

        constant_values = {
            ReflexionStates.THINK,
            ReflexionStates.ACT,
            ReflexionStates.EVALUATE,
            ReflexionStates.REFLECT,
            ReflexionStates.CONCLUDE,
        }
        assert state_names == constant_values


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
    """Turn-1 ``should_terminate=True`` with no tool must not conclude (D-008)."""

    def test_turn_one_terminate_without_tool_goes_to_act(self):
        agent = ReflexionAgent(
            tools=_make_registry(),
            config=AgentConfig(max_iterations=6),
            llm_interface=_FieldMapLLM(_ANSWER_FROM_MEMORY),
        )
        result, states = _run_recording_states(agent)

        assert len(states) >= 2, "Reflexion concluded on turn 1 with no tool"
        assert states[1] == "act"
        assert result.answer
        assert len(states) <= 3 * 6

    @pytest.mark.parametrize("state", ["think", "act"])
    def test_conclude_edge_needs_observation_or_forced_stop(self, state):
        fsm = build_reflexion_fsm(_make_registry())
        terminate = {ContextKeys.SHOULD_TERMINATE: True}

        assert not _conclude_passes(fsm, state, terminate)
        assert _conclude_passes(
            fsm, state, {**terminate, ContextKeys.OBSERVATION_COUNT: 1}
        )
        assert _conclude_passes(
            fsm, state, {**terminate, ContextKeys.MAX_ITERATIONS_REACHED: True}
        )
        assert not _conclude_passes(
            fsm,
            state,
            {ContextKeys.SHOULD_TERMINATE: False, ContextKeys.OBSERVATION_COUNT: 3},
        )

    @pytest.mark.parametrize("approval", [False, True])
    def test_think_keeps_unconditional_act_fallback(self, approval):
        fsm = build_reflexion_fsm(_make_registry(), include_approval_state=approval)
        fallback = [
            t
            for t in fsm["states"]["think"]["transitions"]
            if t["target_state"] == "act"
        ]
        assert len(fallback) == 1
        assert not fallback[0].get("conditions")

    def test_evaluate_conclude_needs_observation_or_forced_stop(self):
        """Review W3: a self-evaluated pass with no tool run must not conclude."""
        fsm = build_reflexion_fsm(_make_registry())
        passed = {ContextKeys.EVALUATION_PASSED: True}

        assert not _conclude_passes(fsm, "evaluate", passed)
        assert _conclude_passes(
            fsm, "evaluate", {**passed, ContextKeys.OBSERVATION_COUNT: 1}
        )
        assert _conclude_passes(
            fsm, "evaluate", {**passed, ContextKeys.MAX_ITERATIONS_REACHED: True}
        )
        assert not _conclude_passes(
            fsm,
            "evaluate",
            {ContextKeys.EVALUATION_PASSED: False, ContextKeys.OBSERVATION_COUNT: 3},
        )

    def test_self_passed_memory_answer_reflects_until_the_forced_stop(self):
        """Pre-fix: think, act, evaluate, conclude with zero tools (3 turns)."""
        field_map = {**_ANSWER_FROM_MEMORY, ContextKeys.EVALUATION_PASSED: True}
        agent = ReflexionAgent(
            tools=_make_registry(),
            config=AgentConfig(max_iterations=8),
            llm_interface=_FieldMapLLM(field_map),
        )
        result, states = _run_recording_states(agent)

        assert "reflect" in states, states
        assert result.final_context.get(ContextKeys.MAX_ITERATIONS_REACHED) is True
        assert len(states) <= 3 * 8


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
    """Plan bae35b90 step 13, D-012 (agents audit bug 10, a limit that needs a
    budget decision): a run that never concludes gets N think turns and N - 1
    tool turns in the ReAct family, and FEWER in Reflexion, whose cycle is four
    transitions against the three per unit of N that the ``N * 3`` step ceiling
    (and the stop margin taken from it) allows. N = 2 never reflects. The
    sequences are the states LEFT, ``*`` marks the exit that raised the flag;
    this pins what AGENTS.md records, it is no endorsement of the shortfall."""

    @pytest.mark.parametrize(
        ("cls", "budget", "exits", "tools"),
        [
            (ReflexionAgent, 2, "think act* evaluate*", 1),
            (
                ReflexionAgent,
                3,
                "think act evaluate reflect think act* evaluate*",
                2,
            ),
            (
                ReflexionAgent,
                4,
                "think act evaluate reflect think act evaluate reflect think* act*",
                2,
            ),
            (ReactAgent, 2, "think act* think", 1),
            (ReactAgent, 3, "think act think act* think", 2),
        ],
        ids=["reflexion-2", "reflexion-3", "reflexion-4", "react-2", "react-3"],
    )
    def test_exits_and_tool_runs_of_a_run_that_never_concludes(
        self, monkeypatch, cls, budget, exits, tools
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
        agent = cls(
            tools=registry,
            config=AgentConfig(max_iterations=budget, model="mock/m"),
            llm_interface=_ScriptedBehaviourLLM(_BUDGET_MODES["tool_fail_eval"]),
        )

        result = agent.run("t")

        assert " ".join(seen) == exits
        assert len(ran) == tools
        assert result.success is False


class _RecordingBehaviourLLM(_ScriptedBehaviourLLM):
    """A scripted model that records the fields it was asked to extract."""

    def __init__(self, script: dict[str, Any]) -> None:
        super().__init__(script)
        self.asked: list[str] = []

    def extract_field(self, request: FieldExtractionRequest) -> FieldExtractionResponse:
        self.asked.append(request.field_name)
        return super().extract_field(request)


def _raise_boom(context: dict[str, Any]) -> EvaluationResult:
    raise RuntimeError("verifier down")


class TestEvaluationFnFailsClosed:
    """F-AR-03 (plan 5ed71cf2): an ``evaluation_fn`` that raises, or returns
    something that is not an ``EvaluationResult``, is a FAILED evaluation, as
    for EvaluatorOptimizer. Pre-fix core swallowed the handler error and the
    evaluate state extracted the model's own verdict (``evaluation_passed``
    True shipped an unverified answer as a success)."""

    _SCRIPT: ClassVar[dict[str, Any]] = {
        "tool_name": "none",
        "should_terminate": True,
        "evaluation_passed": True,
        "evaluation_score": 0.9,
        "evaluation_feedback": "model says fine",
    }

    def _run(self, evaluation_fn: Any, max_iterations: int = 4):
        llm = _RecordingBehaviourLLM(self._SCRIPT)
        agent = ReflexionAgent(
            tools=_make_registry(),
            evaluation_fn=evaluation_fn,
            config=AgentConfig(max_iterations=max_iterations, model="mock/m"),
            llm_interface=llm,
        )
        return agent.run("t"), llm

    @pytest.mark.parametrize(
        "bad_fn",
        [
            _raise_boom,
            lambda ctx: True,
            lambda ctx: {"passed": True, "score": 1.0},
            lambda ctx: None,
        ],
        ids=["raises", "bool", "dict", "none"],
    )
    def test_bad_evaluation_fn_is_a_failed_evaluation(self, bad_fn):
        result, llm = self._run(bad_fn)

        assert "evaluation_passed" not in llm.asked
        assert result.final_context[ContextKeys.EVALUATION_PASSED] is False
        assert result.final_context[ContextKeys.EVALUATION_SCORE] == 0.0
        assert result.final_context[ContextKeys.EVALUATION_FEEDBACK].startswith(
            "Evaluation error:"
        )
        assert result.success is False

    def test_a_good_evaluation_fn_still_decides(self):
        result, llm = self._run(
            lambda ctx: EvaluationResult(passed=True, score=0.7, feedback="ok")
        )

        assert "evaluation_passed" not in llm.asked
        assert result.final_context[ContextKeys.EVALUATION_PASSED] is True
        assert result.final_context[ContextKeys.EVALUATION_FEEDBACK] == "ok"


class TestReflexionEvaluationFnActuallyCalled:
    """
    Verify that a user-provided evaluation_fn is actually invoked during
    the Reflexion evaluate state.

    Previously the fn was dead code because the run-loop tried to detect
    the EVALUATE state via ``get_data()["_current_state"]`` which always
    returned None (internal keys are stripped). The fix registers the fn
    as a CONTEXT_UPDATE handler on the EVALUATE state.
    """

    def test_evaluation_fn_is_called(self):
        """evaluation_fn must be called at least once during agent execution."""
        from fsm_llm.agents.reflexion import ReflexionAgent

        registry = _bug_fixes_make_registry()

        # Track whether evaluation_fn fires
        eval_called = {"count": 0}

        def mock_eval_fn(context: dict[str, Any]) -> EvaluationResult:
            eval_called["count"] += 1
            return EvaluationResult(passed=True, score=1.0, feedback="good")

        # Build extraction sequence for the Reflexion FSM.
        # Only states with required_context_keys trigger extract_field
        # calls. States without required_context_keys (like act) are
        # skipped in the sequence.
        # Flow: think -> act -> evaluate -> conclude
        #
        # NOTE: The evaluate state extraction must NOT include
        # evaluation_passed because the transition evaluator re-merges
        # raw extraction data on top of handler context updates. The
        # evaluation_fn handler sets evaluation_passed in context; if
        # the extraction also has it, the extraction value wins.
        extraction_sequence = [
            # 1. think state: select tool (has required_context_keys)
            {
                "tool_name": "search",
                "tool_input": {"query": "test"},
                "reasoning": "searching",
            },
            # 2. evaluate state: LLM extraction (has required_context_keys)
            {"evaluation_score": 0.5, "evaluation_feedback": "partial"},
            # 3. conclude state: final answer (has required_context_keys)
            {"final_answer": "The answer is 42."},
        ]

        mock_llm = SequenceMockLLM(extraction_sequence)
        config = AgentConfig(max_iterations=10, timeout_seconds=30.0)

        agent = ReflexionAgent(
            tools=registry,
            config=config,
            evaluation_fn=mock_eval_fn,
            llm_interface=mock_llm,
        )

        result = agent.run("What is 6 times 7?")

        # The critical assertion: evaluation_fn must have been called
        assert eval_called["count"] >= 1, (
            "evaluation_fn was never called — the bug is back "
            "(evaluation_fn was dead code)"
        )
        assert result.success is True

    def test_evaluation_fn_result_drives_transition(self):
        """When evaluation_fn returns passed=True, the agent should conclude
        (not reflect). When it returns passed=False, the agent should reflect."""
        from fsm_llm.agents.reflexion import ReflexionAgent

        registry = _bug_fixes_make_registry()

        eval_results: list[bool] = []

        def failing_eval_fn(context: dict[str, Any]) -> EvaluationResult:
            """First call fails, second call passes."""
            call_num = len(eval_results)
            if call_num == 0:
                eval_results.append(False)
                return EvaluationResult(
                    passed=False, score=0.2, feedback="insufficient"
                )
            eval_results.append(True)
            return EvaluationResult(passed=True, score=0.9, feedback="good")

        # Only states with required_context_keys trigger extract_field.
        # Flow: think -> act -> evaluate (fail) -> reflect -> think
        #       -> act -> evaluate (pass) -> conclude
        #
        # NOTE: evaluate state extraction must NOT include evaluation_passed
        # (see note in test_evaluation_fn_is_called for rationale).
        extraction_sequence = [
            # 1. think: select tool (has required_context_keys)
            {
                "tool_name": "search",
                "tool_input": {"query": "test"},
                "reasoning": "searching",
            },
            # 2. evaluate: LLM extraction (has required_context_keys)
            {"evaluation_score": 0.3},
            # 3. reflect: produce reflection (has required_context_keys)
            {
                "reflection": "I should try a different approach",
                "lessons": ["be more specific"],
            },
            # 4. think again: select tool (has required_context_keys)
            {
                "tool_name": "search",
                "tool_input": {"query": "refined test"},
                "reasoning": "retrying",
            },
            # 5. evaluate again: LLM extraction (has required_context_keys)
            {"evaluation_score": 0.9},
            # 6. conclude: final answer (has required_context_keys)
            {"final_answer": "The refined answer is 42."},
        ]

        mock_llm = SequenceMockLLM(extraction_sequence)
        config = AgentConfig(max_iterations=15, timeout_seconds=30.0)

        agent = ReflexionAgent(
            tools=registry,
            config=config,
            evaluation_fn=failing_eval_fn,
            llm_interface=mock_llm,
        )

        result = agent.run("What is the meaning of life?")

        # evaluation_fn was called exactly twice (fail then pass)
        assert len(eval_results) == 2
        assert eval_results[0] is False
        assert eval_results[1] is True
        assert result.success is True
