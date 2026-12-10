from __future__ import annotations

"""Tests for fsm_llm.agents.debate module."""


import pytest

from fsm_llm.agents import Agent
from fsm_llm.agents.constants import ContextKeys, Defaults
from fsm_llm.core.definitions import (
    AgentError,
    FieldExtractionRequest,
    FieldExtractionResponse,
    FSMDefinition,
)
from fsm_llm.testing import PromptGroundedLLM
from tests.pattern_fsms import build_debate_fsm
from tests.test_fsm_llm_agents.support import _DecisionLLM, _run_recording_states


class TestDebateAgentCreation:
    """Tests for debate agent initialization."""

    def test_create_with_config_override(self):
        agent = Agent("debate", max_iterations=5, model="gpt-4o")
        assert agent.config.max_iterations == 5
        assert agent.config.model == "gpt-4o"

    @pytest.mark.parametrize("value", [0, -3])
    def test_num_rounds_below_one_is_refused_not_clamped(self, value):
        # Before step 12.8 ``max(1, num_rounds)`` made 0 and -3 a silent 1.
        with pytest.raises(AgentError, match="max_rounds must be an int from 1"):
            Agent("debate", max_rounds=value)

    def test_no_tool_registry_needed(self):
        """debate agent does not require a ToolRegistry."""
        agent = Agent("debate")
        assert not hasattr(agent, "tools") or agent.__dict__.get("tools") is None

    def test_has_run_method(self):
        agent = Agent("debate")
        assert callable(getattr(agent, "run", None))


class TestDebateFSM:
    """Tests for build_debate_fsm function."""

    def test_basic_fsm_structure(self):
        fsm = build_debate_fsm()
        assert fsm["name"] == "debate_agent"
        assert fsm["initial_state"] == "propose"
        assert len(fsm["states"]) == 8

    def test_fsm_has_all_eight_states(self):
        fsm = build_debate_fsm()
        expected = {
            "propose",
            "critique",
            "counter",
            "position",
            "judge",
            "record",
            "conclude",
            "failed",
        }
        assert set(fsm["states"].keys()) == expected

    def test_fsm_is_valid_definition(self):
        """The generated FSM should be parseable as an FSMDefinition."""
        fsm = build_debate_fsm()
        fsm_def = FSMDefinition(**fsm)
        assert fsm_def.name == "debate_agent"

    def test_propose_transitions_to_critique(self):
        fsm = build_debate_fsm()
        targets = {t["target_state"] for t in fsm["states"]["propose"]["transitions"]}
        assert "critique" in targets

    def test_critique_transitions_to_counter(self):
        fsm = build_debate_fsm()
        targets = {t["target_state"] for t in fsm["states"]["critique"]["transitions"]}
        assert "counter" in targets

    def test_counter_reaches_judge_through_the_position_call(self):
        fsm = build_debate_fsm()
        targets = {t["target_state"] for t in fsm["states"]["counter"]["transitions"]}
        assert targets == {"position"}
        position = fsm["states"]["position"]
        assert position["call"]["target"] == "debate_position"
        assert position["call"]["on_failure"] == "failed"
        assert {t["target_state"] for t in position["transitions"]} == {
            "judge",
            "failed",
        }

    def test_judge_transitions_to_conclude_and_record(self):
        fsm = build_debate_fsm()
        targets = {t["target_state"] for t in fsm["states"]["judge"]["transitions"]}
        assert targets == {"conclude", "record"}
        (back,) = fsm["states"]["record"]["transitions"]
        assert back["target_state"] == "propose"

    def test_conclude_is_terminal(self):
        fsm = build_debate_fsm()
        assert fsm["states"]["conclude"]["transitions"] == []

    def test_builder_takes_no_task(self):
        import inspect

        # The task never enters definition text (D-002 of plan a555dcfe).
        assert "task_description" not in inspect.signature(build_debate_fsm).parameters

    def test_default_task_description(self):
        fsm = build_debate_fsm()
        assert fsm["description"] == "Debate agent"

    def test_conclude_priority_higher_than_record(self):
        """Lower priority number = higher confidence in TransitionEvaluator."""
        fsm = build_debate_fsm()
        judge_transitions = fsm["states"]["judge"]["transitions"]
        conclude_priority = None
        record_priority = None
        for t in judge_transitions:
            if t["target_state"] == "conclude":
                conclude_priority = t["priority"]
            elif t["target_state"] == "record":
                record_priority = t["priority"]
        assert conclude_priority is not None
        assert record_priority is not None
        assert conclude_priority < record_priority


class TestDebateConstants:
    """Tests for debate-related constants."""

    def test_context_keys_proposition(self):
        assert ContextKeys.PROPOSITION == "proposition"

    def test_context_keys_critique(self):
        assert ContextKeys.CRITIQUE == "critique"

    def test_context_keys_counter_argument(self):
        assert ContextKeys.COUNTER_ARGUMENT == "counter_argument"

    def test_context_keys_judge_verdict(self):
        assert ContextKeys.JUDGE_VERDICT == "judge_verdict"

    def test_context_keys_debate_rounds(self):
        assert ContextKeys.DEBATE_ROUNDS == "debate_rounds"

    def test_context_keys_current_round(self):
        assert ContextKeys.CURRENT_ROUND == "current_round"

    def test_context_keys_consensus_reached(self):
        assert ContextKeys.CONSENSUS_REACHED == "consensus_reached"

    def test_defaults_max_debate_rounds(self):
        assert Defaults.MAX_DEBATE_ROUNDS == 3


class TestConsensusTypedExtraction:
    """D-009: ``judge`` declares ``consensus_reached`` as a typed bool extraction."""

    def test_judge_declares_bool_extraction(self):
        state = build_debate_fsm()["states"]["judge"]
        fields = {f["field_name"]: f for f in state.get("field_extractions", [])}
        assert fields[ContextKeys.CONSENSUS_REACHED]["field_type"] == "bool"
        FSMDefinition.model_validate(build_debate_fsm(max_rounds=2))

    def test_round_one_consensus_concludes(self):
        agent = Agent(
            "debate",
            max_rounds=3,
            llm_interface=_DecisionLLM(ContextKeys.CONSENSUS_REACHED, [True]),
        )
        _, states = _run_recording_states(agent, "topic")

        assert states.count("judge") == 1

    def test_second_round_consensus_concludes(self):
        agent = Agent(
            "debate",
            max_rounds=3,
            llm_interface=_DecisionLLM(ContextKeys.CONSENSUS_REACHED, [False, True]),
        )
        _, states = _run_recording_states(agent, "topic")

        assert states.count("judge") == 2

    @pytest.mark.parametrize("rounds", [1, 2, 3])
    def test_no_consensus_stops_at_round_cap(self, rounds):
        # The judge extracts False every round; the round cap must still win
        # (at HEAD, 1 round stopped only because consensus was seeded False
        # and never extracted).
        agent = Agent(
            "debate",
            max_rounds=rounds,
            llm_interface=_DecisionLLM(ContextKeys.CONSENSUS_REACHED, [False]),
        )
        result, states = _run_recording_states(agent, "topic")

        assert states.count("judge") == rounds
        assert len(result.outputs[ContextKeys.DEBATE_ROUNDS]) == rounds


class _NullJudgeLLM(_DecisionLLM):
    """Judge fields (``judge_verdict``, ``consensus_reached``) always extract null.

    ``null_keys`` extend the nulls; every other field is plain text. When
    ``consensus`` is given the judge answers that value for ``consensus_reached``
    instead (the non-null control).
    """

    NULL_KEYS = frozenset({ContextKeys.CONSENSUS_REACHED, ContextKeys.JUDGE_VERDICT})

    def __init__(self, consensus: bool | None = None) -> None:
        super().__init__(ContextKeys.CONSENSUS_REACHED, [bool(consensus)])
        self._consensus = consensus

    def extract_field(self, request: FieldExtractionRequest) -> FieldExtractionResponse:
        name = request.field_name
        if self._consensus is None and name in self.NULL_KEYS:
            return FieldExtractionResponse(
                field_name=name,
                value=None,
                confidence=0.0,
                reasoning="m",
                is_valid=False,
            )
        return super().extract_field(request)


class TestDebateNullExtraction:
    """F-AM-01: the round count and the cap survive a judge that extracts null."""

    @pytest.mark.parametrize("rounds", [1, 2, 3])
    def test_null_judge_stops_at_the_round_cap(self, rounds):
        agent = Agent("debate", max_rounds=rounds, llm_interface=_NullJudgeLLM())
        result, states = _run_recording_states(agent, "topic")

        assert states.count("judge") == rounds
        assert len(result.outputs[ContextKeys.DEBATE_ROUNDS]) == rounds
        assert [r["round_num"] for r in result.outputs["debate_rounds"]] == list(
            range(1, rounds + 1)
        )
        assert (result.success, result.detail["stop_reason"]) == (False, "forced_pass")

    @pytest.mark.parametrize("rounds", [1, 2, 3, 5, 8])
    def test_non_null_judge_keeps_exact_round_counts(self, rounds):
        agent = Agent(
            "debate",
            max_rounds=rounds,
            llm_interface=_DecisionLLM(ContextKeys.CONSENSUS_REACHED, [False]),
        )
        result, states = _run_recording_states(agent, "topic")

        assert states.count("judge") == rounds
        assert len(result.outputs[ContextKeys.DEBATE_ROUNDS]) == rounds
        assert (result.success, result.detail["stop_reason"]) == (False, "forced_pass")

    def test_judge_consensus_before_the_cap_is_a_success(self):
        agent = Agent(
            "debate",
            max_rounds=5,
            llm_interface=_DecisionLLM(ContextKeys.CONSENSUS_REACHED, [False, True]),
        )
        result, states = _run_recording_states(agent, "topic")

        assert states.count("judge") == 2
        assert len(result.outputs[ContextKeys.DEBATE_ROUNDS]) == 2
        assert (result.success, result.detail["stop_reason"]) == (True, "answered")


class TestDebateUsesTheBaseAnswerLookup:
    """F-AP-11: the success key is separate from the answer keys."""

    def test_debate_has_no_extract_answer_override(self):
        from fsm_llm.agents.agent import Agent as _Agent

        assert "_extract_answer" not in vars(_Agent)

    def test_the_conclude_reply_is_the_answer(self):

        agent = Agent("debate", llm_interface=PromptGroundedLLM())
        ctx = {ContextKeys.PROPOSITION: "a proposition"}
        assert agent._extract_answer(ctx, ["the verdict"]) == "the verdict"
