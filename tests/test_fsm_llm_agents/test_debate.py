from __future__ import annotations

"""Tests for fsm_llm.agents.debate module."""


from fsm_llm.agents import Agent
from fsm_llm.agents.constants import ContextKeys
from fsm_llm.core.definitions import (
    FieldExtractionRequest,
    FieldExtractionResponse,
    FSMDefinition,
)
from tests.pattern_fsms import build_debate_fsm
from tests.test_fsm_llm_agents.support import _DecisionLLM, _run_recording_states


class TestDebateAgentCreation:
    """Tests for debate agent initialization."""


class TestDebateFSM:
    """Tests for build_debate_fsm function."""

    def test_basic_fsm_structure(self):
        fsm = build_debate_fsm()
        assert fsm["name"] == "debate_agent"
        assert fsm["initial_state"] == "propose"
        assert len(fsm["states"]) == 8

    def test_fsm_is_valid_definition(self):
        """The generated FSM should be parseable as an FSMDefinition."""
        fsm = build_debate_fsm()
        fsm_def = FSMDefinition(**fsm)
        assert fsm_def.name == "debate_agent"

    def test_builder_takes_no_task(self):
        import inspect

        # The task never enters definition text (D-002 of plan a555dcfe).
        assert "task_description" not in inspect.signature(build_debate_fsm).parameters

    def test_default_task_description(self):
        fsm = build_debate_fsm()
        assert fsm["description"] == "Debate agent"


class TestConsensusTypedExtraction:
    """D-009: ``judge`` declares ``consensus_reached`` as a typed bool extraction."""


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

    def test_null_judge_stops_at_the_round_cap(self, subtests):
        for rounds in [1, 2, 3]:
            with subtests.test(rounds=rounds):
                agent = Agent(
                    "debate", max_rounds=rounds, llm_interface=_NullJudgeLLM()
                )
                result, states = _run_recording_states(agent, "topic")

                assert states.count("judge") == rounds
                assert len(result.outputs[ContextKeys.DEBATE_ROUNDS]) == rounds
                assert [
                    r["round_num"] for r in result.outputs["debate_rounds"]
                ] == list(range(1, rounds + 1))
                assert (result.success, result.detail["stop_reason"]) == (
                    False,
                    "forced_pass",
                )

    def test_non_null_judge_keeps_exact_round_counts(self, subtests):
        for rounds in [1, 2, 3, 5, 8]:
            with subtests.test(rounds=rounds):
                agent = Agent(
                    "debate",
                    max_rounds=rounds,
                    llm_interface=_DecisionLLM(ContextKeys.CONSENSUS_REACHED, [False]),
                )
                result, states = _run_recording_states(agent, "topic")

                assert states.count("judge") == rounds
                assert len(result.outputs[ContextKeys.DEBATE_ROUNDS]) == rounds
                assert (result.success, result.detail["stop_reason"]) == (
                    False,
                    "forced_pass",
                )


class TestDebateUsesTheBaseAnswerLookup:
    """F-AP-11: the success key is separate from the answer keys."""
