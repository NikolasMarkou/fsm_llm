from __future__ import annotations

"""Tests for fsm_llm.agents.maker_checker module."""

from typing import Any

from fsm_llm.agents import Agent
from fsm_llm.agents.constants import (
    ContextKeys,
)
from fsm_llm.core.definitions import (
    BulkExtractionRequest,
    DataExtractionResponse,
    FieldExtractionRequest,
    FieldExtractionResponse,
    FSMDefinition,
    ResponseGenerationRequest,
    ResponseGenerationResponse,
)
from fsm_llm.core.state_kinds import raw_conversation
from fsm_llm.llm import LLMInterface
from tests.pattern_fsms import build_maker_checker_fsm
from tests.test_fsm_llm_agents.support import _run_recording_states

# -------------------------------------------------------------------------
# Maker-Checker FSM definition
# -------------------------------------------------------------------------


class TestBuildMakerCheckerFsm:
    """Tests for build_maker_checker_fsm function."""

    def test_returns_dict(self):
        fsm = build_maker_checker_fsm(
            maker_instructions="Write", checker_instructions="Check"
        )
        assert isinstance(fsm, dict)

    def test_basic_structure(self):
        fsm = build_maker_checker_fsm(
            maker_instructions="Write", checker_instructions="Check"
        )
        assert fsm["name"] == "maker_checker_agent"
        assert fsm["initial_state"] == "make"
        assert "states" in fsm
        assert "persona" in fsm

    def test_has_required_states(self):
        fsm = build_maker_checker_fsm(
            maker_instructions="Write", checker_instructions="Check"
        )
        expected = {"make", "check", "revise", "output"}
        assert set(fsm["states"].keys()) == expected

    def test_output_is_terminal(self):
        fsm = build_maker_checker_fsm(
            maker_instructions="Write", checker_instructions="Check"
        )
        assert fsm["states"]["output"]["transitions"] == []

    def test_fsm_is_valid_definition(self):
        """The generated FSM should be parseable as an FSMDefinition."""
        fsm = build_maker_checker_fsm(
            maker_instructions="Write a report",
            checker_instructions="Check for clarity",
        )
        fsm_def = FSMDefinition(**fsm)
        assert fsm_def.name == "maker_checker_agent"
        assert fsm_def.initial_state == "make"

    def test_builder_takes_no_task(self):
        import inspect

        # The task never enters definition text (D-002 of plan a555dcfe).
        assert (
            "task_description"
            not in inspect.signature(build_maker_checker_fsm).parameters
        )

    def test_default_description(self):
        fsm = build_maker_checker_fsm(
            maker_instructions="Write", checker_instructions="Check"
        )
        assert fsm["description"] == "Maker-Checker agent"

    def test_states_have_extraction_instructions(self):
        fsm = build_maker_checker_fsm(
            maker_instructions="Write", checker_instructions="Check"
        )
        for state_id in ("make", "check", "revise"):
            assert "extraction_instructions" in raw_conversation(
                fsm["states"][state_id]
            ), f"State '{state_id}' missing extraction_instructions"

    def test_states_have_response_instructions(self):
        fsm = build_maker_checker_fsm(
            maker_instructions="Write", checker_instructions="Check"
        )
        for state_id in ("make", "check", "revise", "output"):
            assert "response_instructions" in raw_conversation(
                fsm["states"][state_id]
            ), f"State '{state_id}' missing response_instructions"


# -------------------------------------------------------------------------
# Constants
# -------------------------------------------------------------------------


# -------------------------------------------------------------------------
# Answer extraction (unit testable without LLM)
# -------------------------------------------------------------------------


class TestMakerCheckerAnswer:
    """The answer sources of a maker-checker run."""

    # D-046 (plan 07ad3f8c): ``final_answer`` is no answer source; only a
    # model bulk reply ever wrote it.
    def test_extract_answer_ignores_a_final_answer_key(self):
        agent = Agent(
            "maker_checker", maker_instructions="draft", checker_instructions="review"
        )
        context = {ContextKeys.FINAL_ANSWER: "A planted final answer"}
        answer = agent._extract_answer(context, ["The reply of the final state."])
        assert answer == "The reply of the final state."

    def test_extract_answer_fallback_to_response(self):
        agent = Agent(
            "maker_checker", maker_instructions="draft", checker_instructions="review"
        )
        context = {}
        answer = agent._extract_answer(context, ["", "A valid long response here"])
        assert answer == "A valid long response here"

    def test_extract_answer_default(self):
        agent = Agent(
            "maker_checker", maker_instructions="draft", checker_instructions="review"
        )
        answer = agent._extract_answer({}, ["", ""])
        assert "could not" in answer.lower()


# -------------------------------------------------------------------------
# FB-01: the check state must not BLOCK when checker_passed never extracts
# -------------------------------------------------------------------------


class _CheckerSilentLLM(LLMInterface):
    """Mock LLM whose checker never yields ``checker_passed`` or ``quality_score``.

    Every other field extracts as a plain string, so the maker produces a draft
    and the checker produces text feedback, but the gating boolean is always
    missing (as a weak model's malformed checker JSON would leave it).
    """

    _SILENT = frozenset({ContextKeys.CHECKER_PASSED, "quality_score"})

    def extract_field(self, request: FieldExtractionRequest) -> FieldExtractionResponse:
        silent = request.field_name in self._SILENT
        return FieldExtractionResponse(
            field_name=request.field_name,
            value=None if silent else "a draft answer",
            confidence=0.0 if silent else 0.9,
            reasoning="mock",
            is_valid=not silent,
        )

    def generate_response(
        self, request: ResponseGenerationRequest
    ) -> ResponseGenerationResponse:
        return ResponseGenerationResponse(
            message="final answer", message_type="response", reasoning="mock"
        )


class TestCheckStateNeverBlocks:
    """Plan plan-2026-09-24T045559-3e4eb3e5 step 2 (FB-01)."""

    def test_check_has_unconditional_fallback_edge(self):
        fsm = build_maker_checker_fsm(
            maker_instructions="Write", checker_instructions="Check"
        )
        transitions = fsm["states"]["check"]["transitions"]
        fallbacks = [t for t in transitions if not t.get("conditions")]
        assert len(fallbacks) == 1
        assert fallbacks[0]["priority"] > max(
            t["priority"] for t in transitions if t.get("conditions")
        )


# -------------------------------------------------------------------------
# Step 3.1: each check round is judged afresh (core extracts a key only
# when it is unset, so a stale verdict/draft used to stick for the run)
# -------------------------------------------------------------------------


class _TwoRoundLLM(LLMInterface):
    """Maker drafts ``d1``, ``d2``, ...; the checker rejects round 1 and
    approves round 2. Records every ``checker_passed`` extraction."""

    DRAFT_PREFIX = "d"

    def __init__(self) -> None:
        self.drafts = 0
        self.verdicts: list[bool] = []

    def extract_bulk_data(
        self, request: BulkExtractionRequest
    ) -> DataExtractionResponse:
        return DataExtractionResponse(extracted_data={})

    def extract_field(self, request: FieldExtractionRequest) -> FieldExtractionResponse:
        name = request.field_name
        value: Any
        if name == ContextKeys.DRAFT_OUTPUT:
            self.drafts += 1
            value = f"{self.DRAFT_PREFIX}{self.drafts}"
        elif name == ContextKeys.CHECKER_PASSED:
            value = len(self.verdicts) >= 1
            self.verdicts.append(value)
        elif name == "quality_score":
            value = 0.1
        else:
            value = f"feedback {len(self.verdicts)}"
        return FieldExtractionResponse(
            field_name=name, value=value, confidence=0.9, reasoning="m", is_valid=True
        )

    def generate_response(
        self, request: ResponseGenerationRequest
    ) -> ResponseGenerationResponse:
        return ResponseGenerationResponse(
            message="final answer", message_type="response", reasoning="mock"
        )


class TestEachRoundIsRejudged:
    def test_checker_judges_at_smallest_budget(self):
        # D-014: with the shared `-1` the limiter forced a pass before the
        # first check turn at max_iterations=2, so the checker never judged.
        llm = _TwoRoundLLM()
        agent = Agent(
            "maker_checker",
            max_iterations=2,
            maker_instructions="Write a haiku",
            checker_instructions="Check the syllables",
            llm_interface=llm,
        )
        agent.run("Write a haiku about rain")
        assert llm.verdicts[:1] == [False]

    def test_the_budget_forces_on_the_check_after_it_is_spent(self):
        # D-014: five turns allow the draft, two reviews and their redrafts; the
        # forced pass lands on the review that follows, never one turn early.
        llm = _AlwaysRejectLLM()
        agent = Agent(
            "maker_checker",
            max_iterations=5,
            maker_instructions="w",
            checker_instructions="c",
            max_revisions=100,
            llm_interface=llm,
        )
        result = agent.run("Write a haiku about rain")

        assert llm.judged == ["DRAFT-1", "DRAFT-2", "DRAFT-3"]
        assert result.answer == "DRAFT-3"


class _HighScoreRejectLLM(_TwoRoundLLM):
    """Checker always says ``checker_passed=False`` but scores 0.9, at or
    above the default threshold, so the score passes the draft."""

    def extract_field(self, request: FieldExtractionRequest) -> FieldExtractionResponse:
        name = request.field_name
        if name == ContextKeys.DRAFT_OUTPUT:
            return super().extract_field(request)
        value: Any
        if name == ContextKeys.CHECKER_PASSED:
            value = False
            self.verdicts.append(value)
        elif name == "quality_score":
            value = 0.9
        else:
            value = "feedback"
        return FieldExtractionResponse(
            field_name=name, value=value, confidence=0.9, reasoning="m", is_valid=True
        )


# -------------------------------------------------------------------------
# Plan plan-2026-09-24T091842-c1d5bfbc step 6 (D-007): the limiter's forced
# pass must land only on a check turn, so a budget-exhausted run ships a
# draft the checker actually judged
# -------------------------------------------------------------------------


class _AlwaysRejectLLM(_TwoRoundLLM):
    """Maker drafts ``DRAFT-1``, ``DRAFT-2``, ...; the checker always says
    ``checker_passed=False`` at a low score. Records, per verdict, the draft
    under judgment (the newest one, which must appear in the checker prompt)."""

    DRAFT_PREFIX = "DRAFT-"

    def __init__(self) -> None:
        super().__init__()
        self.judged: list[str] = []

    def extract_field(self, request: FieldExtractionRequest) -> FieldExtractionResponse:
        if request.field_name != ContextKeys.CHECKER_PASSED:
            return super().extract_field(request)
        current = f"DRAFT-{self.drafts}"
        assert current in request.system_prompt
        self.judged.append(current)
        self.verdicts.append(False)
        return FieldExtractionResponse(
            field_name=request.field_name,
            value=False,
            confidence=0.9,
            reasoning="m",
            is_valid=True,
        )


class TestLimiterForcesPassOnlyInCheck:
    def test_budget_exhausted_run_ships_a_judged_draft(self, subtests):
        for max_iterations in [1, 2, 3, 4, 5, 6]:
            with subtests.test(max_iterations=max_iterations):
                # Pre-fix: at an odd budget the limiter hit its limit on a revise turn
                # and forced checker_passed there, so the next check turn skipped the
                # (already set) verdict and shipped the fresh, unjudged redraft.
                llm = _AlwaysRejectLLM()
                agent = Agent(
                    "maker_checker",
                    max_iterations=max_iterations,
                    maker_instructions="Write a haiku",
                    checker_instructions="Check the syllables",
                    max_revisions=100,
                    llm_interface=llm,
                )
                result = agent.run("Write a haiku about rain")

                assert result.outputs.get(ContextKeys.MAX_ITERATIONS_REACHED) is True
                assert result.answer in llm.judged
                assert result.answer == llm.judged[-1]


class _PromptRecordingTwoRoundLLM(_TwoRoundLLM):
    """``_TwoRoundLLM`` that records every checker-verdict extraction prompt."""

    def __init__(self) -> None:
        super().__init__()
        self.checker_prompts: list[str] = []
        self.checker_contexts: list[dict[str, Any]] = []

    def extract_field(self, request: FieldExtractionRequest) -> FieldExtractionResponse:
        if request.field_name == ContextKeys.CHECKER_PASSED:
            self.checker_prompts.append(request.system_prompt)
            self.checker_contexts.append(dict(request.context or {}))
        return super().extract_field(request)


class TestPreviousDraftStaysOutOfFinalContext:
    """The redo stash
    is dropped from ``RunResult.final_context`` only; prompts still see it."""


# -------------------------------------------------------------------------
# F-AM-01: the revision cap survives a checker that extracts null
# -------------------------------------------------------------------------


class _NullCheckerLLM(_CheckerSilentLLM):
    """Checker fields (feedback, score, verdict) all extract null."""

    _SILENT = frozenset(
        {ContextKeys.CHECKER_PASSED, "quality_score", "checker_feedback"}
    )


class TestMakerCheckerNullExtraction:
    def test_null_checker_stops_at_the_revision_cap(self, subtests):
        for llm_cls in [_CheckerSilentLLM, _NullCheckerLLM]:
            for max_revisions in [1, 2, 3]:
                with subtests.test(llm_cls=llm_cls, max_revisions=max_revisions):
                    agent = Agent(
                        "maker_checker",
                        max_iterations=40,
                        maker_instructions="Write",
                        checker_instructions="Check",
                        max_revisions=max_revisions,
                        llm_interface=llm_cls(),
                    )
                    result, states = _run_recording_states(agent, "Write a haiku")

                    assert states.count("check") == max_revisions
                    assert result.outputs[ContextKeys.REVISION_COUNT] == max_revisions
                    assert (result.success, result.detail["stop_reason"]) == (
                        False,
                        "forced_pass",
                    )
                    assert not result.outputs.get(ContextKeys.MAX_ITERATIONS_REACHED)
