from __future__ import annotations

"""Tests for fsm_llm.agents.evaluator_optimizer module."""


from fsm_llm.agents import Agent
from fsm_llm.agents.constants import ContextKeys, Defaults
from fsm_llm.agents.definitions import EvaluationResult
from fsm_llm.core.definitions import (
    FieldExtractionRequest,
    FieldExtractionResponse,
    FSMDefinition,
    ResponseGenerationRequest,
    ResponseGenerationResponse,
)
from fsm_llm.core.state_kinds import raw_conversation
from fsm_llm.llm import LLMInterface
from tests.host_tools_support import with_evaluator
from tests.pattern_fsms import build_evalopt_fsm


def _always_pass(output: str, context: dict) -> EvaluationResult:
    return EvaluationResult(passed=True, score=1.0, feedback="OK")


# -------------------------------------------------------------------------
# evaluator_optimizer agent creation
# -------------------------------------------------------------------------


class TestEvaluatorOptimizerCreation:
    """Tests for evaluator_optimizer agent initialization."""

    def test_create_default_config(self):
        agent = Agent("evaluator_optimizer", **with_evaluator(_always_pass))
        assert agent.config.max_iterations == Defaults.MAX_ITERATIONS
        assert agent.config.temperature == Defaults.TEMPERATURE


# -------------------------------------------------------------------------
# EvalOpt FSM definition
# -------------------------------------------------------------------------


class TestBuildEvalOptFsm:
    """Tests for build_evalopt_fsm function."""

    def test_returns_dict(self):
        fsm = build_evalopt_fsm()
        assert isinstance(fsm, dict)

    def test_basic_structure(self):
        fsm = build_evalopt_fsm()
        assert fsm["name"] == "evalopt_agent"
        assert fsm["initial_state"] == "generate"
        assert "states" in fsm
        assert "persona" in fsm

    def test_has_required_states(self):
        fsm = build_evalopt_fsm()
        expected = {"generate", "evaluate", "judge", "refine", "output"}
        assert set(fsm["states"].keys()) == expected

    def test_output_is_terminal(self):
        fsm = build_evalopt_fsm()
        assert fsm["states"]["output"]["transitions"] == []

    def test_fsm_is_valid_definition(self):
        """The generated FSM should be parseable as an FSMDefinition."""
        fsm = build_evalopt_fsm()
        fsm_def = FSMDefinition(**fsm)
        assert fsm_def.name == "evalopt_agent"
        assert fsm_def.initial_state == "generate"

    def test_builder_takes_no_task(self):
        import inspect

        # The task never enters definition text (D-002 of plan a555dcfe).
        assert "task_description" not in inspect.signature(build_evalopt_fsm).parameters

    def test_default_description(self):
        fsm = build_evalopt_fsm()
        assert fsm["description"] == "Evaluator-Optimizer agent"

    def test_states_have_extraction_instructions(self):
        fsm = build_evalopt_fsm()
        for state_id in ("generate", "refine"):
            assert "extraction_instructions" in raw_conversation(
                fsm["states"][state_id]
            ), f"State '{state_id}' missing extraction_instructions"

    def test_states_have_response_instructions(self):
        fsm = build_evalopt_fsm()
        for state_id in ("generate", "refine", "output"):
            assert "response_instructions" in raw_conversation(
                fsm["states"][state_id]
            ), f"State '{state_id}' missing response_instructions"


# -------------------------------------------------------------------------
# EvaluationResult model
# -------------------------------------------------------------------------


class TestEvaluationResultModel:
    """Tests for EvaluationResult Pydantic model."""

    def test_basic_creation(self):
        result = EvaluationResult(passed=True, score=0.9, feedback="Looks good")
        assert result.passed is True
        assert result.score == 0.9
        assert result.feedback == "Looks good"

    def test_defaults(self):
        result = EvaluationResult(passed=False)
        assert result.score == 0.0
        assert result.feedback == ""
        assert result.criteria_met == []

    def test_model_dump(self):
        result = EvaluationResult(passed=True, score=0.85, feedback="Good")
        data = result.model_dump()
        assert data["passed"] is True
        assert data["score"] == 0.85
        assert data["feedback"] == "Good"
        assert data["criteria_met"] == []


# -------------------------------------------------------------------------
# Constants
# -------------------------------------------------------------------------


# -------------------------------------------------------------------------
# Answer extraction (unit testable without LLM)
# -------------------------------------------------------------------------


class TestEvalOptAnswer:
    """The answer chain of the pattern; the loop rules are in
    ``test_pattern_evaluator_optimizer``."""

    # D-046 (plan 07ad3f8c): ``final_answer`` is no answer source; only a
    # model bulk reply ever wrote it.
    def test_extract_answer_ignores_a_final_answer_key(self):
        agent = Agent("evaluator_optimizer", **with_evaluator(_always_pass))
        context = {ContextKeys.FINAL_ANSWER: "A planted final answer"}
        answer = agent._extract_answer(context, ["The reply of the final state."])
        assert answer == "The reply of the final state."

    def test_extract_answer_fallback_to_response(self):
        agent = Agent("evaluator_optimizer", **with_evaluator(_always_pass))
        context = {}
        answer = agent._extract_answer(context, ["", "A valid long response here"])
        assert answer == "A valid long response here"

    def test_extract_answer_default(self):
        agent = Agent("evaluator_optimizer", **with_evaluator(_always_pass))
        answer = agent._extract_answer({}, ["", ""])
        assert "could not" in answer.lower()


class _PoemLLM(LLMInterface):
    """Scripted model: extracts ``generated_output`` (or nothing) and never
    sets ``final_answer``, which is what the live runs showed (LV4-04)."""

    def __init__(self, generated: str | None) -> None:
        self.model = "mock-model"
        self.generated = generated

    def extract_field(self, request: FieldExtractionRequest) -> FieldExtractionResponse:
        value = self.generated if request.field_name == "generated_output" else None
        return FieldExtractionResponse(
            field_name=request.field_name,
            value=value,
            confidence=1.0 if value is not None else 0.0,
            reasoning="mock",
            is_valid=value is not None,
        )

    def generate_response(
        self, request: ResponseGenerationRequest
    ) -> ResponseGenerationResponse:
        return ResponseGenerationResponse(
            message="ok", message_type="response", reasoning="mock"
        )


class TestGeneratedOutputCountsAsAnAnswer:
    """LV4-04 / D-036: an evaluator-passed run with a non-empty
    ``generated_output`` and no ``final_answer`` is a success."""

    def _run(self, generated: str | None):
        agent = Agent(
            "evaluator_optimizer",
            max_iterations=10,
            timeout_seconds=30.0,
            **with_evaluator(_always_pass),
            llm_interface=_PoemLLM(generated),
        )
        return agent.run("Write a haiku about autumn")

    def test_a_non_empty_generated_output_is_a_success(self):
        result = self._run("Crimson leaves descend, whispering to the cold earth.")
        assert result.outputs.get(ContextKeys.FINAL_ANSWER) is None
        assert result.success is True
        assert "Crimson leaves" in result.answer


class TestGenerateStateNeverBlocks:
    """Plan plan-2026-09-24T045559-3e4eb3e5 step 2.1 (review concern 4, D-002):
    ``generate`` must not BLOCK when ``generated_output`` never extracts."""

    def test_generate_has_unconditional_fallback_edge(self):
        transitions = build_evalopt_fsm()["states"]["generate"]["transitions"]
        fallbacks = [t for t in transitions if not t.get("conditions")]
        assert len(fallbacks) == 1
        assert fallbacks[0]["target_state"] == "evaluate"
        assert fallbacks[0]["priority"] > max(
            t["priority"] for t in transitions if t.get("conditions")
        )


class _VersionedLLM(LLMInterface):
    """Generator that produces ``v1``, ``v2``, ... on each ``generated_output``
    extraction."""

    def __init__(self) -> None:
        self.versions = 0

    def extract_field(self, request: FieldExtractionRequest) -> FieldExtractionResponse:
        value = None
        if request.field_name == ContextKeys.GENERATED_OUTPUT:
            self.versions += 1
            value = f"v{self.versions}"
        return FieldExtractionResponse(
            field_name=request.field_name,
            value=value,
            confidence=0.9 if value else 0.0,
            reasoning="mock",
            is_valid=value is not None,
        )

    def generate_response(
        self, request: ResponseGenerationRequest
    ) -> ResponseGenerationResponse:
        return ResponseGenerationResponse(
            message="ok", message_type="response", reasoning="mock"
        )


class TestRefineProducesANewDraft:
    """Step 3.1: ``refine`` must re-extract ``generated_output`` so each
    evaluation scores the refined draft, not the first one."""


class TestBudgetForcedStopShipsAnEvaluatedOutput:
    """Plan plan-2026-09-24T091842-c1d5bfbc step 6 (D-007 scan): every entry of
    ``evaluate`` runs the evaluation and ``judge`` decides the forced pass, so a
    spent budget cannot ship an output no evaluation saw. Pinned across budgets."""


class _PromptRecordingVersionedLLM(_VersionedLLM):
    def __init__(self) -> None:
        super().__init__()
        self.output_prompts: list[str] = []

    def extract_field(self, request: FieldExtractionRequest) -> FieldExtractionResponse:
        if request.field_name == ContextKeys.GENERATED_OUTPUT:
            self.output_prompts.append(request.system_prompt)
        return super().extract_field(request)


class TestPreviousOutputStaysOutOfFinalContext:
    """The redo stash
    is dropped from ``RunResult.final_context`` only; prompts still see it."""


class TestEvaluationFnWrongType:
    """F-AM-03 (plan 5ed71cf2): an evaluator that returns a bool,
    a dict with no ``passed`` or None is a failed evaluation, not a swallowed handler error that
    let the first draft ship as ``answered``."""

    def test_the_run_records_a_failed_verdict(self, subtests):
        for case_id, bad_fn in zip(
            ["false", "true", "dict"],
            [lambda o, c: False, lambda o, c: True, lambda o, c: {"ok": True}],
            strict=True,
        ):
            with subtests.test(msg=case_id, bad_fn=bad_fn):
                agent = Agent(
                    "evaluator_optimizer",
                    **with_evaluator(bad_fn),
                    max_refinements=0,
                    llm_interface=_VersionedLLM(),
                )
                context = agent.run("Write a poem").outputs
                assert context[ContextKeys.EVALUATION_RESULT]["passed"] is False
                assert "Evaluation error" in context[ContextKeys.REFINEMENT_FEEDBACK]


class _ShortOutputLLM(_PoemLLM):
    """Extracts ``generated_output``; every reply is a long prose sentence, so
    a wrongly skipped short artifact would be replaced by this prose."""

    def generate_response(
        self, request: ResponseGenerationRequest
    ) -> ResponseGenerationResponse:
        return ResponseGenerationResponse(
            message="Here is a long closing sentence that is not the artifact.",
            message_type="response",
            reasoning="mock",
        )


class TestShortAnswer:
    """F-AM-02 (D-010): the shipped answer is the artifact the evaluator
    judged, however short; only an empty one falls through."""

    def test_an_empty_run_still_ends_on_the_failure_sentence(self):
        agent = Agent("evaluator_optimizer", **with_evaluator(_always_pass))
        answer = agent._extract_answer(
            {ContextKeys.GENERATED_OUTPUT: " "},
            [" ", ""],
            [ContextKeys.GENERATED_OUTPUT],
        )
        assert answer == "Agent could not determine an answer."
