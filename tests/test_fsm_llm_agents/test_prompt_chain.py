from __future__ import annotations

"""Tests for fsm_llm.agents.prompt_chain module."""

import pytest
from pydantic import ValidationError

from fsm_llm.agents import Agent
from fsm_llm.agents.constants import (
    ContextKeys,
    ErrorMessages,
)
from fsm_llm.agents.definitions import ChainStep
from fsm_llm.core.definitions import (
    AgentError,
    FieldExtractionRequest,
    FieldExtractionResponse,
    ResponseGenerationRequest,
    ResponseGenerationResponse,
)
from fsm_llm.llm import LLMInterface
from tests.pattern_fsms import build_prompt_chain_fsm


def _make_step(step_id: str, name: str, gate: str | None = None) -> ChainStep:
    """Helper to create a ChainStep with minimal boilerplate."""
    return ChainStep(
        step_id=step_id,
        name=name,
        extraction_instructions=f"Extract data for {name}",
        response_instructions=f"Respond for {name}",
        gate=gate,
    )


def _make_chain(n: int) -> list[ChainStep]:
    """Create a chain of n steps."""
    return [_make_step(f"s{i}", f"Step {i}") for i in range(n)]


# -------------------------------------------------------------------------
# ChainStep model
# -------------------------------------------------------------------------


class TestChainStepModel:
    """Tests for ChainStep Pydantic model."""

    def test_basic_creation(self):
        step = ChainStep(
            step_id="outline",
            name="Generate outline",
            extraction_instructions="Extract outline",
            response_instructions="Present outline",
        )
        assert step.step_id == "outline"
        assert step.name == "Generate outline"
        assert step.extraction_instructions == "Extract outline"
        assert step.response_instructions == "Present outline"

    def test_gate_default_none(self):
        step = _make_step("s0", "Step 0")
        assert step.gate is None

    def test_the_removed_validation_fn_is_refused_by_name(self):
        # the function of a gate is a tool of the agent's registry now; it must raise, not be dropped
        # (a dropped gate would run the chain with no gate)
        with pytest.raises(ValidationError, match="validation_fn"):
            ChainStep(
                step_id="s1",
                name="Step 1",
                extraction_instructions="Extract",
                response_instructions="Respond",
                validation_fn=lambda ctx: True,  # type: ignore[call-arg]
            )


# -------------------------------------------------------------------------
# prompt_chain agent creation
# -------------------------------------------------------------------------


class TestPromptChainCreation:
    """Tests for prompt_chain agent initialization."""

    def test_create_with_empty_chain_raises(self):
        with pytest.raises(AgentError, match=ErrorMessages.EMPTY_CHAIN):
            Agent("prompt_chain", chain=[])


# -------------------------------------------------------------------------
# Prompt Chain FSM definition
# -------------------------------------------------------------------------


class TestBuildPromptChainFsm:
    """The FSM of a chain: the graph template instantiated for it (``tests/pattern_fsms.py``)."""

    def test_output_is_terminal(self):
        chain = _make_chain(2)
        fsm = build_prompt_chain_fsm(chain)
        assert fsm["states"]["output"]["transitions"] == []

    def test_basic_structure(self):
        chain = _make_chain(2)
        fsm = build_prompt_chain_fsm(chain)
        assert fsm["name"] == "prompt_chain_agent"
        assert fsm["initial_state"] == "step_0"
        assert "persona" in fsm

    def test_builder_takes_no_task(self):
        import inspect

        # The task never enters definition text (D-002 of plan a555dcfe).
        assert (
            "task_description"
            not in inspect.signature(build_prompt_chain_fsm).parameters
        )

    def test_default_description(self):
        chain = _make_chain(2)
        fsm = build_prompt_chain_fsm(chain)
        assert fsm["description"] == "Prompt chain agent"


# -------------------------------------------------------------------------
# Constants
# -------------------------------------------------------------------------


class TestPromptChainConstants:
    """Tests for PromptChain-specific constants."""

    def test_error_message_empty_chain(self):
        assert "empty" in ErrorMessages.EMPTY_CHAIN.lower()


# -------------------------------------------------------------------------
# The answer (unit testable without LLM)
# -------------------------------------------------------------------------


class TestPromptChainAnswer:
    """Where a chain's answer comes from. The gate rules are the graph's own
    (``test_pattern_prompt_chain.py``, ``test_wave2_frozen.py``)."""

    # D-046 (plan 07ad3f8c): ``final_answer`` is no answer source; only a
    # model bulk reply ever wrote it.
    def test_extract_answer_ignores_a_final_answer_key(self):
        chain = _make_chain(2)
        agent = Agent("prompt_chain", chain=chain)
        context = {ContextKeys.FINAL_ANSWER: "A planted final answer"}
        answer = agent._extract_answer(context, ["The reply of the final state."])
        assert answer == "The reply of the final state."

    def test_extract_answer_fallback_to_response(self):
        chain = _make_chain(2)
        agent = Agent("prompt_chain", chain=chain)
        context = {}
        answer = agent._extract_answer(context, ["", "A valid long response here"])
        assert answer == "A valid long response here"

    def test_extract_answer_default(self):
        chain = _make_chain(2)
        agent = Agent("prompt_chain", chain=chain)
        answer = agent._extract_answer({}, ["", ""])
        assert "could not" in answer.lower()


class _ShortChainLLM(LLMInterface):
    """Every extraction is ``value``; every reply is a long prose sentence."""

    def __init__(self, value: str) -> None:
        self.model = "mock-model"
        self.value = value

    def extract_field(self, request: FieldExtractionRequest) -> FieldExtractionResponse:
        return FieldExtractionResponse(
            field_name=request.field_name,
            value=self.value,
            confidence=1.0,
            reasoning="mock",
            is_valid=True,
        )

    def generate_response(
        self, request: ResponseGenerationRequest
    ) -> ResponseGenerationResponse:
        return ResponseGenerationResponse(
            message="A long closing sentence that is not the chain result.",
            message_type="response",
            reasoning="mock",
        )


class TestShortAnswer:
    """F-AM-02 (D-010): the last chain result ships however short; only an
    empty one falls through."""

    def test_an_empty_run_still_ends_on_the_failure_sentence(self):
        agent = Agent("prompt_chain", chain=_make_chain(2))
        answer = agent._extract_answer({ContextKeys.CHAIN_RESULTS: [" "]}, [" "])
        assert answer == "Agent could not determine an answer."
