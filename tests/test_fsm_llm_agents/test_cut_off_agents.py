"""A final reply cut by ``max_tokens`` ends an agent run with ``truncated``.

Plan 0068b055, step 12.28, D-025. Core records a provider cut-off of the turn in
one internal context key (``definitions.CONTEXT_KEY_CUT_OFF``); the agents' one
run (``Agent.arun``) reads it for the LAST turn and
records ``StopReason.TRUNCATED``, so every pattern that runs on that loop reports
``success=False, stop_reason="truncated"`` with the (cut) answer still shipped.
REWOO also stops on a cut ``plan_blueprint`` instead of running an empty plan.
Live evidence: findings/live-runs-2.md Defect 2, live-runs-3.md Defects 1 and 3.
"""

from __future__ import annotations

from typing import Any

from fsm_llm.agents import Agent
from fsm_llm.agents.constants import (
    ContextKeys,
    StopReason,
)
from fsm_llm.core.definitions import (
    CONTEXT_KEY_CUT_OFF,
    FieldExtractionResponse,
    ResponseGenerationRequest,
    ResponseGenerationResponse,
)
from fsm_llm.testing import PromptGroundedLLM
from fsm_llm.tools import ToolRegistry
from tests.agent_reads import run_outcome, trace_of
from tests.host_tools_support import with_evaluator
from tests.test_fsm_llm_agents.support import (
    _registry,
)
from tests.test_fsm_llm_agents.test_grounded_patterns import (
    _passing_evaluation,
    _rewoo_registry,
    _TurnAwareLLM,
)

# What core ships for a reply cut inside a JSON envelope (llm/parsing.py, D-024).
_CUT_OFF_MESSAGE = (
    "I'm sorry, my answer was cut off before it was finished. "
    "Please try again or ask for a shorter answer."
)


def _cut_in_states(
    out: ResponseGenerationResponse,
    request: ResponseGenerationRequest,
    cut_states: tuple[str, ...],
) -> ResponseGenerationResponse:
    """``out`` as a cut-off reply when the request is for one of ``cut_states``."""
    if not any(f"<current_state>{s}<" in request.system_prompt for s in cut_states):
        return out
    return out.model_copy(update={"message": _CUT_OFF_MESSAGE, "truncated": True})


class _CutReplyLLM(PromptGroundedLLM):
    """Grounded fake whose reply in ``cut_states`` comes back cut off."""

    def __init__(self, *args: Any, cut_states: tuple[str, ...] = (), **kw: Any):
        super().__init__(*args, **kw)
        self.cut_states = cut_states

    def generate_response(
        self, request: ResponseGenerationRequest
    ) -> ResponseGenerationResponse:
        return _cut_in_states(
            super().generate_response(request), request, self.cut_states
        )


class _CutTurnAwareLLM(_TurnAwareLLM):
    """``_TurnAwareLLM`` whose reply in ``cut_states`` comes back cut off."""

    def __init__(self, derived: dict, *, cut_states: tuple[str, ...], **kw: Any):
        super().__init__(derived, **kw)
        self.cut_states = cut_states

    def generate_response(
        self, request: ResponseGenerationRequest
    ) -> ResponseGenerationResponse:
        return _cut_in_states(
            super().generate_response(request), request, self.cut_states
        )


class _CutFirstToolNameLLM(PromptGroundedLLM):
    """The first ``tool_name`` extraction comes back cut off; later ones are whole."""

    cut_calls = 0

    def extract_field(self, request: Any) -> FieldExtractionResponse:
        if request.field_name == ContextKeys.TOOL_NAME and not self.cut_calls:
            self.cut_calls += 1
            self.requests.append(("extract_field", request))
            return FieldExtractionResponse(
                field_name=request.field_name,
                value=None,
                confidence=0.0,
                is_valid=False,
                truncated=True,
            )
        return super().extract_field(request)


def _react(llm: PromptGroundedLLM, runs: list[str]) -> Any:
    return Agent("react", tools=_registry(runs), llm_interface=llm)


class _CutPlanLLM(PromptGroundedLLM):
    """The ``plan_blueprint`` extraction comes back cut off (no usable value)."""

    def extract_field(self, request: Any) -> FieldExtractionResponse:
        if request.field_name != ContextKeys.PLAN_BLUEPRINT:
            return super().extract_field(request)
        self.requests.append(("extract_field", request))
        return FieldExtractionResponse(
            field_name=request.field_name,
            value=None,
            confidence=0.0,
            reasoning="cut",
            is_valid=False,
            validation_error="Extraction produced no usable value",
            truncated=True,
        )


_REWOO_TASK = "What is the capital of France?"


class TestRewooCutPlan:
    def test_a_plan_that_is_just_missing_is_still_the_old_no_result(self):
        """RED guard: no cut, no plan: the old empty-plan outcome is unchanged."""
        calls: list[str] = []
        llm = PromptGroundedLLM(default_response="I have planned the tool executions.")
        agent = Agent("rewoo", tools=_rewoo_registry(calls), llm_interface=llm)

        result = agent.run(_REWOO_TASK)

        assert calls == []
        assert (result.success, result.detail["stop_reason"]) == (
            False,
            StopReason.NO_RESULT,
        )
        assert result.answer == "I have planned the tool executions."


class TestTheAnswerSourceDecidesTruncation:
    """Step 12.33 (D-027): a cut reply that is not the answer is not a truncated
    run. EvalOpt, MakerChecker, ADaPT and PromptChain read their answer from a
    context key; only the unused closing reply was cut (review pass 3, WARNING 1)."""

    def _evalopt(self, llm: PromptGroundedLLM):

        return Agent(
            "evaluator_optimizer",
            max_iterations=10,
            **with_evaluator(_passing_evaluation),
            max_refinements=1,
            llm_interface=llm,
        )

    def _maker_checker(self, llm: PromptGroundedLLM):

        return Agent(
            "maker_checker",
            max_iterations=10,
            maker_instructions="Write a haiku.",
            checker_instructions="Review the haiku.",
            max_revisions=1,
            llm_interface=llm,
        )


class TestAnswerWasCutOffSeam:
    """``Agent._answer_was_cut_off`` and the judged last-round path."""

    @staticmethod
    def _agent(**kw: Any):

        return Agent(
            "maker_checker",
            maker_instructions="m",
            checker_instructions="c",
            llm_interface=PromptGroundedLLM(),
            **kw,
        )

    def test_an_empty_answer_key_falls_back_to_the_reply(self):
        agent = self._agent()
        assert agent._answer_was_cut_off(
            {"draft_output": "", CONTEXT_KEY_CUT_OFF: {"reply": True}},
            ["draft_output"],
        )

    def test_a_judged_pattern_on_the_limiter_round_still_reports_a_cut(self):
        """Review pass 3 note 4: the bare limiter flag hid the cut."""
        agent = self._agent()
        ctx = {
            ContextKeys.MAX_ITERATIONS_REACHED: True,
            CONTEXT_KEY_CUT_OFF: {"reply": True},
        }
        cut = agent._answer_was_cut_off(ctx, None)
        trace = trace_of()

        assert run_outcome(ctx, trace, None, judged=True, answer_cut_off=cut) == (
            False,
            StopReason.TRUNCATED,
        )


class TestLastTurnCutOffReader:
    """``Agent._run_cut_off``: core's record of the run's last turn.

    Step 87 of plan d454fd62 found no test of this reader: a mutant that dropped its first
    guard (a conversation that is no longer active) survived the agents suites and a
    3,000-program differential. The reader's interface contract is pinned here against a stub
    ``API`` (no model, no FSM)."""

    class _Manager:
        def __init__(self, raw: Any, calls: list[str]) -> None:
            self._raw = raw
            self._calls = calls

        def copy_raw_context_data(self, conversation_id: str) -> Any:
            self._calls.append(conversation_id)
            return self._raw

    class _Api:
        def __init__(self, active: list[str], raw: Any = None) -> None:
            self.calls: list[str] = []
            self._active = active
            self.fsm_manager = TestLastTurnCutOffReader._Manager(raw, self.calls)

        def list_active_conversations(self) -> list[str]:
            return list(self._active)

        def get_sub_conversation_id(self, conversation_id: str) -> str:
            if conversation_id not in self._active:
                raise ValueError(f"Conversation {conversation_id} not found")
            return f"{conversation_id}/sub"

    @staticmethod
    def _read(api: Any, conversation_id: str = "c1") -> dict[str, Any]:
        tools = ToolRegistry()
        tools.register_function(lambda params: "ok", name="t", description="a tool")
        agent = Agent("react", tools, model="mock/model")
        return agent._run_cut_off(api, conversation_id)

    def test_an_absent_or_malformed_record_reads_as_empty(self, subtests):
        for case_id, raw in zip(
            ["none", "empty", "absent", "null", "not-a-mapping"],
            [
                None,
                {},
                {"other": 1},
                {CONTEXT_KEY_CUT_OFF: None},
                {CONTEXT_KEY_CUT_OFF: []},
            ],
            strict=True,
        ):
            with subtests.test(msg=case_id, raw=raw):
                assert self._read(self._Api(active=["c1"], raw=raw)) == {}
