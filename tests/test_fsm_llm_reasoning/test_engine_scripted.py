"""Scripted end-to-end reasoning solves (plan 944e2692 step 23).

A scripted ``LLMInterface`` answers every per-field, bulk and Pass-2 call from
a fixed table and records each request, so a whole solve runs offline: the
orchestrator, the classifier and a strategy pushed as frames, the private
primitives and the validation retry loop.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Callable
from typing import Any
from unittest import mock

import pytest

from fsm_llm import API
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import (
    BulkExtractionRequest,
    CompletionRequest,
    CompletionResponse,
    DataExtractionResponse,
    FieldExtractionRequest,
    FieldExtractionResponse,
    LLMResponseError,
    ResponseGenerationRequest,
    ResponseGenerationResponse,
)
from fsm_llm.core.names import NameCollisionError
from fsm_llm.core.results import RunResult
from fsm_llm.engine.context import RunBudget, RunContext
from fsm_llm.llm import LLMInterface
from fsm_llm.reasoning import ReasoningExecutionError, primitives, solve
from fsm_llm.reasoning import solving as solve_module
from fsm_llm.reasoning.constants import (
    ORCHESTRATOR_HANDLER_ONLY_KEYS,
    ContextKeys,
    Defaults,
    OrchestratorStates,
    ReasoningType,
)
from fsm_llm.reasoning.executables import strategy_registry
from fsm_llm.reasoning.primitives import private_primitives
from fsm_llm.reasoning.strategy_files import load_fsm as get_reasoning_fsm
from fsm_llm.testing import final_reply

_PROBLEM = "Is the argument valid? All men are mortal; Socrates is a man."

# A solve that validates on the first attempt: deductive strategy, a solution
# long enough and sharing content words with the problem, non-empty insights.
_VALID_SCRIPT: dict[str, Any] = {
    "problem_type": "logic puzzle",
    "problem_components": ["premise one", "premise two"],
    "problem_domain": "logic",
    "domain_indicators": ["syllogism"],
    "problem_structure": "two premises",
    "structural_elements": ["major premise", "minor premise"],
    "reasoning_requirements": "deduction",
    "key_challenges": "validity",
    "recommended_reasoning_type": "deductive",
    "strategy_justification": "a syllogism",
    "alternative_approaches": ["analytical"],
    "reasoning_strategy": "deductive",
    "strategy_rationale": "premises given",
    "premises": ["All men are mortal", "Socrates is a man"],
    "assumptions": ["terms are used consistently"],
    "logical_steps": ["apply the syllogism"],
    "intermediate_conclusions": ["Socrates belongs to the mortal class"],
    "conclusion": "Socrates is mortal",
    "logical_validity": True,
    "proposed_solution": "The argument is valid: Socrates is a man, so Socrates is mortal.",
    "key_insights": ["a valid syllogism"],
    "validation_result": True,
    "solution_confidence": 0.9,
    "final_solution": "The argument is valid: Socrates is mortal.",
}

# The same solve whose proposed solution always fails validation (too short,
# so `sufficient_detail` fails on a non-arithmetic problem).
_FAILING_SCRIPT: dict[str, Any] = {
    **_VALID_SCRIPT,
    "proposed_solution": "x",
    "validation_result": False,
    "solution_confidence": 0.1,
}


class _ScriptedLLM(LLMInterface):
    """Answers each call from ``script``; records every request.

    A field missing from the script is answered with ``None`` (nothing
    extracted). Bulk extraction extracts nothing; Pass 2 replies ``"ok"``.
    The strategy choice is a core classification (one ``complete`` call with
    a closed ``intent`` enum, plan baa37f40 step 5b): ``complete`` answers it
    with ``script["recommended_reasoning_type"]`` as the intent and
    ``script["classification_confidence"]`` (default 0.9); with no such key,
    or for any other ``complete`` call, it raises ``LLMResponseError``. The
    ``complete`` requests are kept apart in ``completions`` so ``requests``
    holds the extraction and Pass 2 requests only.
    """

    def __init__(self, script: dict[str, Any]) -> None:
        self.script = script
        self.requests: list[Any] = []
        self.completions: list[CompletionRequest] = []

    def generate_response(
        self, request: ResponseGenerationRequest
    ) -> ResponseGenerationResponse:
        self.requests.append(request)
        return ResponseGenerationResponse(
            message="ok", message_type="response", reasoning=""
        )

    def extract_field(self, request: FieldExtractionRequest) -> FieldExtractionResponse:
        self.requests.append(request)
        value = self.script.get(request.field_name)
        return FieldExtractionResponse(
            field_name=request.field_name,
            value=value,
            confidence=0.9 if value is not None else 0.0,
        )

    def extract_bulk_data(
        self, request: BulkExtractionRequest
    ) -> DataExtractionResponse:
        self.requests.append(request)
        return DataExtractionResponse(extracted_data={}, confidence=0.9)

    def complete(self, request: CompletionRequest) -> CompletionResponse:
        self.completions.append(request)
        intent = self.script.get(ContextKeys.RECOMMENDED_REASONING_TYPE)
        if request.call_type != "classification" or intent is None:
            raise LLMResponseError("not scripted")
        return final_reply(
            json.dumps(
                {
                    "reasoning": "scripted",
                    "intent": intent,
                    "confidence": self.script.get("classification_confidence", 0.9),
                }
            )
        )

    def field_requests(self, field_name: str) -> list[FieldExtractionRequest]:
        return [
            r
            for r in self.requests
            if isinstance(r, FieldExtractionRequest) and r.field_name == field_name
        ]


class _Solver:
    """``solve`` on one interface with fixed keywords. ``orchestrator`` is the ``API`` of the
    last run (closed by then) and ``prepare`` is called on each new one before it starts."""

    def __init__(self, llm: LLMInterface | None = None, **options: Any) -> None:
        self.llm, self.options = llm, options
        self.orchestrator: Any = None
        self.prepare: Callable[[Any], None] = lambda api: None

    def run(
        self,
        problem: str = _PROBLEM,
        initial_context: dict[str, Any] | None = None,
        **limits: Any,
    ) -> RunResult:
        build = API.from_definition

        def spy(*args: Any, **kwargs: Any) -> Any:
            self.orchestrator = build(*args, **kwargs)
            self.prepare(self.orchestrator)
            return self.orchestrator

        with mock.patch.object(API, "from_definition", spy):
            return solve(
                problem,
                llm_interface=self.llm,
                initial_context=initial_context,
                **{**self.options, **limits},
            )

    def solve_problem(
        self,
        problem: str,
        initial_context: dict[str, Any] | None = None,
        **limits: Any,
    ) -> tuple[str, dict[str, Any]]:
        """The answer and the detail of a solve that ended ``ok``."""
        result = self.run(problem, initial_context, **limits)
        assert result.status is Status.OK, result
        assert result.outputs == {ContextKeys.FINAL_SOLUTION: result.answer}
        return str(result.answer), result.detail

    def idle(self) -> bool:
        """The run closed its ``API``: no conversation and no frame is left."""
        return (
            self.orchestrator.list_active_conversations() == []
            and dict(self.orchestrator.fsm_manager.instances) == {}
        )


def _engine(llm: _ScriptedLLM, **options: Any) -> _Solver:
    return _Solver(llm, **options)


def _record_histories(
    engine: _Solver, monkeypatch: pytest.MonkeyPatch
) -> dict[str, list[dict[str, str]]]:
    """Record each conversation's history just before the solve ends it."""
    histories: dict[str, list[dict[str, str]]] = {}

    def prepare(api: Any) -> None:
        original = api.end_conversation

        def spy(conversation_id: str) -> None:
            histories.setdefault(
                conversation_id, api.get_conversation_history(conversation_id)
            )
            original(conversation_id)

        monkeypatch.setattr(api, "end_conversation", spy)

    engine.prepare = prepare
    return histories


def _visited(trace_info: dict[str, Any]) -> list[str]:
    return list(trace_info["reasoning_trace"]["steps"])


class TestScriptedSolve:
    """A full solve with push and pop of the deductive strategy FSM."""

    def test_returns_the_documented_shape(self):
        solution, trace_info = _engine(_ScriptedLLM(_VALID_SCRIPT)).solve_problem(
            _PROBLEM
        )

        # `final_solution` (final_answer state) is the first solution key read.
        assert solution == _VALID_SCRIPT["final_solution"]
        assert set(trace_info) == {
            "reasoning_trace",
            "summary",
            "final_context",
            "all_responses",
        }
        assert isinstance(trace_info["summary"], str)
        assert all(isinstance(r, str) for r in trace_info["all_responses"])
        assert trace_info["reasoning_trace"]["reasoning_types_used"] == ["deductive"]

    def test_strategy_fsm_is_pushed_driven_and_merged_back(self):
        _solution, trace_info = _engine(_ScriptedLLM(_VALID_SCRIPT)).solve_problem(
            _PROBLEM
        )
        context = trace_info["final_context"]

        assert context[ContextKeys.REASONING_TYPE_SELECTED] == "deductive"
        # the call state pushed the strategy, popped it and wrote ONE record (D-031)
        record = context[ContextKeys.CALL_RESULT]
        assert (record["status"], record["state"]) == ("ok", "execute_reasoning")
        assert record["target"] == "reasoning.deductive" and record["reason"] is None
        assert record["template_identity"] and record["instance_identity"]
        assert context[ContextKeys.DEDUCTIVE_CONCLUSION] == "Socrates is mortal"
        # the flags of the old merge and the push flag are gone
        assert "deductive_reasoning_completed" not in context
        assert "reasoning_push_pending" not in context
        assert _visited(trace_info)[-1] == OrchestratorStates.FINAL_ANSWER

    def test_no_user_exchange_and_no_continue_message(self, monkeypatch):
        """Every call is message-free; no conversation history holds a user turn."""
        llm = _ScriptedLLM(_VALID_SCRIPT)
        engine = _engine(llm)
        histories = _record_histories(engine, monkeypatch)

        engine.solve_problem(_PROBLEM)

        assert llm.requests
        assert all(request.user_message is None for request in llm.requests)
        assert len(histories) == 1  # the classifier is a frame of the one run
        for history in histories.values():
            assert history
            assert all("user" not in exchange for exchange in history)
        texts = [r.system_prompt for r in llm.requests]
        texts += [m for h in histories.values() for e in h for m in e.values()]
        assert not any("Continue reasoning" in text for text in texts)

    def test_problem_reaches_the_model_through_context(self):
        llm = _ScriptedLLM(_VALID_SCRIPT)
        _engine(llm).solve_problem(_PROBLEM)

        first = llm.field_requests(ContextKeys.PROBLEM_TYPE)[0]
        assert "All men are mortal" in first.system_prompt

    def test_no_prompt_carries_a_pushed_fsm_dict(self):
        llm = _ScriptedLLM(_VALID_SCRIPT)
        _engine(llm).solve_problem(_PROBLEM)

        for request in llm.requests:
            assert "reasoning_fsm_to_push" not in request.system_prompt
            assert '"initial_state"' not in request.system_prompt
            assert '"transitions"' not in request.system_prompt


class TestRetryLoop:
    """Validation that always fails runs the retry loop to its limit."""

    def test_failing_validation_reaches_the_retry_limit(self):
        llm = _ScriptedLLM(_FAILING_SCRIPT)
        solution, trace_info = _engine(llm).solve_problem(_PROBLEM)
        context = trace_info["final_context"]

        assert context[ContextKeys.RETRY_COUNT] == Defaults.MAX_RETRIES == 3
        assert context[ContextKeys.MAX_RETRIES_REACHED] is True
        assert context[ContextKeys.VALIDATION_RESULT] is False
        assert _visited(trace_info)[-1] == OrchestratorStates.FINAL_ANSWER
        assert solution == _FAILING_SCRIPT["final_solution"]

    def test_each_attempt_re_runs_the_strategy_and_the_synthesis(self):
        """The execute_reasoning entry clear lets every retry extract anew."""
        llm = _ScriptedLLM(_FAILING_SCRIPT)
        _solution, trace_info = _engine(llm).solve_problem(_PROBLEM)

        # Each failed validation counts one retry; the third reaches the limit.
        attempts = Defaults.MAX_RETRIES
        assert len(llm.field_requests(ContextKeys.PROPOSED_SOLUTION)) == attempts
        assert len(llm.field_requests(ContextKeys.CONCLUSION)) == attempts
        entries = _visited(trace_info).count(OrchestratorStates.EXECUTE_REASONING)
        assert entries == attempts


_STUCK_FSM: dict[str, Any] = {
    "name": "stuck_reasoning",
    "description": "A strategy FSM whose gate never opens",
    "initial_state": "gather",
    "persona": "A careful reasoner",
    "states": {
        "gather": {
            "id": "gather",
            "description": "Gather the premises",
            "purpose": "Collect premises",
            "extraction_instructions": "Extract the premises.",
            "response_instructions": "Summarise the premises.",
            "required_context_keys": ["premises"],
            "transitions": [{"target_state": "wait", "description": "Premises in"}],
        },
        "wait": {
            "id": "wait",
            "description": "Wait for a key the model never gives",
            "purpose": "Wait for the gate",
            "extraction_instructions": "Extract the gate key.",
            "response_instructions": "Report progress on the gate WAIT-MARKER.",
            "required_context_keys": ["never_set"],
            "transitions": [
                {
                    "target_state": "done",
                    "description": "Gate opened",
                    "conditions": [
                        {
                            "description": "The gate key is present",
                            "requires_context_keys": ["never_set"],
                        }
                    ],
                }
            ],
        },
        "done": {
            "id": "done",
            "description": "Terminal",
            "purpose": "Finish",
            "response_instructions": "Give the conclusion.",
        },
    },
}


def _registry_with(monkeypatch: pytest.MonkeyPatch, **fsms: dict[str, Any]) -> None:
    """Make every engine built from now on resolve the named strategies to ``fsms`` instead
    (a name missing from ``fsms`` keeps its built-in; a ``None`` value drops the strategy).
    The engine reads ``strategy_registry`` at construction, so the patch must come first."""
    import copy

    from fsm_llm.core.verify.executable import load_executable
    from fsm_llm.engine.executables import ExecutableRegistry, FsmBodyExecutable
    from fsm_llm.reasoning import executables
    from fsm_llm.reasoning.strategy_files import STRATEGY_ORDER, load_document

    def build() -> ExecutableRegistry:
        registry = ExecutableRegistry()
        for name in STRATEGY_ORDER:
            if name in fsms and fsms[name] is None:
                continue
            if name not in fsms:
                registry.register(executables._strategy_executable(name))
                continue
            document = load_document(name)
            document["body"]["fsm"] = copy.deepcopy(fsms[name])
            envelope, report = load_executable(document)
            assert envelope is not None and report.is_valid, report.errors
            registry.register(FsmBodyExecutable(envelope))
        return registry

    monkeypatch.setattr(executables, "strategy_registry", build)


def _the_call(context: dict[str, Any]) -> dict[str, Any]:
    record = context[ContextKeys.CALL_RESULT]
    assert isinstance(record, dict)
    return record


class TestForcedPop:
    """A strategy FSM that never ends spends its frame budget (``call.max_steps``)."""

    def test_an_over_budget_strategy_aborts_and_the_solve_still_answers(
        self, monkeypatch
    ):
        _registry_with(monkeypatch, deductive=_STUCK_FSM)
        llm = _ScriptedLLM(_VALID_SCRIPT)
        engine = _engine(llm)
        steps = get_reasoning_fsm("orchestrator")["states"]["execute_reasoning"][
            "call"
        ]["max_steps"]

        solution, trace_info = engine.solve_problem(_PROBLEM)
        context = trace_info["final_context"]

        # Every step of the child replies from `wait` (the first one moves `gather` to
        # `wait`), so the Pass-2 calls carrying its marker count the steps it was given.
        wait_replies = [
            r
            for r in llm.requests
            if isinstance(r, ResponseGenerationRequest)
            and "WAIT-MARKER" in r.system_prompt
        ]
        assert steps == 30 and len(wait_replies) == steps
        record = _the_call(context)
        assert (record["status"], record["reason"]) == ("aborted", "budget_spent")
        assert record["target"] == "reasoning.deductive"
        assert "deductive_conclusion" not in context  # partial results are dropped
        assert solution == _VALID_SCRIPT["final_solution"]
        assert _visited(trace_info)[-1] == OrchestratorStates.FINAL_ANSWER
        assert engine.idle()


class _ClaimingLLM(_ScriptedLLM):
    """A model that claims, in every bulk reply, the keys it may not write."""

    def __init__(self, script: dict[str, Any], claims: dict[str, Any]) -> None:
        super().__init__(script)
        self.claims = claims

    def extract_bulk_data(
        self, request: BulkExtractionRequest
    ) -> DataExtractionResponse:
        self.requests.append(request)
        return DataExtractionResponse(extracted_data=dict(self.claims), confidence=0.9)


def _replies_from(llm: _ScriptedLLM, state_id: str) -> int:
    """Pass-2 calls made from ``state_id`` (one per step that ends there)."""
    tag = f"<current_state>{state_id}</current_state>"
    return sum(
        1
        for r in llm.requests
        if isinstance(r, ResponseGenerationRequest) and tag in r.system_prompt
    )


# The model never synthesizes a solution but claims it is valid.
_CLAIMED_VALID_SCRIPT: dict[str, Any] = {
    key: value
    for key, value in _VALID_SCRIPT.items()
    if key != ContextKeys.PROPOSED_SOLUTION
}


class TestHandlerOnlyGate:
    """A model reply cannot write the validation verdict or the counters (D-054)."""

    def test_a_bulk_claim_of_validity_does_not_open_the_gate(self):
        llm = _ClaimingLLM(
            _CLAIMED_VALID_SCRIPT,
            claims={
                ContextKeys.VALIDATION_RESULT: True,
                ContextKeys.SOLUTION_CONFIDENCE: 1.0,
            },
        )
        _solution, trace_info = _engine(llm).solve_problem(_PROBLEM)
        context = trace_info["final_context"]

        # No solution was ever proposed: every attempt fails validation.
        assert context[ContextKeys.VALIDATION_RESULT] is False
        assert context[ContextKeys.RETRY_COUNT] == Defaults.MAX_RETRIES
        assert context[ContextKeys.MAX_RETRIES_REACHED] is True
        assert context[ContextKeys.SOLUTION_CONFIDENCE] < 1.0
        entries = _visited(trace_info).count(OrchestratorStates.EXECUTE_REASONING)
        assert entries == Defaults.MAX_RETRIES

    def test_no_field_extraction_is_minted_for_a_handler_only_key(self):
        # validate_refine is entered with no verdict on every attempt.
        llm = _ScriptedLLM(_CLAIMED_VALID_SCRIPT)
        _engine(llm).solve_problem(_PROBLEM)

        for key in ORCHESTRATOR_HANDLER_ONLY_KEYS:
            assert llm.field_requests(key) == [], key

    def test_a_merged_calculator_solution_gets_a_handler_verdict(self):
        """The calculator's solution, merged back on pop, is judged by the
        validator handler: no model verdict is needed to finish."""
        script = {
            "problem_type": "arithmetic",
            "problem_components": ["2", "+", "3"],
            "problem_domain": "math",
            "recommended_reasoning_type": "simple_calculator",
            "reasoning_strategy": "simple_calculator",
            "strategy_rationale": "plain addition",
            "calculation_expression": "2 + 3",
            "key_insights": ["addition"],
            "final_solution": "5",
        }
        llm = _ScriptedLLM(script)
        solution, trace_info = _engine(llm).solve_problem("What is 2 + 3?")
        context = trace_info["final_context"]

        assert solution == "5"
        assert context[ContextKeys.PROPOSED_SOLUTION] == 5
        assert context[ContextKeys.VALIDATION_RESULT] is True
        assert context[ContextKeys.RETRY_COUNT] == 0
        assert _visited(trace_info)[-1] == OrchestratorStates.FINAL_ANSWER


_HYBRID_SCRIPT: dict[str, Any] = {
    **_VALID_SCRIPT,
    "problem_aspects": ["validity"],
    "reasoning_map": {"validity": "deductive"},
    "analytical_breakdown": "two premises",
    "component_relationships": "premise chain",
    "logical_conclusions": ["Socrates is mortal"],
    "reasoning_chain": ["major", "minor", "conclusion"],
    "creative_insights": ["none needed"],
    "novel_approaches": ["none"],
    "evaluation_results": "sound",
    "integrated_solution": "Socrates is mortal",
    "reasoning_synthesis_notes": "deduction suffices",
    "final_hybrid_solution": "Socrates is mortal",
    "reasoning_synthesis": "deduction",
}


# The state the hybrid back edge leaves from, and the loops the file allows it.
_EVALUATION = "critical_evaluation"
_HYBRID_LOOPS = 2


class TestHybridLoopBound:
    """The hybrid back edge runs twice at most: the file bounds it by the visit counter."""

    def test_the_back_edge_runs_at_most_twice(self):
        # The model always asks for refinement and tries to reset the counter.
        reset = {_EVALUATION: 0}
        llm = _ClaimingLLM(
            _HYBRID_SCRIPT,
            claims={
                ContextKeys.NEEDS_REFINEMENT: True,
                "visits": reset,
                "_visits": reset,
            },
        )
        _solution, trace_info = _engine(llm).solve_problem(
            _PROBLEM,
            {ContextKeys.PREFERRED_REASONING_TYPE: ReasoningType.HYBRID.value},
        )
        context = trace_info["final_context"]

        # One pass plus the refinements, then on to the terminal.
        passes = 1 + _HYBRID_LOOPS
        assert _replies_from(llm, "identify_components") == passes
        assert _replies_from(llm, _EVALUATION) == passes
        assert _replies_from(llm, "finalize_hybrid") == 1
        assert _the_call(context)["status"] == "ok"
        assert _the_call(context)["target"] == "reasoning.hybrid"
        assert context[ContextKeys.FINAL_HYBRID_SOLUTION] == "Socrates is mortal"


# The keys the five looped hybrid states extract (required_context_keys).
_HYBRID_BODY_KEYS = (
    ContextKeys.PROBLEM_ASPECTS,
    ContextKeys.REASONING_MAP,
    ContextKeys.ANALYTICAL_BREAKDOWN,
    ContextKeys.COMPONENT_RELATIONSHIPS,
    ContextKeys.LOGICAL_CONCLUSIONS,
    ContextKeys.REASONING_CHAIN,
    ContextKeys.CREATIVE_INSIGHTS,
    ContextKeys.NOVEL_APPROACHES,
    ContextKeys.EVALUATION_RESULTS,
)


class TestHybridRefinementReExtracts:
    """The hybrid back edge re-runs the body extractions (F-RS-01)."""

    def _solve(self):
        llm = _ClaimingLLM(_HYBRID_SCRIPT, claims={ContextKeys.NEEDS_REFINEMENT: True})
        _solution, trace_info = _engine(llm).solve_problem(
            _PROBLEM,
            {ContextKeys.PREFERRED_REASONING_TYPE: ReasoningType.HYBRID.value},
        )
        return llm, trace_info["final_context"]

    def test_each_body_key_is_requested_once_per_pass(self):
        llm, _context = self._solve()

        passes = 1 + _HYBRID_LOOPS
        for key in _HYBRID_BODY_KEYS:
            assert len(llm.field_requests(key)) == passes, key

    def test_the_loop_still_ends_at_the_cap(self):
        llm, context = self._solve()

        passes = 1 + _HYBRID_LOOPS
        assert _the_call(context)["target"] == "reasoning.hybrid"
        assert _the_call(context)["status"] == "ok"
        assert _replies_from(llm, _EVALUATION) == passes
        assert _replies_from(llm, "finalize_hybrid") == 1

    def test_the_cleared_set_is_the_body_plus_the_refinement_flag(self):
        cleared = get_reasoning_fsm("hybrid")["states"]["identify_components"]["clear"]
        assert set(cleared) == {*_HYBRID_BODY_KEYS, ContextKeys.NEEDS_REFINEMENT}
        # Keys built after the loop are not looped.
        assert ContextKeys.INTEGRATED_SOLUTION not in cleared
        assert ContextKeys.FINAL_HYBRID_SOLUTION not in cleared


# problem_components never arrives: problem_analysis never leaves.
_NEVER_ENDING_SCRIPT: dict[str, Any] = {
    key: value
    for key, value in _VALID_SCRIPT.items()
    if key != ContextKeys.PROBLEM_COMPONENTS
}


class _MovingLLM(_ScriptedLLM):
    """``_ScriptedLLM`` whose bulk extraction writes one NEW note per call: a solve that keeps
    moving and never finishes, so only a budget stops it. Plan 9ee64bbc D-021: the run loop's
    dwell rule stops a solve that stands still (``_NEVER_ENDING_SCRIPT`` alone, see
    ``TestAStalledSolve``), so the budget rows run on this double."""

    def __init__(self, script: dict[str, Any]) -> None:
        super().__init__(script)
        self._notes = itertools.count(1)

    def extract_bulk_data(
        self, request: BulkExtractionRequest
    ) -> DataExtractionResponse:
        self.requests.append(request)
        note = f"analysis_note_{next(self._notes)}"
        return DataExtractionResponse(
            extracted_data={note: "still working"}, confidence=0.9
        )


class _CancelsAtReply(_ScriptedLLM):
    """``_ScriptedLLM`` that sets ``token`` while it writes its ``at``-th reply (the greeting is
    the first, step k the (k + 1)-th)."""

    def __init__(self, script: dict[str, Any], token: Any, at: int) -> None:
        super().__init__(script)
        self.token, self.at, self.replies = token, at, 0

    def generate_response(
        self, request: ResponseGenerationRequest
    ) -> ResponseGenerationResponse:
        self.replies += 1
        if self.replies == self.at:
            self.token.cancel()
        return super().generate_response(request)


class TestSpentBudget:
    """A solve that does not finish has no answer and keeps its partial context (D-014). It moves
    at every step (``_MovingLLM``): one that stands still stops earlier (``TestAStalledSolve``)."""

    def test_aborts_with_the_partial_context(self):
        engine = _engine(_MovingLLM(_NEVER_ENDING_SCRIPT))

        result = engine.run()

        assert (result.status, result.reason) == (Status.ABORTED, Reason.BUDGET_SPENT)
        assert result.answer is None and result.outputs == {}
        assert result.detail["steps_done"] == result.detail["limit"] == 180
        partial = result.detail["partial_context"]
        assert partial[ContextKeys.PROBLEM_STATEMENT] == _PROBLEM
        assert partial[ContextKeys.PROBLEM_TYPE] == "logic puzzle"
        assert ContextKeys.PROBLEM_COMPONENTS not in partial
        # The conversation was ended after the context was read.
        assert engine.idle()


class TestAStalledSolve:
    """Plan 9ee64bbc step 5 (D-013, D-020): a solve that stands still (``problem_components``
    never arrives, so ``problem_analysis`` changes nothing from step 2 on) is stopped by the run
    loop's dwell rule after three such steps: ``aborted/needs_user_input`` with the partial
    context, where it used to spend all 180 steps and end ``aborted/budget_spent``. The solve's
    token and ledger ride in its ``before_step``, which the loop cannot read, so the solve reads
    them itself after the return: a cancel or a spent ledger still wins."""

    def test_it_stops_for_input_with_the_partial_context(self):
        """Red on the parent (``budget_spent`` after 180 steps). Kills: the suspension not mapped
        (a solve read as finished), a handle or an answer on it."""
        llm = _ScriptedLLM(_NEVER_ENDING_SCRIPT)
        engine = _engine(llm)

        result = engine.run()

        assert (result.status, result.reason) == (
            Status.ABORTED,
            Reason.NEEDS_USER_INPUT,
        )
        assert result.answer is None and result.outputs == {}
        assert result.handle is None
        assert result.detail["suspended"] is True
        assert (
            result.detail["steps_done"] == 4
        )  # step 1 moves, steps 2 to 4 stand still
        assert "needs user input" in result.detail["message"]
        partial = result.detail["partial_context"]
        assert partial[ContextKeys.PROBLEM_STATEMENT] == _PROBLEM
        assert partial[ContextKeys.PROBLEM_TYPE] == "logic puzzle"
        assert ContextKeys.PROBLEM_COMPONENTS not in partial
        # the greeting and one reply per step, no more model calls than the four steps
        assert (
            len([r for r in llm.requests if isinstance(r, ResponseGenerationRequest)])
            == 5
        )
        assert engine.idle()

    def test_a_token_set_during_the_last_step_still_cancels(self):
        """The token is set while step 4 runs; the loop stops at round 5 before any hook, so the
        solve must read its own token. Green on the parent (its hook raises there). Kills: the
        suspension mapped before ``raise_if_stopped``."""
        context = RunContext()
        engine = _engine(
            _CancelsAtReply(_NEVER_ENDING_SCRIPT, context.cancel, at=5), context=context
        )

        result = engine.run()

        assert (result.status, result.reason) == (Status.ABORTED, Reason.CANCELLED)
        assert (
            result.detail["partial_context"][ContextKeys.PROBLEM_STATEMENT] == _PROBLEM
        )
        assert engine.idle()

    def test_a_ledger_spent_by_the_last_step_still_says_budget_spent(self):
        """A shared ledger of four steps is spent by step 4; the loop stops at round 5 before
        the hook would refuse the charge, so the solve must read its own ledger. Green on the
        parent. Kills: the suspension mapped before ``raise_if_stopped``."""
        context = RunContext(budget=RunBudget(max_steps=4))
        engine = _engine(_ScriptedLLM(_NEVER_ENDING_SCRIPT), context=context)

        result = engine.run()

        assert (result.status, result.reason) == (Status.ABORTED, Reason.BUDGET_SPENT)
        assert result.detail["shared_budget"] == "steps"
        assert (result.detail["limit"], result.detail["steps_done"]) == (4, 4)
        assert context.budget.steps_taken == 4
        assert engine.idle()


class _FinalReplyFailsLLM(_ScriptedLLM):
    """The final_answer reply fails (as a prompt over core's cap does)."""

    def generate_response(
        self, request: ResponseGenerationRequest
    ) -> ResponseGenerationResponse:
        tag = f"<current_state>{OrchestratorStates.FINAL_ANSWER}</current_state>"
        if tag in request.system_prompt:
            self.requests.append(request)
            raise LLMResponseError("system_prompt over the 30000-character cap")
        return super().generate_response(request)


class TestFailedSolveKeepsWhatItHad:
    """Review pass 15 W1 (D-058): any failed solve, not only a spent budget,
    reports the context it reached, so an answer validated before a failing
    last step is not lost."""

    def test_a_failing_final_step_carries_the_partial_context(self):
        engine = _engine(_FinalReplyFailsLLM(_VALID_SCRIPT))

        result = engine.run()

        assert (result.status, result.reason) == (Status.FAILED, Reason.PROVIDER_ERROR)
        assert result.answer is None
        assert result.detail["error"] == "LLMResponseError"
        assert "30000-character cap" in result.detail["message"]
        partial = result.detail["partial_context"]
        assert (
            partial[ContextKeys.PROPOSED_SOLUTION]
            == _VALID_SCRIPT[ContextKeys.PROPOSED_SOLUTION]
        )
        assert partial[ContextKeys.VALIDATION_RESULT] is True
        assert engine.idle()


class TestAFailedStepStopsTheSolve:
    """D-058, on the graph: a step of the orchestrator that does not run ends the solve in
    ``solve_failed`` with no answer, instead of going on without it."""

    def test_a_spent_classifier_budget_fails_the_solve(self, monkeypatch):
        load = solve_module.load_fsm

        def one_step(name: str) -> dict[str, Any]:
            fsm = load(name)
            if name == "orchestrator":
                fsm["states"]["classify"]["call"]["max_steps"] = 1
            return fsm

        monkeypatch.setattr(solve_module, "load_fsm", one_step)
        engine = _engine(_ScriptedLLM(_VALID_SCRIPT))

        result = engine.run()

        assert (result.status, result.reason) == (Status.ABORTED, Reason.BUDGET_SPENT)
        assert "state 'classify': aborted/budget_spent" in result.detail["message"]
        assert result.detail["partial_context"]["problem_type"] == "logic puzzle"
        assert result.answer is None and engine.idle()

    def test_a_validator_crash_fails_the_solve_at_once(self, monkeypatch):
        def _always_crash(context: dict[str, Any]) -> dict[str, Any]:
            raise _HandlerCrash("validate_solution crashed")

        monkeypatch.setattr(primitives, "validate_solution", _always_crash)
        engine = _engine(_ScriptedLLM(_VALID_SCRIPT))

        result = engine.run()

        # Not the step budget hiding the real error.
        assert "state 'validate': failed/unexpected_error" in result.detail["message"]
        assert (result.status, result.answer) == (Status.FAILED, None)
        assert engine.idle()


class TestAMissingStrategy:
    """D-031 supersedes 089d0ec7/D-009: a strategy the registry cannot resolve fails the CALL
    (``failed/unknown_target``), the failure edge runs and the solve goes on without it. No
    other strategy is substituted: the fallback applies to a value outside the closed list only.
    The closed list is the eligible strategies of the registry the engine read (plan baa37f40
    D-033), so a strategy the registry never held is not a target at all (second row)."""

    def test_a_listed_target_the_registry_cannot_resolve_fails_the_call(
        self, monkeypatch
    ):
        registry = strategy_registry()
        engine = _engine(_ScriptedLLM(_VALID_SCRIPT), registry=registry)
        resolve = registry.resolve_target

        def vanished(target_id: str, **kwargs: Any) -> Any:
            return (
                None
                if target_id == "reasoning.deductive"
                else resolve(target_id, **kwargs)
            )

        monkeypatch.setattr(registry, "resolve_target", vanished)

        solution, trace_info = engine.solve_problem(_PROBLEM)
        context = trace_info["final_context"]

        record = _the_call(context)
        assert (record["status"], record["reason"]) == ("failed", "unknown_target")
        assert record["target"] == "reasoning.deductive"
        assert solution == _VALID_SCRIPT["final_solution"]
        # the analytical strategy (the fallback id) did not stand in
        assert ContextKeys.INTEGRATED_ANALYSIS not in context
        assert ContextKeys.DEDUCTIVE_CONCLUSION not in context
        assert engine.idle()

    def test_a_strategy_the_registry_never_held_is_no_target_and_the_fallback_runs(
        self, monkeypatch
    ):
        _registry_with(monkeypatch, deductive=None)
        engine = _engine(_ScriptedLLM(_VALID_SCRIPT))
        from fsm_llm.reasoning import executables

        definition = solve_module.solve_graph(
            executables.strategy_registry()
        ).definition
        targets = definition["states"]["execute_reasoning"]["call"]["choose"]["targets"]
        assert "reasoning.deductive" not in targets

        _solution, trace_info = engine.solve_problem(_PROBLEM)

        record = _the_call(trace_info["final_context"])
        assert (record["status"], record["target"]) == ("ok", "reasoning.analytical")
        assert engine.idle()


class TestFailingPop:
    """Review pass 15 W3 (D-053(3)): a pop that fails stops the solve; it is
    not swallowed into a "successful" solve on the strategy's context."""

    def test_a_failing_pop_raises_and_leaves_nothing_live(self, monkeypatch):
        engine = _engine(_ScriptedLLM(_VALID_SCRIPT))

        def _explode(*args: Any, **kwargs: Any) -> str:
            raise RuntimeError("pop exploded")

        engine.prepare = lambda api: monkeypatch.setattr(api, "pop_fsm", _explode)

        with pytest.raises(ReasoningExecutionError, match="pop exploded") as info:
            engine.run()

        assert isinstance(info.value.__cause__, RuntimeError)
        assert engine.idle()


class TestNumericZeroAnswer:
    """Review pass 15 W4: a calculator result of 0 is an answer."""

    def test_a_zero_result_validates_on_the_first_attempt(self):
        script = {
            "problem_type": "arithmetic",
            "problem_components": ["5", "-", "5"],
            "problem_domain": "math",
            "recommended_reasoning_type": "simple_calculator",
            "reasoning_strategy": "simple_calculator",
            "strategy_rationale": "plain subtraction",
            "calculation_expression": "5 - 5",
            "key_insights": ["subtraction"],
            "final_solution": "0",
        }
        solution, trace_info = _engine(_ScriptedLLM(script)).solve_problem(
            "What is 5 - 5?"
        )
        context = trace_info["final_context"]

        assert solution == "0"
        assert context[ContextKeys.PROPOSED_SOLUTION] == 0
        assert context[ContextKeys.VALIDATION_RESULT] is True
        assert context[ContextKeys.RETRY_COUNT] == 0


_CALC = ContextKeys.CALCULATION_RESULT
_CALC_SCRIPT: dict[str, Any] = {
    "problem_type": "arithmetic",
    "problem_components": ["15%", "of", "240"],
    "problem_domain": "math",
    "recommended_reasoning_type": "simple_calculator",
    "reasoning_strategy": "simple_calculator",
    "strategy_rationale": "a percentage",
    "calculation_expression": "0.15 * 240",
    "key_insights": ["percentage"],
    "final_solution": "36",
}


class TestCalculatorEvaluatesTheExpression:
    """The calculator strategy asks the model for one expression; a program evaluates it."""

    def test_the_program_computes_what_the_model_only_wrote_down(self):
        claims = {_CALC: 999, ContextKeys.CALCULATION_ERROR: "x"}  # a bulk claim
        llm = _ClaimingLLM(_CALC_SCRIPT, claims)
        _solution, info = _engine(llm).solve_problem("What is 15% of 240?")
        context = info["final_context"]

        assert context[_CALC] == context[ContextKeys.PROPOSED_SOLUTION] == 36
        assert type(context[_CALC]) is int
        assert context[ContextKeys.VALIDATION_RESULT] is True
        assert len(llm.field_requests(ContextKeys.CALCULATION_EXPRESSION)) == 1
        for key in (_CALC, ContextKeys.CALCULATION_ERROR, "operand1", "operator"):
            assert llm.field_requests(key) == [], key
        # no Pass 2 reply from any state, and no request at all from the two program states
        assert _replies_from(llm, "extract_elements") == 0
        for state in ("perform_calculation", "record_calculation"):
            assert not any(
                f"<current_state>{state}<" in getattr(r, "system_prompt", "")
                for r in llm.requests
            ), state

    @pytest.mark.parametrize("written", [5, 7.5])
    def test_a_number_written_as_the_expression_is_still_an_expression(self, written):
        """The field is a ``str`` field: a JSON number reads as its text, it is not refused."""
        script = {**_CALC_SCRIPT, "calculation_expression": written}
        _solution, info = _engine(_ScriptedLLM(script)).solve_problem("What is 5?")

        assert info["final_context"][_CALC] == written
        assert info["final_context"][ContextKeys.RETRY_COUNT] == 0

    def test_a_long_result_reaches_the_answer_digit_for_digit(self):
        """The model's own ``final_solution`` (a cut number) is never what is returned."""
        script = {
            **_CALC_SCRIPT,
            "calculation_expression": "2 ** 100",
            "final_solution": "126765060022822",
        }
        llm = _ScriptedLLM(script)
        solution, info = _engine(llm).solve_problem("What is 2^100?")

        assert solution == info["final_context"][ContextKeys.FINAL_SOLUTION]
        assert solution == "1267650600228229401496703205376"
        assert llm.field_requests(ContextKeys.FINAL_SOLUTION) == []

    @pytest.mark.parametrize(
        ("expression", "written", "reason"),
        [
            ("10 / 0", "Division by zero is undefined.", "division by zero"),
            ("2 ^ 10", "1000", "not an arithmetic expression"),
        ],
    )
    def test_a_refused_expression_never_ends_with_the_models_own_answer(
        self, expression, written, reason
    ):
        """D-052: the model's text beside a refusal is no solution; the bounded
        retry runs and the solve ends with the fixed message."""
        script = {
            **_CALC_SCRIPT,
            "calculation_expression": expression,
            "proposed_solution": written,
            "final_solution": written,
        }
        llm = _ScriptedLLM(script)
        solution, info = _engine(llm).solve_problem("What is 2^10?")
        context = info["final_context"]

        assert solution == f"The calculation could not be completed: {reason}"
        assert context[ContextKeys.CALCULATION_ERROR_DETAILS] == reason
        assert context.get(_CALC) is None
        assert context[ContextKeys.RETRY_COUNT] == Defaults.MAX_RETRIES
        assert context[ContextKeys.MAX_RETRIES_REACHED] is True
        assert llm.field_requests(ContextKeys.FINAL_SOLUTION) == []

    def test_a_bulk_claim_of_the_result_is_not_the_answer_of_a_refused_solve(self):
        script = {**_CALC_SCRIPT, "calculation_expression": "10 / 0"}
        llm = _ClaimingLLM(script, {_CALC: 999})
        solution, info = _engine(llm).solve_problem("10 / 0?")

        assert "999" not in solution and "division by zero" in solution
        assert info["final_context"].get(_CALC) is None

    def test_a_refusal_then_a_success_keeps_no_stale_error(self):
        class Seq(_ScriptedLLM):
            asked = 0

            def extract_field(self, request):
                if request.field_name == ContextKeys.CALCULATION_EXPRESSION:
                    self.asked += 1
                    expression = "10 / 0" if self.asked == 1 else "6 * 7"
                    self.script = {**self.script, request.field_name: expression}
                return super().extract_field(request)

        script = {k: v for k, v in _CALC_SCRIPT.items() if k != "final_solution"}
        solution, info = _engine(Seq(script)).solve_problem("What is 6 times 7?")
        context = info["final_context"]

        assert solution == "42" and context[_CALC] == 42
        assert context[ContextKeys.RETRY_COUNT] == 1
        assert context.get(ContextKeys.CALCULATION_ERROR_DETAILS) is None

    def test_a_callers_claim_does_not_survive_into_the_answer(self):
        context = {_CALC: 999, ContextKeys.CALCULATION_ERROR_DETAILS: "stale"}
        script = {k: v for k, v in _CALC_SCRIPT.items() if k != "final_solution"}
        solution, info = _engine(_ScriptedLLM(script)).solve_problem(
            "What is 15% of 240?", initial_context=context
        )

        assert solution == "36"
        assert info["final_context"].get(ContextKeys.CALCULATION_ERROR_DETAILS) is None

    @pytest.mark.parametrize("missing", ["10 / 0", None])
    def test_an_error_nobody_explains_retries_at_most_the_limit(self, missing):
        script = {**_CALC_SCRIPT, "calculation_expression": missing}
        llm = _ScriptedLLM(script)
        _solution, info = _engine(llm).solve_problem("10 / 0?")

        assert info["final_context"][ContextKeys.RETRY_COUNT] == Defaults.MAX_RETRIES
        assert len(llm.requests) < 120  # an edge gated on the key cost 428 calls

    def test_a_record_claimed_by_a_reply_is_no_result(self):
        """The call record is a result key: no reply can write it, so none can pass off
        arithmetic of its own as the calculator's."""
        forged = {
            "status": "ok",
            "state": "perform_calculation",
            "value": {_CALC: 999, ContextKeys.CALCULATION_ERROR: None},
        }
        script = {**_CALC_SCRIPT, "calculation_expression": "10 / 0"}
        llm = _ClaimingLLM(script, {ContextKeys.CALL_RESULT: forged})
        solution, info = _engine(llm).solve_problem("10 / 0?")

        assert solution == "The calculation could not be completed: division by zero"
        assert info["final_context"].get(_CALC) is None

    def test_a_calculator_that_did_not_run_is_a_refusal_not_model_arithmetic(
        self, monkeypatch
    ):
        def explode(context):
            raise RuntimeError("calculator bug")

        monkeypatch.setattr(primitives, "execute_calculation", explode)
        llm = _ScriptedLLM(_CALC_SCRIPT)
        solution, info = _engine(llm).solve_problem("What is 15% of 240?")
        context = info["final_context"]

        assert solution == (
            "The calculation could not be completed: the calculator did not run"
        )
        assert context.get(_CALC) is None
        assert context[ContextKeys.VALIDATION_RESULT] is False
        assert context[ContextKeys.RETRY_COUNT] == Defaults.MAX_RETRIES

    def test_a_callers_tool_cannot_take_the_place_of_the_calculator(self):
        context = RunContext(tools=private_primitives())
        with pytest.raises(NameCollisionError, match="reasoning_calculate"):
            _engine(_ScriptedLLM({}), context=context).run()


class TestCallerCannotDriveTheStrategy:
    """Review pass 15 note 9: the engine's strategy keys are dropped from a caller's
    initial_context, and a forged call record cannot skip or redirect the call (D3)."""

    def test_a_stale_push_flag_of_an_older_caller_does_not_break_the_solve(self):
        solution, trace_info = _engine(_ScriptedLLM(_VALID_SCRIPT)).solve_problem(
            _PROBLEM, {"reasoning_push_pending": True}
        )

        assert solution == _VALID_SCRIPT["final_solution"]
        assert trace_info["final_context"][ContextKeys.VALIDATION_RESULT] is True

    def test_a_caller_cannot_name_a_strategy_before_the_analysis(self):
        llm = _ScriptedLLM(_VALID_SCRIPT)
        _solution, trace_info = _engine(llm).solve_problem(
            _PROBLEM,
            {ContextKeys.REASONING_TYPE_SELECTED: ReasoningType.CREATIVE.value},
        )
        context = trace_info["final_context"]

        # Only the strategy the orchestrator chose ran.
        assert context[ContextKeys.REASONING_TYPE_SELECTED] == "deductive"
        assert _the_call(context)["target"] == "reasoning.deductive"
        assert ContextKeys.BEST_CREATIVE_SOLUTION not in context
        assert context[ContextKeys.DEDUCTIVE_CONCLUSION] == "Socrates is mortal"

    def test_a_forged_final_call_record_does_not_skip_the_strategy(self):
        """A public ``call_result`` with no state stamp belongs to any call state, so the
        solve drops it from the caller's context. Kills: ``call_result`` out of
        ``SOLVE_DRIVER_KEYS`` (the classifier call would be skipped)."""
        forged = {"status": "ok", "target": "reasoning.creative", "reason": None}
        llm = _ScriptedLLM(_VALID_SCRIPT)
        _solution, trace_info = _engine(llm).solve_problem(
            _PROBLEM, {ContextKeys.CALL_RESULT: forged}
        )
        context = trace_info["final_context"]

        assert _the_call(context)["target"] == "reasoning.deductive"
        assert context[ContextKeys.DEDUCTIVE_CONCLUSION] == "Socrates is mortal"

    def test_a_forged_validation_record_does_not_open_the_gate(self):
        """Kills: ``validation_record`` out of ``SOLVE_DRIVER_KEYS`` (an unstamped record
        skips the validator and its forged value passes the solution)."""
        forged = {
            "status": "ok",
            "reason": None,
            "value": {
                "retry_count": 0,
                "validation_checks": {},
                "validation_result": True,
                "solution_confidence": 1.0,
                "max_retries_reached": False,
            },
        }
        _solution, trace_info = _engine(_ScriptedLLM(_FAILING_SCRIPT)).solve_problem(
            _PROBLEM, {ContextKeys.VALIDATION_RECORD: forged}
        )
        context = trace_info["final_context"]

        assert context[ContextKeys.VALIDATION_RESULT] is False
        assert context[ContextKeys.RETRY_COUNT] == Defaults.MAX_RETRIES
        assert context[ContextKeys.MAX_RETRIES_REACHED] is True


class TestMalformedClassifierValues:
    """Review pass 16 C1 (D-060): a badly shaped classifier value from the model never fails
    the solve; a recommendation that is no strategy name runs ``analytical``."""

    def test_a_malformed_value_still_solves(self, subtests):
        for case_id, (overrides, classified) in zip(
            [
                "alternatives-str",
                "alternatives-dicts",
                "alternatives-number",
                "intent-list-is-unknown",
                "intent-empty-is-fallback",
                "justification-list",
                "domain-dict",
            ],
            [
                # Seen live (e1f63a9 P2_t1): a str for an (any) list field.
                (
                    {ContextKeys.ALTERNATIVE_APPROACHES: '["cost first", "ratio"]'},
                    "deductive",
                ),
                (
                    {ContextKeys.ALTERNATIVE_APPROACHES: [{"name": "x"}, "inductive"]},
                    "deductive",
                ),
                ({ContextKeys.ALTERNATIVE_APPROACHES: 3}, "deductive"),
                (
                    {ContextKeys.RECOMMENDED_REASONING_TYPE: ["deductive", "x"]},
                    "analytical",
                ),
                ({ContextKeys.RECOMMENDED_REASONING_TYPE: ""}, "analytical"),
                ({ContextKeys.STRATEGY_JUSTIFICATION: ["a", "b"]}, "deductive"),
                ({ContextKeys.PROBLEM_DOMAIN: {"primary": "logic"}}, "deductive"),
            ],
            strict=True,
        ):
            with subtests.test(msg=case_id, overrides=overrides, classified=classified):
                llm = _ScriptedLLM({**_VALID_SCRIPT, **overrides})
                solution, trace_info = _engine(llm).solve_problem(_PROBLEM)
                context = trace_info["final_context"]

                assert solution == _VALID_SCRIPT["final_solution"]
                assert (
                    context[ContextKeys.CLASSIFIED_PROBLEM_TYPE]
                    == f"reasoning.{classified}"
                )
                assert context[ContextKeys.REASONING_TYPE_SELECTED] == classified

    def test_well_shaped_values_pass_unchanged(self):
        _solution, trace_info = _engine(_ScriptedLLM(_VALID_SCRIPT)).solve_problem(
            _PROBLEM
        )
        context = trace_info["final_context"]

        assert context[ContextKeys.CLASSIFIED_PROBLEM_TYPE] == "reasoning.deductive"
        assert context[ContextKeys.CLASSIFICATION_JUSTIFICATION] == "a syllogism"
        assert context[ContextKeys.PROBLEM_DOMAIN] == "logic"
        assert context[ContextKeys.ALTERNATIVE_APPROACHES] == ["analytical"]


class _HandlerCrash(RuntimeError):
    """Raised by a patched primitive."""


def _crash_on_first_call(monkeypatch: pytest.MonkeyPatch, name: str) -> list[Any]:
    """Patch ``primitives.name`` (before the solve binds it) to raise ``_HandlerCrash``
    on its first call and delegate afterwards; returns the list of recorded calls."""
    function = getattr(primitives, name)
    calls: list[Any] = []

    def patched(*args: Any) -> Any:
        calls.append(args)
        if len(calls) == 1:
            raise _HandlerCrash(f"{name} crashed")
        return function(*args)

    monkeypatch.setattr(primitives, name, patched)
    return calls


class TestEachPrimitiveFailureStopsTheSolve:
    """Review pass 16 W2: one crash of the choice or of the validator ends the solve; a
    later call would work, so a skipped failure would finish it."""

    @pytest.mark.parametrize(
        ("name", "state"),
        [("strategy_for", "select"), ("validate_solution", "validate")],
        ids=["selector", "validator"],
    )
    def test_a_crash_stops_the_solve(self, monkeypatch, name, state):
        calls = _crash_on_first_call(monkeypatch, name)
        engine = _engine(_ScriptedLLM(_HYBRID_SCRIPT))

        result = engine.run()

        assert len(calls) == 1
        assert f"state '{state}': failed/unexpected_error" in result.detail["message"]
        assert (result.status, result.answer) == (Status.FAILED, None)
        assert engine.idle()


class TestPartialContextReadFailure:
    """Review pass 16 note 5: a get_data that raises ValueError (a stack torn
    down mid-run) while a failed solve reads its partial context still gives
    ReasoningExecutionError and ends the conversation."""

    def test_value_error_on_the_read_is_reported_and_the_solve_ended(self, monkeypatch):
        engine = _engine(_ScriptedLLM(_VALID_SCRIPT))
        popped: list[bool] = []

        def prepare(api: Any) -> None:
            original_get_data = api.get_data

            def failing_pop(*args: Any, **kwargs: Any) -> str:
                popped.append(True)
                raise RuntimeError("pop exploded")

            def get_data(conversation_id: str) -> dict[str, Any]:
                if popped:
                    raise ValueError(f"Unknown conversation ID: {conversation_id}")
                return original_get_data(conversation_id)

            monkeypatch.setattr(api, "pop_fsm", failing_pop)
            monkeypatch.setattr(api, "get_data", get_data)

        engine.prepare = prepare

        with pytest.raises(ReasoningExecutionError, match="pop exploded") as info:
            engine.run()

        assert info.value.details["partial_context"] is None
        assert isinstance(info.value.__cause__, RuntimeError)
        assert engine.idle()


class TestCallerCannotCarryAClassification:
    """Review pass 16 note 7: a caller-set classified_problem_type is dropped.
    With no problem_type in the caller's context the classifier then runs; a
    carried problem_type still skips it (pass 17 W3, Known open)."""

    def test_a_carried_classification_is_dropped(self):
        llm = _ScriptedLLM(_VALID_SCRIPT)
        _solution, trace_info = _engine(llm).solve_problem(
            _PROBLEM,
            {ContextKeys.CLASSIFIED_PROBLEM_TYPE: ReasoningType.CREATIVE.value},
        )
        context = trace_info["final_context"]

        assert [r.call_type for r in llm.completions] == ["classification"]
        assert context[ContextKeys.CLASSIFIED_PROBLEM_TYPE] == "reasoning.deductive"
        assert context[ContextKeys.REASONING_TYPE_SELECTED] == "deductive"
        assert ContextKeys.BEST_CREATIVE_SOLUTION not in context


_NON_STR_VALUES = [["logic"], 7, {"kind": "logic"}]
_NON_STR_IDS = ["list", "number", "dict"]


class TestNonStrProblemType:
    """Review pass 17 W1 (D-061): a non-str problem_type (caller context or
    model value) reads as "" in the validator and the retry limiter, so the
    solve finishes instead of failing on `.lower()`."""

    def test_a_caller_non_str_problem_type_solves(self, subtests):
        for case_id, problem_type in zip(_NON_STR_IDS, _NON_STR_VALUES, strict=True):
            with subtests.test(msg=case_id, problem_type=problem_type):
                solution, trace_info = _engine(
                    _ScriptedLLM(_VALID_SCRIPT)
                ).solve_problem(_PROBLEM, {ContextKeys.PROBLEM_TYPE: problem_type})
                context = trace_info["final_context"]

                assert solution == _VALID_SCRIPT["final_solution"]
                assert context[ContextKeys.VALIDATION_RESULT] is True

    def test_the_validator_reads_it_as_empty(self, subtests):
        for case_id, problem_type in zip(_NON_STR_IDS, _NON_STR_VALUES, strict=True):
            with subtests.test(msg=case_id, problem_type=problem_type):
                context = {
                    ContextKeys.PROPOSED_SOLUTION: "x",
                    ContextKeys.PROBLEM_TYPE: problem_type,
                }

                result = primitives.validate_solution(context)

                assert result[ContextKeys.VALIDATION_RESULT] is False
                assert result[ContextKeys.MAX_RETRIES_REACHED] is False


class TestTheModelStrategyNeverChooses:
    """The classification runs after ``strategy_selection`` whatever the caller preset, so the
    model's ``reasoning_strategy`` (any shape) chooses nothing."""

    def test_the_classified_strategy_runs(self, subtests):
        for case_id, strategy in zip(
            [*_NON_STR_IDS, "a-name"], [*_NON_STR_VALUES, "creative"], strict=True
        ):
            with subtests.test(msg=case_id, strategy=strategy):
                llm = _ScriptedLLM(
                    {**_VALID_SCRIPT, ContextKeys.REASONING_STRATEGY: strategy}
                )
                _solution, trace_info = _engine(llm).solve_problem(
                    _PROBLEM, {ContextKeys.PROBLEM_TYPE: "logic puzzle"}
                )
                context = trace_info["final_context"]

                assert [r.call_type for r in llm.completions] == ["classification"]
                assert context[ContextKeys.REASONING_TYPE_SELECTED] == "deductive"


class _InterruptingLLM(_ScriptedLLM):
    """Raises ``exc`` when asked for ``field`` (an interrupt inside a pushed FSM).

    ``frames_at_raise`` records how many instances the orchestrator manager held
    at that moment (the orchestrator and the pushed strategy frame: 2).
    """

    def __init__(self, script: dict[str, Any], field: str, exc: BaseException) -> None:
        super().__init__(script)
        self.field = field
        self.exc = exc
        self.frames_at_raise: int | None = None
        self.api: Any = None

    def extract_field(self, request: FieldExtractionRequest) -> FieldExtractionResponse:
        if request.field_name == self.field:
            self.frames_at_raise = len(self.api.fsm_manager.instances)
            raise self.exc
        return super().extract_field(request)


_INTERRUPTS = [KeyboardInterrupt, SystemExit]


class TestAnInterruptEndsTheSolve:
    """F1 (reasoning audit 1.2): a KeyboardInterrupt or SystemExit is the
    caller's signal and reaches it unwrapped, but the orchestrator conversation
    (and a pushed strategy frame) is ended, not left in the manager."""

    @pytest.mark.parametrize("interrupt", _INTERRUPTS)
    def test_an_interrupt_in_the_run_leaves_no_conversation(
        self, monkeypatch, interrupt
    ):
        engine = _engine(_ScriptedLLM(_VALID_SCRIPT))

        async def interrupted(*args: Any, **kwargs: Any) -> Any:
            raise interrupt()

        engine.prepare = lambda api: monkeypatch.setattr(
            api, "arun_until_terminal", interrupted
        )

        with pytest.raises(interrupt):
            engine.run()

        assert engine.idle()

    @pytest.mark.parametrize("interrupt", _INTERRUPTS)
    def test_an_interrupt_inside_a_pushed_strategy_frame_ends_both(self, interrupt):
        llm = _InterruptingLLM(_VALID_SCRIPT, "conclusion", interrupt())
        engine = _engine(llm)
        engine.prepare = lambda api: setattr(llm, "api", api)

        with pytest.raises(interrupt):
            engine.run()

        assert llm.frames_at_raise == 2  # the strategy frame was pushed and live
        assert engine.idle()

    def test_an_ordinary_error_is_still_wrapped(self, monkeypatch):
        engine = _engine(_ScriptedLLM(_VALID_SCRIPT))

        async def boom(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("boom")

        engine.prepare = lambda api: monkeypatch.setattr(
            api, "arun_until_terminal", boom
        )

        with pytest.raises(ReasoningExecutionError, match="boom"):
            engine.run()

        assert engine.idle()

    @pytest.mark.parametrize("owned", [False, True], ids=["callers", "its_own"])
    def test_the_event_log_writer_is_released_after_an_interrupt(
        self, monkeypatch, tmp_path, owned
    ):
        from fsm_llm.runtime import EventLog

        log = tmp_path / "log" if owned else EventLog(tmp_path / "log")
        engine = _engine(_ScriptedLLM(_VALID_SCRIPT), context=RunContext(event_log=log))
        seen: list[tuple[Any, str]] = []

        async def interrupted(conversation_id: str, **kwargs: Any) -> Any:
            used = engine.orchestrator.event_log
            seen.append((used, conversation_id))
            assert used.has_writer(conversation_id)
            raise KeyboardInterrupt

        engine.prepare = lambda api: monkeypatch.setattr(
            api, "arun_until_terminal", interrupted
        )

        with pytest.raises(KeyboardInterrupt):
            engine.run()

        ((used, conversation_id),) = seen
        assert not used.has_writer(conversation_id)
        used.close()


class _InsightsLateLLM(_ScriptedLLM):
    """Answers ``key_insights`` with null on its FIRST ask and a value after."""

    def extract_field(self, request: FieldExtractionRequest) -> FieldExtractionResponse:
        if request.field_name == ContextKeys.KEY_INSIGHTS:
            asked = len(self.field_requests(ContextKeys.KEY_INSIGHTS))
            self.requests.append(request)
            value = None if asked == 0 else self.script[ContextKeys.KEY_INSIGHTS]
            return FieldExtractionResponse(
                field_name=request.field_name,
                value=value,
                confidence=0.9 if value is not None else 0.0,
            )
        return super().extract_field(request)


class TestAnEarlyVerdictWaitsForTheInsights:
    """F2 (reasoning audit 1.1): the attempt is judged once the whole synthesis step is
    done, so key_insights that arrive late in it cost no strategy pass and no retry (D-054)."""

    def test_late_insights_do_not_cost_a_retry(self):
        llm = _InsightsLateLLM(_VALID_SCRIPT)
        _solution, trace_info = _engine(llm).solve_problem(_PROBLEM)
        context = trace_info["final_context"]

        assert len(llm.field_requests(ContextKeys.KEY_INSIGHTS)) >= 2  # was late
        assert _visited(trace_info).count(OrchestratorStates.EXECUTE_REASONING) == 1
        assert context[ContextKeys.RETRY_COUNT] == 0
        assert context[ContextKeys.VALIDATION_RESULT] is True

    def test_insights_that_never_arrive_still_count_one_failed_attempt(self):
        script = {**_VALID_SCRIPT, ContextKeys.KEY_INSIGHTS: None}
        llm = _ScriptedLLM(script)
        _solution, trace_info = _engine(llm).solve_problem(_PROBLEM)
        context = trace_info["final_context"]

        assert context[ContextKeys.RETRY_COUNT] == Defaults.MAX_RETRIES
        assert context[ContextKeys.MAX_RETRIES_REACHED] is True
