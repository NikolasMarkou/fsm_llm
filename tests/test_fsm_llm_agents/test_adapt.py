from __future__ import annotations

"""Tests for fsm_llm.agents.adapt module."""

from typing import Any

from fsm_llm.agents import Agent
from fsm_llm.agents.constants import (
    ContextKeys,
    StopReason,
)
from fsm_llm.core.definitions import (
    DataExtractionResponse,
    FieldExtractionRequest,
    FieldExtractionResponse,
    FSMDefinition,
    ResponseGenerationRequest,
    ResponseGenerationResponse,
)
from fsm_llm.llm import LLMInterface
from fsm_llm.tools import ToolRegistry
from tests.pattern_fsms import build_adapt_fsm


def _dummy_tool(params):
    return "result"


def _make_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register_function(_dummy_tool, name="search", description="Search the web")
    return registry


class TestADaPTCreation:
    """Tests for adapt agent initialization."""

    def test_create_with_tools(self):
        registry = _make_registry()
        agent = Agent("adapt", registry)
        assert agent.tools is registry

    def test_run_takes_no_depth_or_clock_parameter(self):
        """The depth and the clock of a sub-run ride the attempt's options and scope, not run()."""
        import inspect

        assert list(inspect.signature(Agent.run).parameters) == [
            "self",
            "task",
            "initial_context",
        ]


class TestADaPTFSM:
    """The FSM the file ``patterns/adapt.json`` makes."""

    def test_basic_fsm_structure(self):
        fsm = build_adapt_fsm()
        assert fsm["name"] == "adapt_agent"
        assert fsm["initial_state"] == "attempt"
        assert len(fsm["states"]) == 5

    def test_fsm_is_valid_definition(self):
        fsm_def = FSMDefinition(**build_adapt_fsm())
        assert fsm_def.name == "adapt_agent"

    def test_default_task_description(self):
        fsm = build_adapt_fsm()
        assert fsm["description"] == "ADaPT agent with recursive decomposition"


class TestADaPTJSONLeakFix:
    """Regression tests for the adapt JSON-leak bug:
    (A) success no longer hard-coded True; (B) raw extraction-envelope responses
    must not surface as the final answer."""

    # --- Part B: _is_extraction_envelope -------------------------------------

    # --- Part B: _extract_answer skips the envelope --------------------------

    def test_extract_answer_ignores_a_final_answer_key(self):
        # D-046 (plan 07ad3f8c): no pattern writes final_answer; it is no
        # answer source, so the combine reply wins over a planted key.
        agent = Agent("adapt")
        answer = agent._extract_answer(
            {ContextKeys.FINAL_ANSWER: "A planted final answer."},
            ["The capital names are equal length.", '{"extracted_data": {}}'],
        )
        assert answer == "The capital names are equal length."

    # --- Part A: success guard (same call adapt.run() now makes) --------------


# -------------------------------------------------------------------------
# D-002 sibling sweep: assess and decompose must not BLOCK when their gating
# key never extracts (no PRE_TRANSITION limiter runs on a BLOCKED turn).
# -------------------------------------------------------------------------


# -------------------------------------------------------------------------
# PAT-04 (plan-2026-09-29T103145-06a5ec0a step 12): budget errors propagate,
# fan-out is capped, a failed decomposition is not a success.
# -------------------------------------------------------------------------


class _DecomposeScriptLLM(LLMInterface):
    """Scripted ADaPT model: the root attempt fails and decomposes into
    ``subtasks``; each subtask run answers from ``sub_success``.

    Extraction reads ``task`` from the request context: a task that is one of
    ``subtasks`` is a subtask run (depth 1), anything else the root run. The
    typed ADaPT field prompts no longer show ``current_depth`` (fix 21.1 of
    plan 06a5ec0a narrowed them to the task and the attempt). ``sub_tasks_seen`` records every subtask run
    in order (one entry per subtask ``attempt`` extraction).
    """

    ROOT_ATTEMPT = "ROOT FAILED ATTEMPT that must never be the answer"

    def __init__(
        self,
        subtasks: list[str],
        operator: str = "AND",
        sub_success: dict[str, bool] | None = None,
        root_final: str | None = None,
        combine_message: str = "step done",
    ) -> None:
        self.model = "mock-model"
        self.combine_message = combine_message
        self.subtasks = subtasks
        self.operator = operator
        self.sub_success = sub_success or {}
        self.root_final = root_final
        self.sub_tasks_seen: list[str] = []

    def _value(self, field: str, depth: int, task: str) -> Any:
        ok = self.sub_success.get(task, True)
        if field == ContextKeys.ATTEMPT_RESULT:
            if depth == 0:
                return self.ROOT_ATTEMPT
            self.sub_tasks_seen.append(task)
            return f"answer for {task}" if ok else f"partial attempt for {task}"
        if field == ContextKeys.ATTEMPT_SUCCEEDED:
            return False if depth == 0 else ok
        if field == ContextKeys.SUBTASKS:
            return list(self.subtasks) if depth == 0 else None
        if field == ContextKeys.OPERATOR:
            # Typed optional field of `decompose` (plan 07ad3f8c D-036; it
            # came from that state's bulk call before).
            return self.operator if depth == 0 else None
        if field == ContextKeys.FINAL_ANSWER:
            if depth == 0:
                return self.root_final
            return f"answer for {task}" if ok else None
        return None

    def extract_field(self, request: FieldExtractionRequest) -> FieldExtractionResponse:
        context = request.context or {}
        task = str(context.get(ContextKeys.TASK, ""))
        value = self._value(request.field_name, 1 if task in self.subtasks else 0, task)
        return FieldExtractionResponse(
            field_name=request.field_name,
            value=value,
            confidence=0.9 if value is not None else 0.0,
            reasoning="script",
            is_valid=value is not None,
        )

    def generate_response(
        self, request: ResponseGenerationRequest
    ) -> ResponseGenerationResponse:
        message = (
            self.combine_message
            if "<current_state>combine<" in request.system_prompt
            else "step done"
        )
        return ResponseGenerationResponse(message=message, reasoning="script")


def _adapt(llm: LLMInterface, max_depth: int = 1) -> Agent:
    return Agent(
        "adapt",
        max_iterations=10,
        timeout_seconds=60.0,
        max_depth=max_depth,
        llm_interface=llm,
    )


class TestADaPTDecomposedOutcome:
    def test_all_subtasks_failed_is_not_success(self):
        llm = _DecomposeScriptLLM(
            ["sub a", "sub b"],
            sub_success={"sub a": False, "sub b": False},
            root_final="Combined text that papers over two failed subtasks.",
        )
        result = _adapt(llm).run("root task")
        assert [e["success"] for e in result.outputs["subtask_results"]] == [
            False,
            False,
        ]
        assert result.success is False

    def test_and_with_one_failed_subtask_is_not_success(self):
        llm = _DecomposeScriptLLM(
            ["sub a", "sub b"], operator="AND", sub_success={"sub a": False}
        )
        assert _adapt(llm).run("root task").success is False

    def test_answer_comes_from_subtasks_not_failed_attempt(self):
        # An empty COMBINE reply falls back to the joined subtask answers.
        llm = _DecomposeScriptLLM(["sub a", "sub b"], combine_message="")
        result = _adapt(llm).run("root task")
        assert result.success is True
        assert _DecomposeScriptLLM.ROOT_ATTEMPT not in result.answer
        assert "answer for sub a" in result.answer
        assert "answer for sub b" in result.answer

    def test_an_empty_combine_reply_falls_back_to_the_subtask_answers(self):
        llm = _DecomposeScriptLLM(["sub a", "sub b"], combine_message="")
        result = _adapt(llm).run("root task")
        assert result.answer == "answer for sub a\n\nanswer for sub b"
        assert (result.success, result.detail["stop_reason"]) == (
            True,
            StopReason.EVIDENCE,
        )

    def test_a_failed_decomposition_still_fails_with_a_combine_reply(self):
        llm = _DecomposeScriptLLM(
            ["sub a", "sub b"],
            sub_success={"sub a": False},
            combine_message="Papered over.",
        )
        result = _adapt(llm).run("root task")
        assert result.answer == "Papered over."
        assert (result.success, result.detail["stop_reason"]) == (
            False,
            StopReason.NO_RESULT,
        )


class TestShortAnswer:
    """F-AM-02 (D-010): a short attempt result or reply ships as the answer;
    the extraction-envelope skip and an empty value stay."""

    def test_an_empty_run_still_ends_on_the_failure_sentence(self):
        answer = Agent("adapt")._extract_answer(
            {ContextKeys.ATTEMPT_RESULT: "  "}, ["  ", ""]
        )
        assert answer == "Agent could not determine an answer."


# -------------------------------------------------------------------------
# F-AP-16 (plan-2026-11-06T093029-0068b055 step 6, D-007, D-016 and D-017): ADaPT
# runs no tool, so it neither advertises nor logs one.
# -------------------------------------------------------------------------


class _AdaptLLM(LLMInterface):
    """The attempt of the root task fails, it decomposes into a succeeding
    and a failing subtask, and the model answers ``operator`` AND."""

    def __init__(self) -> None:
        self.model = "mock-model"
        self.fields: list[str] = []

    def extract_field(self, request: Any) -> FieldExtractionResponse:
        name = request.field_name
        self.fields.append(name)
        task = str((request.context or {}).get("task", ""))
        value: Any = {
            "attempt_result": f"attempt at {task}",
            "attempt_succeeded": "good" in task,
            "subtasks": ["good sub", "bad sub"],
            "operator": "AND",
        }.get(name)
        return FieldExtractionResponse(
            field_name=name,
            value=value,
            confidence=0.9,
            reasoning="m",
            is_valid=value is not None,
        )

    def extract_bulk_data(self, request: Any) -> DataExtractionResponse:
        return DataExtractionResponse(extracted_data={})

    def generate_response(self, request: Any) -> ResponseGenerationResponse:
        return ResponseGenerationResponse(
            message="Combined reply of the run, long enough.",
            reasoning="m",
        )


class TestADaPTRequestDifferences:
    """Plan e2f26d0e D-021: the requests of the pattern file against the handler pattern differ in three
    named ways and no other; what the handlers wrote is still written."""

    @staticmethod
    def _run(initial_context: dict[str, Any] | None = None) -> tuple[Any, Any]:
        from tests.pattern_runs import ScriptedModel

        model = ScriptedModel()
        agent = Agent(
            "adapt",
            model="mock-model",
            max_iterations=5,
            max_depth=1,
            llm_interface=model,
        )
        return agent.run("Plan a trip", initial_context), model

    def test_the_combine_reply_of_a_decomposed_run_has_no_extraction_block(self):
        result, model = self._run()
        reply = [r for call, r in model.log if call == "generate_response"][-1]
        assert "<extracted_data>" not in reply["system_prompt"]
        assert '"call_result"' in reply["system_prompt"]
        assert result.outputs["call_result"]["target"] == "adapt_subtasks"
        assert result.outputs["call_result"]["status"] == "ok"

    def test_the_decomposition_is_traced_and_counted_as_before(self):
        result, _ = self._run()
        assert result.outputs["agent_trace"] == [
            {"event": "decompose", "depth": 0, "max_depth": 1}
        ]
        assert result.detail["iterations_used"] == 3
        assert result.outputs.get(ContextKeys.SUBTASKS) is None
