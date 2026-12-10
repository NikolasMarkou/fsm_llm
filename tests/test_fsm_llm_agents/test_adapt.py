from __future__ import annotations

"""Tests for fsm_llm.agents.adapt module."""

from typing import Any
from unittest.mock import MagicMock

import pytest

from fsm_llm.agents import Agent
from fsm_llm.agents.constants import (
    ContextKeys,
    Defaults,
    StopReason,
)
from fsm_llm.agents.exceptions import BudgetExhaustedError
from fsm_llm.core.definitions import (
    AgentError,
    DataExtractionResponse,
    FieldExtractionRequest,
    FieldExtractionResponse,
    FSMDefinition,
    ResponseGenerationRequest,
    ResponseGenerationResponse,
)
from fsm_llm.llm import LLMInterface
from fsm_llm.testing import PromptGroundedLLM
from fsm_llm.tools import ToolRegistry
from tests.agent_reads import fsm_for_run, tool_calls
from tests.pattern_fsms import build_adapt_fsm
from tests.test_fsm_llm_agents.support import _Out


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

    def test_create_without_tools(self):
        agent = Agent("adapt")
        assert agent.tools is None

    def test_create_with_config_override(self):
        agent = Agent("adapt", max_iterations=15, model="gpt-4o-mini")
        assert agent.config.max_iterations == 15
        assert agent.config.model == "gpt-4o-mini"

    def test_has_run_method(self):
        agent = Agent("adapt")
        assert callable(getattr(agent, "run", None))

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

    def test_fsm_has_all_five_states(self):
        expected = {"attempt", "assess", "decompose", "run_subtasks", "combine"}
        assert set(build_adapt_fsm()["states"]) == expected

    def test_fsm_is_valid_definition(self):
        fsm_def = FSMDefinition(**build_adapt_fsm())
        assert fsm_def.name == "adapt_agent"

    def test_attempt_transitions_to_assess(self):
        fsm = build_adapt_fsm()
        targets = {t["target_state"] for t in fsm["states"]["attempt"]["transitions"]}
        assert "assess" in targets

    def test_assess_transitions_to_combine_and_decompose(self):
        fsm = build_adapt_fsm()
        targets = {t["target_state"] for t in fsm["states"]["assess"]["transitions"]}
        assert "combine" in targets
        assert "decompose" in targets

    def test_decompose_runs_the_subtasks_then_combines(self):
        states = build_adapt_fsm()["states"]
        targets = {t["target_state"] for t in states["decompose"]["transitions"]}
        assert targets == {"run_subtasks", "combine"}
        assert {t["target_state"] for t in states["run_subtasks"]["transitions"]} == {
            "combine"
        }

    def test_run_subtasks_applies_the_private_primitive_only(self):
        call = build_adapt_fsm()["states"]["run_subtasks"]["call"]
        assert call["target"] == "adapt_subtasks"
        assert call["on_failure"] == "combine"
        assert call["returns"] == {"subtask_results": "value.subtask_results"}

    def test_combine_is_terminal(self):
        fsm = build_adapt_fsm()
        assert fsm["states"]["combine"]["transitions"] == []

    def test_the_file_binds_one_hook_and_no_handler(self):
        from fsm_llm.agents.pattern_files import load_envelope

        envelope = load_envelope("adapt")
        assert [(h.hook, h.at) for h in envelope.body.run.hooks] == [
            ("agents.raise_run_ending_error", "after_run")
        ]
        assert envelope.requires.tools == "none"

    def test_default_task_description(self):
        fsm = build_adapt_fsm()
        assert fsm["description"] == "ADaPT agent with recursive decomposition"

    def test_persona_mentions_adaptive(self):
        fsm = build_adapt_fsm()
        assert "adaptive" in fsm["persona"].lower()

    def test_assess_success_priority_higher_than_decompose(self):
        """Lower priority number = higher confidence in TransitionEvaluator."""
        fsm = build_adapt_fsm()
        assess_transitions = fsm["states"]["assess"]["transitions"]
        combine_success_priority = None
        decompose_priority = None
        for t in assess_transitions:
            if t["target_state"] == "combine" and combine_success_priority is None:
                combine_success_priority = t["priority"]
            elif t["target_state"] == "decompose":
                decompose_priority = t["priority"]
        assert combine_success_priority is not None
        assert decompose_priority is not None
        assert combine_success_priority < decompose_priority

    def test_max_depth_embedded_in_fsm(self):
        """The max_depth option is the bound of the depth check of assess -> decompose."""
        fsm = build_adapt_fsm(max_depth=7)
        decompose = [
            t
            for t in fsm["states"]["assess"]["transitions"]
            if t["target_state"] == "decompose"
        ]
        assert len(decompose) == 1
        assert {"<": [{"var": "current_depth"}, 7]} in decompose[0]["conditions"][0][
            "logic"
        ]["and"]


class TestADaPTConstants:
    """Tests for ADaPT-related constants."""

    def test_context_keys_attempt_result(self):
        assert ContextKeys.ATTEMPT_RESULT == "attempt_result"

    def test_context_keys_attempt_succeeded(self):
        assert ContextKeys.ATTEMPT_SUCCEEDED == "attempt_succeeded"

    def test_context_keys_subtask_results(self):
        assert ContextKeys.SUBTASK_RESULTS == "subtask_results"

    def test_context_keys_current_depth(self):
        assert ContextKeys.CURRENT_DEPTH == "current_depth"

    def test_defaults_max_decomposition_depth(self):
        assert Defaults.MAX_DECOMPOSITION_DEPTH == 3


class TestADaPTJSONLeakFix:
    """Regression tests for the adapt JSON-leak bug (plan_2026-05-31_03830272/D-001):
    (A) success no longer hard-coded True; (B) raw extraction-envelope responses
    must not surface as the final answer."""

    # --- Part B: _is_extraction_envelope -------------------------------------

    # --- Part B: _extract_answer skips the envelope --------------------------
    def test_extract_answer_skips_envelope_returns_default(self):
        agent = Agent("adapt")
        answer = agent._extract_answer(
            {}, ['{"extracted_data": {}, "reasoning": "Continue. has no info"}']
        )
        assert answer == "Agent could not determine an answer."

    def test_extract_answer_keeps_prose_response(self):
        agent = Agent("adapt")
        answer = agent._extract_answer({}, ["Paris is the capital of France."])
        assert answer == "Paris is the capital of France."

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


class _SilentKeysLLM(LLMInterface):
    """Mock LLM that never extracts ``silent`` keys; ``values`` overrides the
    plain-string value every other field gets."""

    def __init__(self, silent: set[str], values: dict[str, Any] | None = None):
        self.model = "mock-model"
        self.silent = silent
        self.values = values or {}

    def extract_field(self, request: FieldExtractionRequest) -> FieldExtractionResponse:
        silent = request.field_name in self.silent
        value = None if silent else self.values.get(request.field_name, "some text")
        return FieldExtractionResponse(
            field_name=request.field_name,
            value=value,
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


class TestADaPTLoopStatesNeverBlock:
    """Plan plan-2026-09-24T045559-3e4eb3e5 step 2.1 (review concern 4)."""

    MAX_ITERATIONS = 4

    @pytest.mark.parametrize("state", ["assess", "decompose"])
    def test_state_has_unconditional_fallback_edge(self, state):
        transitions = build_adapt_fsm()["states"][state]["transitions"]
        fallbacks = [t for t in transitions if not t.get("conditions")]
        assert len(fallbacks) == 1
        assert fallbacks[0]["target_state"] == "combine"
        assert fallbacks[0]["priority"] > max(
            t["priority"] for t in transitions if t.get("conditions")
        )

    def _run(self, llm: LLMInterface) -> tuple[Any, list[int]]:
        agent = Agent("adapt", max_iterations=self.MAX_ITERATIONS, llm_interface=llm)
        loop_counts: list[int] = []
        real_loop = agent._run_conversation_loop

        def _recording_loop(*args: Any, **kwargs: Any):
            responses, final_context, iteration = real_loop(*args, **kwargs)
            loop_counts.append(iteration)
            return responses, final_context, iteration

        agent._run_conversation_loop = _recording_loop  # type: ignore[method-assign]
        return agent.run("Solve 2+2"), loop_counts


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
        return ResponseGenerationResponse(
            message=message, message_type="response", reasoning="script"
        )


def _adapt(llm: LLMInterface, max_depth: int = 1) -> Agent:
    return Agent(
        "adapt",
        max_iterations=10,
        timeout_seconds=60.0,
        max_depth=max_depth,
        llm_interface=llm,
    )


class TestADaPTBudgetErrorsPropagate:
    """A subtask's budget/timeout error ends the whole run (D-014 holder)."""

    def test_holder_contract(self):
        from fsm_llm.agents.run_guards import RunEndingErrorHolder

        holder = RunEndingErrorHolder()
        holder.raise_if_set()  # empty: no-op
        assert holder.capture(AgentError("ordinary")) is False
        assert not holder.is_set
        first = BudgetExhaustedError("iterations", 3)
        assert holder.capture(first) is True
        assert holder.capture(BudgetExhaustedError("time", 1)) is True
        with pytest.raises(BudgetExhaustedError) as info:
            holder.raise_if_set()
        assert info.value is first


class TestADaPTFanOutCap:
    def test_fifty_subtasks_run_at_most_the_cap(self, caplog):
        llm = _DecomposeScriptLLM([f"sub {i}" for i in range(50)])
        result = _adapt(llm).run("root task")
        assert len(llm.sub_tasks_seen) == Defaults.ADAPT_MAX_SUBTASKS
        assert len(result.outputs[ContextKeys.SUBTASK_RESULTS]) == (
            Defaults.ADAPT_MAX_SUBTASKS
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

    def test_lowercase_or_stops_at_first_success(self):
        llm = _DecomposeScriptLLM(
            ["sub a", "sub b", "sub c"], operator="or", sub_success={"sub a": False}
        )
        result = _adapt(llm).run("root task")
        assert llm.sub_tasks_seen == ["sub a", "sub b"]
        assert result.success is True

    def test_answer_comes_from_subtasks_not_failed_attempt(self):
        # An empty COMBINE reply falls back to the joined subtask answers.
        llm = _DecomposeScriptLLM(["sub a", "sub b"], combine_message="")
        result = _adapt(llm).run("root task")
        assert result.success is True
        assert _DecomposeScriptLLM.ROOT_ATTEMPT not in result.answer
        assert "answer for sub a" in result.answer
        assert "answer for sub b" in result.answer

    def test_answer_is_the_combine_reply_of_a_decomposed_run(self):
        # D-004: the COMBINE reply synthesises the subtask answers and ships.
        llm = _DecomposeScriptLLM(
            ["sub a", "sub b"], combine_message="Synthesised: a and b together."
        )
        result = _adapt(llm).run("root task")
        assert result.answer == "Synthesised: a and b together."
        assert _DecomposeScriptLLM.ROOT_ATTEMPT not in result.answer
        assert (result.success, result.detail["stop_reason"]) == (
            True,
            StopReason.EVIDENCE,
        )

    def test_an_envelope_combine_reply_falls_back_to_the_subtask_answers(self):
        llm = _DecomposeScriptLLM(
            ["sub a", "sub b"], combine_message='{"extracted_data": {}}'
        )
        result = _adapt(llm).run("root task")
        assert result.answer == "answer for sub a\n\nanswer for sub b"
        assert (result.success, result.detail["stop_reason"]) == (
            True,
            StopReason.EVIDENCE,
        )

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

    def test_a_cut_combine_reply_is_shipped_and_flagged_truncated(self):
        class _CutCombine(_DecomposeScriptLLM):
            def generate_response(self, request):
                out = super().generate_response(request)
                if "<current_state>combine<" in request.system_prompt:
                    return out.model_copy(update={"truncated": True})
                return out

        llm = _CutCombine(["sub a", "sub b"], combine_message="Synthesised: a and")
        result = _adapt(llm).run("root task")
        assert result.answer == "Synthesised: a and"
        assert (result.success, result.detail["stop_reason"]) == (
            False,
            StopReason.TRUNCATED,
        )

    def test_a_cut_combine_reply_that_is_not_shipped_is_not_flagged(self):
        class _CutCombine(_DecomposeScriptLLM):
            def generate_response(self, request):
                out = super().generate_response(request)
                if "<current_state>combine<" in request.system_prompt:
                    return out.model_copy(update={"truncated": True})
                return out

        llm = _CutCombine(["sub a", "sub b"], combine_message="")
        result = _adapt(llm).run("root task")
        assert result.answer == "answer for sub a\n\nanswer for sub b"
        assert (result.success, result.detail["stop_reason"]) == (
            True,
            StopReason.EVIDENCE,
        )

    def test_a_reply_before_combine_is_never_shipped_as_the_answer(self):
        # No decomposition ran: _extract_answer keeps its old order.
        agent = Agent("adapt")
        ctx = {ContextKeys.ATTEMPT_RESULT: "the attempt"}
        assert agent._extract_answer(ctx, ["an earlier reply"]) == "the attempt"

    def test_decompose_is_not_a_tool_call(self):
        llm = _DecomposeScriptLLM(["sub a"], sub_success={"sub a": False})
        result = _adapt(llm).run("root task")
        assert all(c.tool_name != "decompose" for c in tool_calls(result))
        assert result.success is False


class TestShortAnswer:
    """F-AM-02 (D-010): a short attempt result or reply ships as the answer;
    the extraction-envelope skip and an empty value stay."""

    @pytest.mark.parametrize("value", ["Paris", "42", "Yes"])
    def test_a_short_attempt_result_is_the_answer(self, value: str):
        answer = Agent("adapt")._extract_answer(
            {ContextKeys.ATTEMPT_RESULT: value}, ["A long unrelated closing reply."]
        )
        assert answer == value

    @pytest.mark.parametrize("value", ["Paris", "42", "Yes"])
    def test_a_short_reply_is_the_answer(self, value: str):
        assert Agent("adapt")._extract_answer({}, [value]) == value

    def test_a_short_envelope_is_still_skipped(self):
        answer = Agent("adapt")._extract_answer({}, ['{"extracted_data": {}}'])
        assert answer == "Agent could not determine an answer."

    def test_an_empty_run_still_ends_on_the_failure_sentence(self):
        answer = Agent("adapt")._extract_answer(
            {ContextKeys.ATTEMPT_RESULT: "  "}, ["  ", ""]
        )
        assert answer == "Agent could not determine an answer."

    @pytest.mark.parametrize("value", ["Paris", "42", "Yes"])
    def test_a_run_ships_a_short_succeeded_attempt(self, value: str):
        llm = _SilentKeysLLM(
            silent=set(),
            values={
                ContextKeys.ATTEMPT_RESULT: value,
                ContextKeys.ATTEMPT_SUCCEEDED: True,
            },
        )
        result = _adapt(llm).run("Name the capital of France")
        assert result.answer == value


# -------------------------------------------------------------------------
# F-AP-16 (plan-2026-11-06T093029-0068b055 step 6, D-007, D-016 and D-017): ADaPT
# runs no tool, so it neither advertises nor logs one.
# -------------------------------------------------------------------------


def _marker_registry(calls: list[Any]) -> ToolRegistry:
    def zzz_marker_tool(params):
        calls.append(params)
        return "marker result"

    registry = ToolRegistry()
    registry.register_function(
        zzz_marker_tool, name="zzz_marker_tool", description="Marker tool"
    )
    return registry


def _instruction_strings(node: Any) -> list[str]:
    """Every string in the built FSM dict (instructions, purposes, fields)."""
    if isinstance(node, str):
        return [node]
    if isinstance(node, dict):
        return [s for v in node.values() for s in _instruction_strings(v)]
    if isinstance(node, (list, tuple)):
        return [s for v in node for s in _instruction_strings(v)]
    return []


class TestADaPTRunsNoTool:
    def test_adapt_prompts_name_no_tool_even_with_a_registry(self):
        fsm = build_adapt_fsm()
        text = "\n".join(_instruction_strings(fsm))
        assert "zzz_marker_tool" not in text
        assert "Available tools" not in text
        llm = _SilentKeysLLM(
            silent=set(),
            values={
                ContextKeys.ATTEMPT_RESULT: "Paris",
                ContextKeys.ATTEMPT_SUCCEEDED: True,
            },
        )
        agent = Agent("adapt", _marker_registry([]), llm_interface=llm)
        assert "zzz_marker_tool" not in "\n".join(
            _instruction_strings(fsm_for_run(agent, "some task", None))
        )

    def test_build_adapt_fsm_has_no_registry_parameter(self):
        import inspect

        assert "registry" not in inspect.signature(build_adapt_fsm).parameters
        with pytest.raises(TypeError):
            build_adapt_fsm(registry=_marker_registry([]))  # type: ignore[call-arg]
        assert list(inspect.signature(build_adapt_fsm).parameters) == [
            "max_depth",
            "context_keys",
        ]

    def test_the_private_primitive_runs_no_tool_of_the_agent(self):
        from fsm_llm.agents.pattern_primitives import ADAPT_TOOL, runs_tools

        assert runs_tools((ADAPT_TOOL,)) is False

    def test_tools_argument_is_accepted_and_never_called(self):
        calls: list[Any] = []
        registry = _marker_registry(calls)
        llm = _SilentKeysLLM(
            silent=set(),
            values={
                ContextKeys.ATTEMPT_RESULT: "Paris",
                ContextKeys.ATTEMPT_SUCCEEDED: True,
            },
        )
        agent = Agent("adapt", registry, llm_interface=llm)
        assert agent.tools is registry
        result = agent.run("Name the capital of France")
        assert result.detail["tools_used"] == []
        assert calls == []


def _make_mock_classifier(schema, **kwargs):
    classifier_instance = MagicMock()
    first_intent = schema.intents[0].name if schema.intents else "unknown"

    def _classify(msg, context=None):
        result = MagicMock()
        result.intent = first_intent
        result.confidence = 0.9
        result.reasoning = "mock"
        result.entities = {}
        return result

    classifier_instance.classify.side_effect = _classify
    return classifier_instance


class TestADaPTSubtaskExecution:
    """The ``run_subtasks`` state applies the private primitive ``adapt_subtasks``: once when the
    attempt failed and decomposed, never when it succeeded."""

    @staticmethod
    def _spy(monkeypatch) -> list[dict[str, Any]]:
        import fsm_llm.agents.pattern_primitives as primitives

        seen: list[dict[str, Any]] = []
        real = primitives.adapt_subtasks

        def spy(context, run_subtask, max_depth, holder):
            seen.append({"context": dict(context), "max_depth": max_depth})
            return real(context, run_subtask, max_depth, holder)

        monkeypatch.setattr(primitives, "adapt_subtasks", spy)
        return seen

    def test_subtasks_are_run_by_the_primitive(self, monkeypatch):
        seen = self._spy(monkeypatch)
        llm = _DecomposeScriptLLM(["Define neural networks", "Explain backprop"])
        agent = Agent(
            "adapt",
            max_iterations=15,
            timeout_seconds=30.0,
            max_depth=2,
            llm_interface=llm,
        )

        result = agent.run("Explain how neural networks learn")

        (call,) = seen
        assert call["context"]["subtasks"] == [
            "Define neural networks",
            "Explain backprop",
        ]
        assert call["context"]["operator"] == "AND"
        assert call["context"]["current_depth"] == 0
        assert call["max_depth"] == 2
        assert [e["depth"] for e in result.outputs["subtask_results"]] == [1, 1]
        assert result.success is True

    def test_subtasks_not_executed_when_attempt_succeeds(self, monkeypatch):
        seen = self._spy(monkeypatch)
        llm = _SilentKeysLLM(
            silent=set(),
            values={
                ContextKeys.ATTEMPT_RESULT: "Complete answer here.",
                ContextKeys.ATTEMPT_SUCCEEDED: True,
            },
        )
        agent = Agent(
            "adapt",
            max_iterations=15,
            timeout_seconds=30.0,
            max_depth=2,
            llm_interface=llm,
        )

        result = agent.run("Simple question")

        assert seen == []
        assert result.success is True

    def test_a_sub_run_is_one_level_down_and_cannot_decompose_past_max_depth(self):
        llm = _DecomposeScriptLLM(["sub a", "sub b"])
        result = _adapt(llm, max_depth=1).run("root task")
        assert [e["depth"] for e in result.outputs["subtask_results"]] == [1, 1]
        # the sub-runs of depth 1 attempt only: no entry of depth 2 exists
        assert llm.sub_tasks_seen == ["sub a", "sub b"]

    def test_the_parents_initial_context_reaches_the_sub_runs(self):
        llm = _DecomposeScriptLLM(["sub a"])
        keys: list[set[str]] = []
        real = llm.extract_field

        def recording(request):
            if str((request.context or {}).get("task")) == "sub a":
                keys.append(set(request.context))
            return real(request)

        llm.extract_field = recording  # type: ignore[method-assign]
        _adapt(llm).run("root task", initial_context={"city": "Paris"})
        assert keys
        assert all("city" in k for k in keys)


class TestADaPTStructuredOutputAndLifecycle:
    """F-AP-02: ADaPT honours ``output_schema`` and registers lifecycle handlers."""

    def _run(self, monkeypatch, **extra):
        calls: list[str] = []
        original = Agent._register_lifecycle_handlers

        def spy(self, api, agent_type):
            calls.append(agent_type)
            return original(self, api, agent_type)

        monkeypatch.setattr(Agent, "_register_lifecycle_handlers", spy)
        llm = PromptGroundedLLM(
            facts={
                "attempt_result": ('{"answer": "x"}', "Plan the trip"),
                "attempt_succeeded": (True, '{"answer": "x"}'),
            }
        )
        agent = Agent(
            "adapt",
            max_iterations=10,
            output_schema=_Out,
            max_depth=1,
            llm_interface=llm,
            **extra,
        )
        result = agent.run("Plan the trip")
        return result, agent.parsed(result), calls

    def test_structured_output_is_filled(self, monkeypatch):
        result, parsed, _ = self._run(monkeypatch)
        assert result.answer == '{"answer": "x"}'
        assert parsed == _Out(answer="x")

    def test_a_sub_run_does_not_fill_the_schema(self, monkeypatch):
        agent = Agent("adapt", max_depth=1, llm_interface=object())
        agent._options = {**agent._options, "depth": 1}
        assert agent._try_parse_structured_output('{"answer": "x"}') is None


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
            message_type="response",
            reasoning="m",
        )


class TestAdaptOperatorIsARunOutput:
    """RED on the parent: a caller-seeded ``operator`` "OR" was kept, core
    never asked the model, the failing subtask never ran and the run
    reported ``(True, "evidence")`` (``probe_adapt.py``)."""

    @pytest.mark.parametrize("seed", ["OR", "or"])
    def test_caller_operator_cannot_change_the_outcome(self, seed: str):
        llm = _AdaptLLM()
        agent = Agent(
            "adapt",
            max_iterations=6,
            model="mock/model",
            max_depth=1,
            llm_interface=llm,
        )

        result = agent.run("root task", initial_context={"operator": seed})

        ran = [entry["subtask"] for entry in result.outputs["subtask_results"]]
        assert ran == ["good sub", "bad sub"]
        assert (result.success, result.detail["stop_reason"]) == (False, "no_result")
        assert llm.fields.count("operator") == 1
        assert result.outputs["operator"] == "AND"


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

    def test_field_prompts_list_the_callers_keys_before_the_key_of_the_state(self):
        _, model = self._run({"city": "Paris"})
        judged = [
            r["system_prompt"]
            for call, r in model.log
            if call == "extract_field" and r["field_name"] == "attempt_succeeded"
        ]
        assert judged
        assert all(
            "'task', 'observations', 'city', 'attempt_result' values" in p
            for p in judged
        )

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

    def test_a_direct_answer_counts_two_iterations_and_has_no_call_record(self):
        from tests.pattern_runs import ScriptedModel

        class _Passing(ScriptedModel):
            def extract_field(self, request):
                out = super().extract_field(request)
                if request.field_name == "attempt_succeeded":
                    return out.model_copy(update={"value": True})
                return out

        agent = Agent(
            "adapt",
            model="mock-model",
            max_iterations=5,
            max_depth=1,
            llm_interface=_Passing(),
        )
        result = agent.run("Plan a trip")
        assert result.detail["iterations_used"] == 2
        assert "call_result" not in result.outputs
