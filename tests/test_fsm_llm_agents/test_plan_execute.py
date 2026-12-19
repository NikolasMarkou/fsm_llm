from __future__ import annotations

"""Tests for fsm_llm.agents.plan_execute module and Plan-Execute FSM definition."""

from typing import ClassVar

import pytest

from fsm_llm.agents import Agent
from fsm_llm.agents.constants import (
    ContextKeys,
    Defaults,
)
from fsm_llm.core.definitions import (
    AgentError,
    FieldExtractionResponse,
    FSMDefinition,
    ResponseGenerationResponse,
)
from fsm_llm.llm import LLMInterface
from fsm_llm.tools import ToolRegistry
from tests.pattern_fsms import build_plan_execute_fsm
from tests.pattern_seams import result_checker
from tests.test_fsm_llm_agents.support import _make_registry

# ---------------------------------------------------------------------------
# plan_execute agent creation
# ---------------------------------------------------------------------------


class TestPlanExecuteAgentCreation:
    """Tests for plan_execute agent initialization."""

    def test_create_with_tools(self):
        registry = _make_registry()
        agent = Agent("plan_execute", registry)
        assert agent.tools is registry
        assert agent.config is not None

    def test_create_default_config(self):
        registry = _make_registry()
        agent = Agent("plan_execute", registry)
        assert agent.config.max_iterations == Defaults.MAX_ITERATIONS

    def test_negative_max_replans_is_refused(self):
        # Parent: -1 silently behaved as 0.
        with pytest.raises(
            AgentError, match=r"max_replans must be an int from 0 to \d+, got int -1"
        ):
            Agent("plan_execute", _make_registry(), max_replans=-1)


# ---------------------------------------------------------------------------
# Plan-Execute FSM definition
# ---------------------------------------------------------------------------


class TestPlanExecuteFSM:
    """Tests for build_plan_execute_fsm function."""

    def test_basic_fsm_structure(self):
        registry = _make_registry()
        fsm = build_plan_execute_fsm(registry)

        assert fsm["name"] == "plan_execute_agent"
        assert fsm["initial_state"] == "plan"
        assert "persona" in fsm
        assert "states" in fsm

    def test_fsm_is_valid_definition(self):
        """The generated FSM should be parseable as an FSMDefinition."""
        registry = _make_registry()
        fsm = build_plan_execute_fsm(registry)
        fsm_def = FSMDefinition(**fsm)
        assert fsm_def.name == "plan_execute_agent"

    def test_fsm_has_all_required_states(self):
        fsm = build_plan_execute_fsm(_make_registry())
        assert set(fsm["states"]) == {
            "plan",
            "describe_step",
            "execute_step",
            "check_result",
            "recorded",
            "check_failed",
            "replan",
            "synthesize",
        }

    def test_synthesize_is_terminal(self):
        registry = _make_registry()
        fsm = build_plan_execute_fsm(registry)
        assert fsm["states"]["synthesize"]["transitions"] == []

    def test_task_never_changes_the_definition(self):
        # The task is only a semantic registry's retrieval query: a plain
        # registry gives one definition, one description (D-002 and D-008
        # of plan a555dcfe).
        registry = _make_registry()
        fsm = build_plan_execute_fsm(registry, task_description="Some task")
        assert fsm == build_plan_execute_fsm(registry)

    def test_default_task_description(self):
        registry = _make_registry()
        fsm = build_plan_execute_fsm(registry)
        assert (
            "plan" in fsm["description"].lower()
            or "execute" in fsm["description"].lower()
        )

    def test_persona_mentions_plan(self):
        registry = _make_registry()
        fsm = build_plan_execute_fsm(registry)
        assert "plan" in fsm["persona"].lower()


# ---------------------------------------------------------------------------
# Plan-Execute constants
# ---------------------------------------------------------------------------


class TestPlanExecuteConstants:
    """Tests for Plan-Execute specific constants."""


# ---------------------------------------------------------------------------
# LV4-01 / D-036: the plan is extracted, not skipped as "already set"
# ---------------------------------------------------------------------------


class _PlanScriptedLLM(LLMInterface):
    """Scripted LLM: the plan comes ONLY from a ``plan_steps`` field extraction."""

    PLAN: ClassVar[list[str]] = [
        "Search for the capital of France",
        "State it in one sentence",
    ]

    def __init__(self) -> None:
        self.model = "mock-model"
        self.asked: list[str] = []

    def extract_field(self, request):
        self.asked.append(request.field_name)
        value = self.PLAN if request.field_name == "plan_steps" else None
        return FieldExtractionResponse(
            field_name=request.field_name,
            value=value,
            confidence=1.0 if value is not None else 0.0,
            reasoning="mock",
            is_valid=value is not None,
        )

    def generate_response(self, request):
        return ResponseGenerationResponse(
            message="ok", message_type="response", reasoning="mock"
        )


class TestPlanIsExtractedThroughTheAgentPath:
    def test_run_extracts_a_non_empty_plan_instead_of_skipping_the_seed(self):
        llm = _PlanScriptedLLM()
        agent = Agent(
            "plan_execute",
            _make_registry(),
            max_iterations=12,
            timeout_seconds=30.0,
            llm_interface=llm,
        )
        result = agent.run("Find the capital of France")

        # RED on the seeded `plan_steps: []`: the skip-if-set filter treats
        # the empty list as set, so no extraction is ever asked.
        assert "plan_steps" in llm.asked
        assert result.outputs["plan_steps"] == _PlanScriptedLLM.PLAN
        # the executor walked the extracted plan, it did not finish at once
        assert result.outputs["current_step_index"] == len(_PlanScriptedLLM.PLAN)


class _NullPlanLLM(_PlanScriptedLLM):
    """The model can never produce a plan: every extraction returns null."""

    def extract_field(self, request):
        self.asked.append(request.field_name)
        return FieldExtractionResponse(
            field_name=request.field_name,
            value=None,
            confidence=0.0,
            reasoning="mock",
            is_valid=False,
        )


class TestUnplannableTaskEndsAsAFailedResult:
    """D-046: the `plan_steps: []` seed is the only exit of the `plan` state's
    key-existence transition, so an unplannable task must end as a normal
    `success=False` result and not raise BudgetExhaustedError."""

    def test_run_returns_a_failed_result_after_a_bounded_number_of_asks(self):
        llm = _NullPlanLLM()
        agent = Agent(
            "plan_execute",
            _make_registry(),
            max_iterations=6,
            timeout_seconds=30.0,
            llm_interface=llm,
        )
        result = agent.run("Find the capital of France")
        assert result.success is False
        # HEAD (no seed): 36 asks then BudgetExhaustedError; measured with the
        # seed and the empty-as-unset filter: exactly 1 ask
        assert llm.asked.count("plan_steps") == 1


# ---------------------------------------------------------------------------
# Step 18 (PAT-01/02): units of the step bodies
# ---------------------------------------------------------------------------


class TestPlanHandlers:
    def _checker(self, **kwargs):
        return result_checker(Agent("plan_execute", **kwargs))


# ---------------------------------------------------------------------------
# F-AR-01 / F-AR-02 (plan 5ed71cf2, D-011): the default max_iterations
# ---------------------------------------------------------------------------


class _StepPlanLLM(LLMInterface):
    """Plan of ``n`` steps. Each execute_step turn selects the ``work`` tool
    with this step's number (read from ``current_step_description``); the
    steps named in ``failing`` are sent to the ``flaky`` tool, which raises."""

    def __init__(self, n_steps: int, failing: frozenset[int] = frozenset()) -> None:
        self.model = "mock-model"
        self.n_steps = n_steps
        self.failing = failing

    def extract_field(self, request):
        desc = str((request.context or {}).get("current_step_description", ""))
        k = int(desc.split("/")[0].removeprefix("Step ")) if desc else 0
        values = {
            ContextKeys.PLAN_STEPS: [f"s{i + 1}" for i in range(self.n_steps)],
            "step_result": f"note {k}" if k else None,
            ContextKeys.TOOL_NAME: ("flaky" if k in self.failing else "work")
            if k
            else None,
            ContextKeys.TOOL_INPUT: {"n": k} if k else None,
        }
        value = values.get(request.field_name)
        return FieldExtractionResponse(
            field_name=request.field_name,
            value=value,
            confidence=1.0 if value is not None else 0.0,
            reasoning="mock",
            is_valid=value is not None,
        )

    def generate_response(self, request):
        return ResponseGenerationResponse(
            message="done", message_type="response", reasoning="mock"
        )


def _work_registry(ran: list[int]) -> ToolRegistry:
    def work(n: int) -> str:
        ran.append(n)
        return f"worked {n}"

    def flaky(n: int) -> str:
        ran.append(n)
        raise RuntimeError(f"step {n} always fails")

    schema = {"properties": {"n": {"type": "integer"}}, "required": ["n"]}
    registry = ToolRegistry()
    registry.register_function(work, parameter_schema=schema)
    registry.register_function(flaky, parameter_schema=schema)
    return registry


class TestPlanExecuteNormalPlan:
    """F-AR-01: at the DEFAULT ``max_iterations`` (10) a plan of 4 or more
    steps ran into the limiter, which flagged the run as forced-stopped and
    made every later tool skip. The existing loop tests use 20 and hid it."""


class TestPlanExecuteReplanCap:
    """F-AR-02: a failed step past ``max_replans`` cuts the plan short; the
    run did not reach its goal, whatever an earlier step achieved."""

    def test_replan_cap_ends_as_a_failed_run_with_no_result(self):
        ran: list[int] = []
        agent = Agent(
            "plan_execute",
            _work_registry(ran),
            timeout_seconds=30.0,
            max_replans=0,
            llm_interface=_StepPlanLLM(3, failing=frozenset({2})),
        )

        result = agent.run("Do the work")

        assert ran == [1, 2]  # s3 never ran
        entries = result.outputs[ContextKeys.STEP_RESULTS]
        assert [e["success"] for e in entries] == [True, False]
        assert result.success is False
        assert result.detail["stop_reason"] == "no_result"
