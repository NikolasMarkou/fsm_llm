from __future__ import annotations

"""Tests for fsm_llm.agents.plan_execute module and Plan-Execute FSM definition."""

from typing import ClassVar

import pytest

from fsm_llm.agents.constants import (
    ContextKeys,
    Defaults,
    HandlerNames,
    PlanExecuteStates,
)
from fsm_llm.agents.definitions import (
    AgentConfig,
    PlanStep,
)
from fsm_llm.agents.handlers.plan_execute import make_replan_handler, make_step_tracker
from fsm_llm.agents.plan_execute import PlanExecuteAgent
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


def _search(params):
    return f"Results for: {params.get('query', '')}"


def _calculate(params):
    return eval(params.get("expression", "0"))


def _make_registry() -> ToolRegistry:
    """Create a registry with dummy tools."""
    registry = ToolRegistry()
    registry.register_function(_search, name="search", description="Search the web")
    registry.register_function(
        _calculate, name="calculate", description="Calculate expression"
    )
    return registry


# ---------------------------------------------------------------------------
# PlanExecuteAgent creation
# ---------------------------------------------------------------------------


class TestPlanExecuteAgentCreation:
    """Tests for PlanExecuteAgent initialization."""

    def test_create_with_tools(self):
        registry = _make_registry()
        agent = PlanExecuteAgent(tools=registry)
        assert agent.tools is registry
        assert agent.config is not None

    def test_create_without_tools(self):
        """PlanExecuteAgent supports tool-less mode (LLM-only execution)."""
        agent = PlanExecuteAgent()
        assert agent.tools is None
        assert agent.config is not None

    def test_create_with_none_tools(self):
        agent = PlanExecuteAgent(tools=None)
        assert agent.tools is None

    def test_create_with_config(self):
        registry = _make_registry()
        config = AgentConfig(max_iterations=5, model="gpt-4o-mini")
        agent = PlanExecuteAgent(tools=registry, config=config)
        assert agent.config.max_iterations == 5
        assert agent.config.model == "gpt-4o-mini"

    def test_create_default_config(self):
        registry = _make_registry()
        agent = PlanExecuteAgent(tools=registry)
        assert isinstance(agent.config, AgentConfig)
        assert agent.config.max_iterations == Defaults.MAX_ITERATIONS

    def test_create_with_custom_max_replans(self):
        registry = _make_registry()
        agent = PlanExecuteAgent(tools=registry, max_replans=5)
        assert agent.max_replans == 5

    def test_negative_max_replans_is_refused(self):
        # Parent: -1 silently behaved as 0.
        with pytest.raises(
            AgentError, match=r"max_replans must be an int from 0 to \d+, got int -1"
        ):
            PlanExecuteAgent(tools=_make_registry(), max_replans=-1)

    def test_zero_max_replans_still_means_no_replan(self):
        agent = PlanExecuteAgent(tools=_make_registry(), max_replans=0)
        assert agent.max_replans == 0

    def test_create_default_max_replans(self):
        registry = _make_registry()
        agent = PlanExecuteAgent(tools=registry)
        assert agent.max_replans == Defaults.MAX_REPLANS

    def test_has_register_handlers_method(self):
        registry = _make_registry()
        agent = PlanExecuteAgent(tools=registry)
        assert hasattr(agent, "_register_handlers")
        assert callable(agent._register_handlers)

    def test_has_run_method(self):
        registry = _make_registry()
        agent = PlanExecuteAgent(tools=registry)
        assert hasattr(agent, "run")
        assert callable(agent.run)

    def test_no_persistent_handlers_attribute(self):
        """AgentHandlers is call-local (built inside run()), never stored on
        self — see decisions.md D-012 (race fix mirroring react.py's D-014)."""
        registry = _make_registry()
        agent = PlanExecuteAgent(tools=registry)
        assert not hasattr(agent, "_handlers")

    def test_register_handlers_wires_executor_when_handlers_present(self):
        """`_register_handlers(api, context)` registers the tool executor
        first when the run has tools (the handlers are the file's, step 15)."""
        from unittest.mock import Mock

        agent = PlanExecuteAgent(tools=_make_registry())
        api = Mock()
        agent._register_handlers(api, agent._handler_context())
        names = [c.args[0].name for c in api.register_handler.call_args_list]
        assert names[0] == "AgentToolExecutor" and len(names) == 5

    def test_register_handlers_skips_executor_when_there_are_no_tools(self):
        """Tool-less mode must not raise and binds no executor: the four plan
        handlers only (the file binds the executor as `optional`, D-012)."""
        from unittest.mock import Mock

        agent = PlanExecuteAgent()
        api = Mock()
        agent._register_handlers(api, agent._handler_context())
        names = [c.args[0].name for c in api.register_handler.call_args_list]
        assert "AgentToolExecutor" not in names and len(names) == 4

    def test_stores_tools_reference(self):
        registry = _make_registry()
        agent = PlanExecuteAgent(tools=registry)
        assert agent.tools is registry
        assert len(agent.tools) == 2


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

    def test_fsm_without_tools_is_valid(self):
        """FSM should be valid even without a tool registry."""
        fsm = build_plan_execute_fsm()
        fsm_def = FSMDefinition(**fsm)
        assert fsm_def.name == "plan_execute_agent"

    def test_fsm_has_all_required_states(self):
        registry = _make_registry()
        fsm = build_plan_execute_fsm(registry)
        expected_states = {
            "plan",
            "execute_step",
            "check_result",
            "replan",
            "synthesize",
        }
        assert set(fsm["states"].keys()) == expected_states

    def test_fsm_has_exactly_five_states(self):
        registry = _make_registry()
        fsm = build_plan_execute_fsm(registry)
        assert len(fsm["states"]) == 5

    def test_plan_transitions_to_execute_step(self):
        registry = _make_registry()
        fsm = build_plan_execute_fsm(registry)
        targets = {t["target_state"] for t in fsm["states"]["plan"]["transitions"]}
        assert targets == {"execute_step"}

    def test_execute_step_transitions_to_check_result(self):
        registry = _make_registry()
        fsm = build_plan_execute_fsm(registry)
        targets = {
            t["target_state"] for t in fsm["states"]["execute_step"]["transitions"]
        }
        assert targets == {"check_result"}

    def test_check_result_transitions(self):
        """check_result should transition to synthesize, replan, or execute_step."""
        registry = _make_registry()
        fsm = build_plan_execute_fsm(registry)
        targets = {
            t["target_state"] for t in fsm["states"]["check_result"]["transitions"]
        }
        assert targets == {"synthesize", "replan", "execute_step"}

    def test_replan_transitions_to_execute_step(self):
        registry = _make_registry()
        fsm = build_plan_execute_fsm(registry)
        targets = {t["target_state"] for t in fsm["states"]["replan"]["transitions"]}
        assert targets == {"execute_step"}

    def test_synthesize_is_terminal(self):
        registry = _make_registry()
        fsm = build_plan_execute_fsm(registry)
        assert fsm["states"]["synthesize"]["transitions"] == []

    def test_states_extract_typed_fields_only(self):
        """Intermediate states extract typed per-field values and no bulk
        (step 18, PAT-02); check_result extracts nothing (the checker decides
        step_failed from the tool status, D-032)."""
        registry = _make_registry()
        fsm = build_plan_execute_fsm(registry)
        states = fsm["states"]

        def fields(state: str) -> dict[str, str]:
            return {
                f["field_name"]: f["field_type"]
                for f in states[state].get("field_extractions", [])
            }

        for name in ("plan", "execute_step", "check_result", "replan"):
            assert states[name]["extraction_instructions"] == ""
        assert fields("plan") == {"plan_steps": "list"}
        assert fields("replan") == {"plan_steps": "list"}
        assert fields("execute_step") == {
            "tool_name": "str",
            "tool_input": "dict",
            "step_result": "str",
        }
        assert fields("check_result") == {}
        assert "extraction_instructions" not in states["synthesize"]

    def test_tool_less_step_requires_its_result(self):
        fsm = build_plan_execute_fsm()
        (step,) = fsm["states"]["execute_step"]["field_extractions"]
        assert (step["field_name"], step["required"]) == ("step_result", True)

    def test_only_synthesize_has_response_instructions(self):
        """Intermediate states skip Pass 2; only the final state speaks."""
        registry = _make_registry()
        fsm = build_plan_execute_fsm(registry)
        speaking = {
            name
            for name, state in fsm["states"].items()
            if state["response_instructions"]
        }
        assert speaking == {"synthesize"}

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

    def test_check_result_has_all_steps_complete_condition(self):
        """Transition to synthesize should check all_steps_complete."""
        registry = _make_registry()
        fsm = build_plan_execute_fsm(registry)
        transitions = fsm["states"]["check_result"]["transitions"]
        synthesize_trans = [t for t in transitions if t["target_state"] == "synthesize"]
        assert len(synthesize_trans) == 1
        conditions = synthesize_trans[0].get("conditions", [])
        assert any("all_steps_complete" in str(c.get("logic", {})) for c in conditions)


# ---------------------------------------------------------------------------
# PlanStep model
# ---------------------------------------------------------------------------


class TestPlanStepModel:
    """Tests for PlanStep Pydantic model."""

    def test_basic_creation(self):
        step = PlanStep(step_id=1, description="Search for population data")
        assert step.step_id == 1
        assert step.description == "Search for population data"

    def test_status_defaults_to_pending(self):
        step = PlanStep(step_id=1, description="Step 1")
        assert step.status == "pending"

    def test_result_defaults_to_empty(self):
        step = PlanStep(step_id=1, description="Step 1")
        assert step.result == ""

    def test_dependencies_default_to_empty(self):
        step = PlanStep(step_id=1, description="Step 1")
        assert step.dependencies == []

    def test_with_dependencies(self):
        step = PlanStep(step_id=3, description="Step 3", dependencies=[1, 2])
        assert step.dependencies == [1, 2]

    def test_with_custom_status(self):
        step = PlanStep(step_id=1, description="Step 1", status="completed")
        assert step.status == "completed"

    def test_with_result(self):
        step = PlanStep(
            step_id=1,
            description="Search",
            result="Found: Paris population is 2M",
        )
        assert "Paris" in step.result

    def test_serialization(self):
        step = PlanStep(step_id=1, description="Step 1", dependencies=[2])
        data = step.model_dump()
        assert data["step_id"] == 1
        assert data["description"] == "Step 1"
        assert data["status"] == "pending"
        assert data["dependencies"] == [2]


# ---------------------------------------------------------------------------
# Plan-Execute constants
# ---------------------------------------------------------------------------


class TestPlanExecuteConstants:
    """Tests for Plan-Execute specific constants."""

    def test_plan_execute_states_exist(self):
        assert PlanExecuteStates.PLAN == "plan"
        assert PlanExecuteStates.EXECUTE_STEP == "execute_step"
        assert PlanExecuteStates.CHECK_RESULT == "check_result"
        assert PlanExecuteStates.REPLAN == "replan"
        assert PlanExecuteStates.SYNTHESIZE == "synthesize"

    def test_plan_execute_context_keys_exist(self):
        assert hasattr(ContextKeys, "PLAN_STEPS")
        assert hasattr(ContextKeys, "CURRENT_STEP_INDEX")
        assert hasattr(ContextKeys, "STEP_RESULTS")
        assert hasattr(ContextKeys, "ALL_STEPS_COMPLETE")
        assert hasattr(ContextKeys, "STEP_FAILED")

    def test_plan_execute_context_key_values(self):
        assert ContextKeys.PLAN_STEPS == "plan_steps"
        assert ContextKeys.CURRENT_STEP_INDEX == "current_step_index"
        assert ContextKeys.STEP_RESULTS == "step_results"
        assert ContextKeys.ALL_STEPS_COMPLETE == "all_steps_complete"
        assert ContextKeys.STEP_FAILED == "step_failed"

    def test_plan_execute_defaults(self):
        assert Defaults.MAX_PLAN_STEPS == 10
        assert Defaults.MAX_REPLANS == 2

    def test_plan_execute_handler_names(self):
        assert HandlerNames.PLAN_STEP_EXECUTOR == "PlanStepExecutor"
        assert HandlerNames.PLAN_STEP_CHECKER == "PlanStepChecker"

    def test_states_match_fsm_state_names(self):
        """Constants should match the actual FSM state names."""
        registry = _make_registry()
        fsm = build_plan_execute_fsm(registry)
        state_names = set(fsm["states"].keys())

        constant_values = {
            PlanExecuteStates.PLAN,
            PlanExecuteStates.EXECUTE_STEP,
            PlanExecuteStates.CHECK_RESULT,
            PlanExecuteStates.REPLAN,
            PlanExecuteStates.SYNTHESIZE,
        }
        assert state_names == constant_values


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
        agent = PlanExecuteAgent(
            tools=_make_registry(),
            config=AgentConfig(max_iterations=12, timeout_seconds=30.0),
            llm_interface=llm,
        )
        result = agent.run("Find the capital of France")

        # RED on the seeded `plan_steps: []`: the skip-if-set filter treats
        # the empty list as set, so no extraction is ever asked.
        assert "plan_steps" in llm.asked
        assert result.final_context["plan_steps"] == _PlanScriptedLLM.PLAN
        # the executor walked the extracted plan, it did not finish at once
        assert result.final_context["current_step_index"] == len(_PlanScriptedLLM.PLAN)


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
        agent = PlanExecuteAgent(
            tools=_make_registry(),
            config=AgentConfig(max_iterations=6, timeout_seconds=30.0),
            llm_interface=llm,
        )
        result = agent.run("Find the capital of France")
        assert result.success is False
        # HEAD (no seed): 36 asks then BudgetExhaustedError; measured with the
        # seed and the empty-as-unset filter: exactly 1 ask
        assert llm.asked.count("plan_steps") == 1

    def test_a_scripted_plan_is_still_extracted_and_walked(self):
        """GUARD: the empty seed must not hide a plan the model can produce."""
        llm = _PlanScriptedLLM()
        agent = PlanExecuteAgent(
            tools=_make_registry(),
            config=AgentConfig(max_iterations=12, timeout_seconds=30.0),
            llm_interface=llm,
        )
        result = agent.run("Find the capital of France")
        assert result.final_context["plan_steps"] == _PlanScriptedLLM.PLAN


# ---------------------------------------------------------------------------
# Step 18 (PAT-01/02): handler units
# ---------------------------------------------------------------------------


class TestPlanHandlers:
    def _checker(self, **kwargs):
        return result_checker(PlanExecuteAgent(**kwargs))

    def test_string_plan_is_one_step_for_the_checker(self):
        updates = self._checker()(
            {ContextKeys.PLAN_STEPS: "look it up", ContextKeys.CURRENT_STEP_INDEX: 0}
        )
        assert updates[ContextKeys.CURRENT_STEP_INDEX] == 1
        assert updates[ContextKeys.ALL_STEPS_COMPLETE] is True

    def test_tracker_turns_a_string_plan_into_one_step(self):
        track = make_step_tracker()
        updates = track({ContextKeys.PLAN_STEPS: "look it up"})
        assert updates[ContextKeys.PLAN_STEPS] == ["look it up"]
        assert updates[ContextKeys.CURRENT_STEP_DESCRIPTION] == "Step 1/1: look it up"

    def test_tracker_drops_a_non_list_plan(self):
        track = make_step_tracker()
        assert track({ContextKeys.PLAN_STEPS: {"a": 1}}) == {ContextKeys.PLAN_STEPS: []}

    def test_tracker_caps_the_plan_with_a_warning(self):
        from unittest.mock import patch

        track = make_step_tracker()
        plan = [f"step {i}" for i in range(Defaults.MAX_PLAN_STEPS + 5)]
        with patch("fsm_llm.agents.handlers.plan_execute.logger") as log:
            updates = track({ContextKeys.PLAN_STEPS: plan})
        assert updates[ContextKeys.PLAN_STEPS] == plan[: Defaults.MAX_PLAN_STEPS]
        assert any("capped" in str(c) for c in log.warning.call_args_list)

    def test_failed_tool_sets_step_failed_and_keeps_the_index(self):
        updates = self._checker()(
            {
                ContextKeys.PLAN_STEPS: ["a", "b"],
                ContextKeys.CURRENT_STEP_INDEX: 0,
                ContextKeys.TOOL_STATUS: "failed",
                ContextKeys.TOOL_RESULT: "[TOOL FAILED] Error: offline",
            }
        )
        assert updates[ContextKeys.STEP_FAILED] is True
        assert ContextKeys.CURRENT_STEP_INDEX not in updates
        assert ContextKeys.ALL_STEPS_COMPLETE not in updates
        assert updates[ContextKeys.STEP_RESULTS] == [
            {
                "step_index": 0,
                "result": "[TOOL FAILED] Error: offline",
                "success": False,
            }
        ]

    def test_failure_past_the_replan_cap_synthesizes(self):
        updates = self._checker(max_replans=1)(
            {
                ContextKeys.PLAN_STEPS: ["a", "b"],
                ContextKeys.TOOL_STATUS: "failed",
                "_replan_count": 1,
            }
        )
        assert updates[ContextKeys.ALL_STEPS_COMPLETE] is True

    def test_zero_max_replans_never_replans(self):
        updates = self._checker(max_replans=0)(
            {ContextKeys.PLAN_STEPS: ["a"], ContextKeys.TOOL_STATUS: "failed"}
        )
        assert updates[ContextKeys.ALL_STEPS_COMPLETE] is True

    def test_replan_reopens_the_plan_and_stashes_the_old_one(self):
        handle = make_replan_handler()
        updates = handle(
            {
                ContextKeys.PLAN_STEPS: ["a", "b"],
                ContextKeys.CURRENT_STEP_INDEX: 1,
                "_replan_count": 0,
            }
        )
        assert updates == {
            "_replan_count": 1,
            ContextKeys.PREVIOUS_PLAN_STEPS: ["a", "b"],
            ContextKeys.PLAN_STEPS: [],
            ContextKeys.CURRENT_STEP_INDEX: 0,
            ContextKeys.STEP_FAILED: False,
        }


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

    @pytest.mark.parametrize("n_steps", [4, 5, 8])
    def test_normal_plan_runs_every_tool_and_succeeds(self, n_steps):
        ran: list[int] = []
        agent = PlanExecuteAgent(
            tools=_work_registry(ran),
            config=AgentConfig(timeout_seconds=30.0),
            llm_interface=_StepPlanLLM(n_steps),
        )
        assert agent.config.max_iterations == Defaults.MAX_ITERATIONS == 10

        result = agent.run("Do the work")

        assert ran == list(range(1, n_steps + 1))
        entries = result.final_context[ContextKeys.STEP_RESULTS]
        assert [e["success"] for e in entries] == [True] * n_steps
        assert result.final_context[ContextKeys.MAX_ITERATIONS_REACHED] is False
        assert result.success is True
        assert result.stop_reason == "evidence"
        # no limiter counts here: the trace reports core's loop turns
        assert result.trace.total_iterations >= 2 * n_steps


class TestPlanExecuteReplanCap:
    """F-AR-02: a failed step past ``max_replans`` cuts the plan short; the
    run did not reach its goal, whatever an earlier step achieved."""

    def test_replan_cap_ends_as_a_failed_run_with_no_result(self):
        ran: list[int] = []
        agent = PlanExecuteAgent(
            tools=_work_registry(ran),
            config=AgentConfig(timeout_seconds=30.0),
            max_replans=0,
            llm_interface=_StepPlanLLM(3, failing=frozenset({2})),
        )

        result = agent.run("Do the work")

        assert ran == [1, 2]  # s3 never ran
        entries = result.final_context[ContextKeys.STEP_RESULTS]
        assert [e["success"] for e in entries] == [True, False]
        assert result.success is False
        assert result.stop_reason == "no_result"

    def test_checker_records_no_result_at_the_cap(self):
        updates = result_checker(PlanExecuteAgent(max_replans=1))(
            {
                ContextKeys.PLAN_STEPS: ["a", "b"],
                ContextKeys.TOOL_STATUS: "failed",
                "_replan_count": 1,
            }
        )
        assert updates[ContextKeys.FORCED_STOP_REASON] == "no_result"

    def test_a_failure_under_the_cap_does_not_record_a_stop(self):
        updates = result_checker(PlanExecuteAgent(max_replans=1))(
            {
                ContextKeys.PLAN_STEPS: ["a", "b"],
                ContextKeys.TOOL_STATUS: "failed",
                "_replan_count": 0,
            }
        )
        assert ContextKeys.FORCED_STOP_REASON not in updates
