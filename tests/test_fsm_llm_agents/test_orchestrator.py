from __future__ import annotations

"""Tests for fsm_llm.agents.orchestrator module."""


from fsm_llm.agents.constants import (
    ContextKeys,
    Defaults,
)
from fsm_llm.agents.definitions import AgentConfig, AgentResult
from fsm_llm.core.codes import Status
from fsm_llm.core.definitions import (
    FSMDefinition,
)
from fsm_llm.tools import ToolRegistry
from tests.pattern_fsms import build_orchestrator_fsm
from tests.pattern_runs import OrchestratorOnAgent
from tests.test_fsm_llm_agents.support import _DecisionLLM, _run_recording_states


def _dummy_tool(params):
    return "result"


def _make_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register_function(_dummy_tool, name="search", description="Search the web")
    return registry


def _dummy_worker(subtask: str) -> AgentResult:
    return AgentResult(answer=f"Solved: {subtask}", status=Status.OK)


class TestOrchestratorCreation:
    """Tests for OrchestratorAgent initialization."""

    def test_create_with_tools(self):
        registry = _make_registry()
        agent = OrchestratorOnAgent(tools=registry)
        assert agent.tools is registry

    def test_create_without_tools(self):
        agent = OrchestratorOnAgent()
        assert agent.tools is None

    def test_create_with_config_override(self):
        config = AgentConfig(max_iterations=20, model="gpt-4")
        agent = OrchestratorOnAgent(config=config)
        assert agent.config.max_iterations == 20
        assert agent.config.model == "gpt-4"

    def test_has_run_method(self):
        agent = OrchestratorOnAgent()
        assert callable(getattr(agent, "run", None))


class TestOrchestratorFSM:
    """Tests for build_orchestrator_fsm function."""

    def test_basic_fsm_structure(self):
        fsm = build_orchestrator_fsm()
        assert fsm["name"] == "orchestrator_agent"
        assert fsm["initial_state"] == "orchestrate"
        assert len(fsm["states"]) == 4

    def test_fsm_has_all_four_states(self):
        fsm = build_orchestrator_fsm()
        expected = {"orchestrate", "delegate", "collect", "synthesize"}
        assert set(fsm["states"].keys()) == expected

    def test_fsm_is_valid_definition(self):
        """The generated FSM should be parseable as an FSMDefinition."""
        fsm = build_orchestrator_fsm()
        fsm_def = FSMDefinition(**fsm)
        assert fsm_def.name == "orchestrator_agent"

    def test_orchestrate_transitions_to_delegate(self):
        fsm = build_orchestrator_fsm()
        targets = {
            t["target_state"] for t in fsm["states"]["orchestrate"]["transitions"]
        }
        assert "delegate" in targets

    def test_delegate_transitions_to_collect(self):
        fsm = build_orchestrator_fsm()
        targets = {t["target_state"] for t in fsm["states"]["delegate"]["transitions"]}
        assert "collect" in targets

    def test_collect_transitions_to_synthesize_and_orchestrate(self):
        fsm = build_orchestrator_fsm()
        targets = {t["target_state"] for t in fsm["states"]["collect"]["transitions"]}
        assert "synthesize" in targets
        assert "orchestrate" in targets

    def test_synthesize_is_terminal(self):
        fsm = build_orchestrator_fsm()
        assert fsm["states"]["synthesize"]["transitions"] == []

    def test_builder_takes_no_task(self):
        import inspect

        # The task never enters definition text (D-002 of plan a555dcfe).
        assert (
            "task_description"
            not in inspect.signature(build_orchestrator_fsm).parameters
        )

    def test_default_task_description(self):
        fsm = build_orchestrator_fsm()
        assert fsm["description"] == "Orchestrator-Workers agent"

    def test_persona_mentions_orchestrator(self):
        fsm = build_orchestrator_fsm()
        assert "orchestrator" in fsm["persona"].lower()

    def test_synthesize_priority_higher_than_orchestrate_loop(self):
        """Lower priority number = higher confidence in TransitionEvaluator.

        The collect state has a conditional synthesize (priority 10) and
        a fallback synthesize (priority 900).  Only the conditional one
        must beat the orchestrate loop (priority 300).
        """
        fsm = build_orchestrator_fsm()
        collect_transitions = fsm["states"]["collect"]["transitions"]
        synth_priority = None
        orch_priority = None
        for t in collect_transitions:
            if t["target_state"] == "synthesize" and t.get("conditions"):
                synth_priority = t["priority"]
            elif t["target_state"] == "orchestrate":
                orch_priority = t["priority"]
        assert synth_priority is not None
        assert orch_priority is not None
        assert synth_priority < orch_priority


class TestOrchestratorConstants:
    """Tests for orchestrator-related constants."""

    def test_context_keys_subtasks(self):
        assert ContextKeys.SUBTASKS == "subtasks"

    def test_context_keys_worker_results(self):
        assert ContextKeys.WORKER_RESULTS == "worker_results"

    def test_context_keys_all_collected(self):
        assert ContextKeys.ALL_COLLECTED == "all_collected"

    def test_defaults_max_workers(self):
        assert Defaults.MAX_WORKERS == 5


class TestAllCollectedTypedExtraction:
    """D-009: ``collect`` declares ``all_collected`` as a typed bool extraction."""

    def test_collect_declares_bool_extraction(self):
        state = build_orchestrator_fsm()["states"]["collect"]
        fields = {f["field_name"]: f for f in state.get("field_extractions", [])}
        assert fields[ContextKeys.ALL_COLLECTED]["field_type"] == "bool"
        FSMDefinition.model_validate(build_orchestrator_fsm())

    def test_second_round_decision_is_extracted(self):
        # Round 1 says more work is needed, round 2 says done: the run must
        # synthesize after the second delegation, not replay round 1's False.
        workers: list[str] = []

        def worker(subtask: str) -> AgentResult:
            workers.append(subtask)
            return AgentResult(answer="w", status=Status.OK)

        llm = _DecisionLLM(ContextKeys.ALL_COLLECTED, [False, True])
        agent = OrchestratorOnAgent(
            worker_factory=worker,
            config=AgentConfig(max_iterations=12),
            llm_interface=llm,
        )
        result, states = _run_recording_states(agent, "task")

        assert len(workers) == 2
        assert states.count("collect") == 2
        assert result.success
