from __future__ import annotations

"""Tests for meta-agent builder tools."""

import sys
import threading

import pytest

from fsm_llm.agents.definitions import ArtifactType
from fsm_llm.agents.meta_builders import (
    AgentArtifactBuilder,
    FSMArtifactBuilder,
    WorkflowArtifactBuilder,
)
from fsm_llm.agents.meta_tools import (
    create_agent_tools,
    create_builder_tools,
    create_fsm_tools,
    create_workflow_tools,
)
from tests.test_fsm_llm_meta.conftest import new_agent_builder, new_workflow_builder


class TestFSMTools:
    def test_creates_registry(self, fsm_builder: FSMArtifactBuilder):
        registry = create_fsm_tools(fsm_builder)
        names = [t.name for t in registry.list_tools()]
        assert "set_overview" in names
        assert "add_state" in names
        assert "add_transition" in names
        assert "remove_state" in names
        assert "remove_transition" in names
        assert "set_initial_state" in names
        assert "validate" in names
        assert "get_summary" in names

    def test_set_overview(self, fsm_builder: FSMArtifactBuilder):
        registry = create_fsm_tools(fsm_builder)
        result = registry.execute(
            _make_call("set_overview", name="Bot", description="A bot", persona="Nice")
        )
        assert result.success
        assert fsm_builder.name == "Bot"
        assert fsm_builder.description == "A bot"
        assert fsm_builder.persona == "Nice"

    def test_add_state(self, fsm_builder: FSMArtifactBuilder):
        registry = create_fsm_tools(fsm_builder)
        result = registry.execute(
            _make_call("add_state", state_id="s1", description="S1", purpose="P1")
        )
        assert result.success
        assert "s1" in fsm_builder.states
        assert fsm_builder.initial_state == "s1"  # Auto-set

    def test_add_multiple_states(self, fsm_builder: FSMArtifactBuilder):
        registry = create_fsm_tools(fsm_builder)
        for sid in ["a", "b", "c"]:
            result = registry.execute(
                _make_call(
                    "add_state",
                    state_id=sid,
                    description=f"State {sid}",
                    purpose=f"P-{sid}",
                )
            )
            assert result.success
        assert len(fsm_builder.states) == 3
        assert fsm_builder.initial_state == "a"

    def test_add_transition(self, fsm_builder: FSMArtifactBuilder):
        registry = create_fsm_tools(fsm_builder)
        registry.execute(
            _make_call("add_state", state_id="a", description="A", purpose="PA")
        )
        registry.execute(
            _make_call("add_state", state_id="b", description="B", purpose="PB")
        )
        result = registry.execute(
            _make_call(
                "add_transition", from_state="a", target_state="b", description="A to B"
            )
        )
        assert result.success
        assert len(fsm_builder.states["a"]["transitions"]) == 1

    def test_add_transition_missing_state_returns_error(
        self, fsm_builder: FSMArtifactBuilder
    ):
        registry = create_fsm_tools(fsm_builder)
        result = registry.execute(
            _make_call(
                "add_transition", from_state="x", target_state="y", description="bad"
            )
        )
        assert result.success  # Tool doesn't crash
        assert "Error" in result.result

    def test_remove_state(self, fsm_builder: FSMArtifactBuilder):
        registry = create_fsm_tools(fsm_builder)
        registry.execute(
            _make_call("add_state", state_id="s1", description="S", purpose="P")
        )
        result = registry.execute(_make_call("remove_state", state_id="s1"))
        assert result.success
        assert "s1" not in fsm_builder.states

    def test_validate_empty_returns_errors(self, fsm_builder: FSMArtifactBuilder):
        registry = create_fsm_tools(fsm_builder)
        result = registry.execute(_make_call("validate"))
        assert result.success
        assert "ERRORS" in result.result

    def test_validate_complete_returns_valid(
        self, populated_fsm_builder: FSMArtifactBuilder
    ):
        registry = create_fsm_tools(populated_fsm_builder)
        result = registry.execute(_make_call("validate"))
        assert result.success
        assert "ERRORS" not in result.result

    def test_get_summary(self, populated_fsm_builder: FSMArtifactBuilder):
        registry = create_fsm_tools(populated_fsm_builder)
        result = registry.execute(_make_call("get_summary"))
        assert result.success
        assert "GreetingBot" in result.result

    def test_update_state(self, fsm_builder: FSMArtifactBuilder):
        registry = create_fsm_tools(fsm_builder)
        registry.execute(
            _make_call("add_state", state_id="s1", description="Old", purpose="P")
        )
        result = registry.execute(
            _make_call("update_state", state_id="s1", description="New")
        )
        assert result.success
        assert fsm_builder.states["s1"]["description"] == "New"

    def test_set_initial_state(self, fsm_builder: FSMArtifactBuilder):
        registry = create_fsm_tools(fsm_builder)
        registry.execute(
            _make_call("add_state", state_id="a", description="A", purpose="PA")
        )
        registry.execute(
            _make_call("add_state", state_id="b", description="B", purpose="PB")
        )
        result = registry.execute(_make_call("set_initial_state", state_id="b"))
        assert result.success
        assert fsm_builder.initial_state == "b"


class TestWorkflowTools:
    def test_creates_registry(self, workflow_builder: WorkflowArtifactBuilder):
        registry = create_workflow_tools(workflow_builder)
        names = [t.name for t in registry.list_tools()]
        assert "set_overview" in names
        assert "add_step" in names
        assert "remove_step" in names
        assert "validate" in names

    def test_set_overview(self, workflow_builder: WorkflowArtifactBuilder):
        registry = create_workflow_tools(workflow_builder)
        result = registry.execute(
            _make_call("set_overview", name="Flow", description="A flow")
        )
        assert result.success
        assert workflow_builder.name == "Flow"

    def test_add_step(self, workflow_builder: WorkflowArtifactBuilder):
        registry = create_workflow_tools(workflow_builder)
        result = registry.execute(
            _make_call("add_step", step_id="start", run="reasoning.analytical")
        )
        assert result.success
        assert workflow_builder.steps == [
            {"id": "start", "run": "reasoning.analytical", "reads": ["input"]}
        ]

    def test_a_step_that_reads_nothing_known_is_an_error_reply(
        self, workflow_builder: WorkflowArtifactBuilder
    ):
        registry = create_workflow_tools(workflow_builder)
        result = registry.execute(
            _make_call("add_step", step_id="a", run="reasoning.analytical", reads="b")
        )
        assert result.success and result.result.startswith("Error:")
        assert workflow_builder.steps == []


class TestAgentTools:
    def test_creates_registry(self, agent_builder: AgentArtifactBuilder):
        registry = create_agent_tools(agent_builder)
        names = [t.name for t in registry.list_tools()]
        assert "set_overview" in names
        assert "set_base" in names
        assert "set_task" in names
        assert "validate" in names

    def test_set_overview(self, agent_builder: AgentArtifactBuilder):
        registry = create_agent_tools(agent_builder)
        result = registry.execute(
            _make_call("set_overview", name="MyAgent", description="An agent")
        )
        assert result.success
        assert agent_builder.name == "MyAgent"

    def test_set_base(self, agent_builder: AgentArtifactBuilder):
        registry = create_agent_tools(agent_builder)
        result = registry.execute(_make_call("set_base", extends="plan_execute"))
        assert result.success
        assert agent_builder.extends == "plan_execute"

    def test_set_base_invalid_returns_error(self, agent_builder: AgentArtifactBuilder):
        registry = create_agent_tools(agent_builder)
        result = registry.execute(_make_call("set_base", extends="invalid"))
        assert result.success
        assert "Error" in result.result

    def test_set_task(self, agent_builder: AgentArtifactBuilder):
        registry = create_agent_tools(agent_builder)
        result = registry.execute(
            _make_call("set_task", task_template="Do {{request}}")
        )
        assert result.success
        assert agent_builder.task_template == "Do {{request}}"

    def test_set_option_reads_a_json_value_and_remove_option_drops_it(
        self, agent_builder: AgentArtifactBuilder
    ):
        registry = create_agent_tools(agent_builder)
        registry.execute(_make_call("set_option", name="max_replans", value="2"))
        registry.execute(_make_call("set_option", name="style", value="plain words"))
        assert agent_builder.options == {"max_replans": 2, "style": "plain words"}
        result = registry.execute(_make_call("remove_option", name="max_replans"))
        assert result.success
        assert agent_builder.options == {"style": "plain words"}


class TestCreateBuilderTools:
    def test_dispatch_fsm(self, fsm_builder: FSMArtifactBuilder):
        registry = create_builder_tools(fsm_builder, ArtifactType.FSM)
        assert any(t.name == "add_state" for t in registry.list_tools())

    def test_dispatch_workflow(self, workflow_builder: WorkflowArtifactBuilder):
        registry = create_builder_tools(workflow_builder, ArtifactType.WORKFLOW)
        assert any(t.name == "add_step" for t in registry.list_tools())

    def test_dispatch_agent(self, agent_builder: AgentArtifactBuilder):
        registry = create_builder_tools(agent_builder, ArtifactType.AGENT)
        assert any(t.name == "set_base" for t in registry.list_tools())

    def test_type_mismatch_raises(self, fsm_builder: FSMArtifactBuilder):
        with pytest.raises(TypeError):
            create_builder_tools(fsm_builder, ArtifactType.WORKFLOW)


class TestToolReplyText:
    """Golden reply text of every meta tool (byte-identical to base 0f03810).

    Each script runs on a fresh builder, so a later reply depends on the
    earlier calls (overwrite warnings, auto-set initial state, removals).
    """

    def test_fsm_tool_replies(self) -> None:
        reg = create_fsm_tools(FSMArtifactBuilder())
        script = [
            (
                "add_transition",
                {"from_state": "a", "target_state": "b", "description": "early"},
                "Error: Source state 'a' not found",
            ),
            (
                "update_state",
                {"state_id": "a", "description": "x"},
                "Error: State 'a' not found",
            ),
            ("set_initial_state", {"state_id": "a"}, "Error: State 'a' not found"),
            (
                "validate",
                {},
                "ERRORS: FSM name is required; FSM description is required; At least one state is required; Initial state is required",
            ),
            (
                "get_summary",
                {},
                "=== FSM Builder Status ===\nName: (not set)\nDescription: (not set)\nInitial state: (not set)\nStates (0):\n\nStill missing:\n  - FSM name\n  - FSM description\n  - At least one state",
            ),
            (
                "set_overview",
                {"name": "Bot", "description": "A bot", "persona": "Nice"},
                "Overview set: name='Bot'",
            ),
            (
                "set_overview",
                {"name": "Bot2", "description": "B"},
                "Overview set: name='Bot2'",
            ),
            (
                "add_state",
                {"state_id": "a", "description": "A", "purpose": "PA"},
                "Added state 'a' (warnings: Auto-set initial state to 'a' (first state added))",
            ),
            (
                "add_state",
                {
                    "state_id": "a",
                    "description": "A again",
                    "purpose": "PA2",
                    "extraction_instructions": "e",
                    "response_instructions": "r",
                },
                "Added state 'a' (warnings: State 'a' already exists; overwriting)",
            ),
            (
                "add_state",
                {"state_id": "b", "description": "B", "purpose": "PB"},
                "Added state 'b'",
            ),
            (
                "add_state",
                {"state_id": "", "description": "B", "purpose": "PB"},
                "Error: State ID cannot be empty",
            ),
            (
                "update_state",
                {"state_id": "a", "description": "A upd", "purpose": "P upd"},
                "Updated state 'a'",
            ),
            (
                "update_state",
                {"state_id": "zz", "description": "no"},
                "Error: State 'zz' not found",
            ),
            (
                "add_transition",
                {"from_state": "a", "target_state": "b", "description": "A to B"},
                "Added transition 'a' -> 'b'",
            ),
            (
                "add_transition",
                {
                    "from_state": "a",
                    "target_state": "b",
                    "description": "dup",
                    "priority": 5,
                },
                "Added transition 'a' -> 'b'",
            ),
            (
                "add_transition",
                {
                    "from_state": "a",
                    "target_state": "missing",
                    "description": "to missing",
                },
                "Error: Target state 'missing' not found",
            ),
            (
                "add_transition",
                {"from_state": "nope", "target_state": "b", "description": "bad from"},
                "Error: Source state 'nope' not found",
            ),
            (
                "add_transition",
                {
                    "from_state": "a",
                    "target_state": "b",
                    "description": "bad prio",
                    "priority": 5000,
                },
                "Added transition 'a' -> 'b'",
            ),
            (
                "validate",
                {},
                "ERRORS: states -> a -> transitions -> 2 -> priority: Input should be less than or equal to 1000",
            ),
            (
                "get_summary",
                {},
                "=== FSM Builder Status ===\nName: Bot2\nDescription: B\nPersona: Nice\nInitial state: a\nStates (2):\n  - a [INITIAL]: A upd\n    extraction: e...\n    response: r...\n    -> b: A to B\n    -> b: dup\n    -> b: bad prio\n  - b [TERMINAL]: B",
            ),
            ("set_initial_state", {"state_id": "b"}, "Initial state set to 'b'"),
            (
                "set_initial_state",
                {"state_id": "nope"},
                "Error: State 'nope' not found",
            ),
            (
                "remove_transition",
                {"from_state": "a", "target_state": "b"},
                "Removed transition",
            ),
            (
                "remove_transition",
                {"from_state": "a", "target_state": "b"},
                "Transition not found",
            ),
            (
                "remove_transition",
                {"from_state": "nope", "target_state": "b"},
                "Transition not found",
            ),
            ("remove_state", {"state_id": "b"}, "Removed state 'b'"),
            ("remove_state", {"state_id": "b"}, "State 'b' not found"),
            ("validate", {}, "ERRORS: Initial state is required"),
            (
                "get_summary",
                {},
                "=== FSM Builder Status ===\nName: Bot2\nDescription: B\nPersona: Nice\nInitial state: (not set)\nStates (1):\n  - a [TERMINAL]: A upd\n    extraction: e...\n    response: r...\n\nStill missing:\n  - Initial state",
            ),
        ]
        assert _replay(reg, script) == [exp for _, _, exp in script]

    def test_workflow_tool_replies(self) -> None:
        reg = create_workflow_tools(new_workflow_builder())
        script = [
            (
                "validate",
                {},
                "ERRORS: Workflow name is required; At least one step is required",
            ),
            (
                "get_summary",
                {},
                "=== Workflow Builder Status ===\nName: (not set)\nDescription: (not set)\nSteps (0, run in this order):\n\nStill missing:\n  - Workflow name\n  - At least one step",
            ),
            (
                "set_overview",
                {"name": "WF", "description": "d"},
                "Overview set: name='WF'",
            ),
            (
                "add_step",
                {"step_id": "s1", "run": "reasoning.analytical"},
                "Added step 's1' (runs reasoning.analytical, reads input)",
            ),
            (
                "add_step",
                {"step_id": "s1", "run": "reasoning.critical"},
                "Error: Step id 's1' is used twice; give each step its own id",
            ),
            (
                "add_step",
                {"step_id": "s2", "run": "reasoning.critical", "reads": "zzz"},
                "Error: Step 's2' reads 'zzz', which is not 'input' or an earlier step id (s1)",
            ),
            (
                "add_step",
                {"step_id": "s2", "run": "nope", "reads": "s1"},
                "Added step 's2' (runs nope, reads s1)",
            ),
            (
                "validate",
                {},
                "ERRORS: the body uses executables name 'nope': not on the allow-list",
            ),
            ("remove_step", {"step_id": "s2"}, "Removed step 's2'"),
            ("remove_step", {"step_id": "s2"}, "Step 's2' not found"),
            (
                "add_step",
                {"step_id": "s2", "run": "reasoning.critical", "reads": "s1"},
                "Added step 's2' (runs reasoning.critical, reads s1)",
            ),
            ("validate", {}, "Valid: no errors or warnings"),
            (
                "get_summary",
                {},
                "=== Workflow Builder Status ===\nName: WF\nDescription: d\nSteps (2, run in this order):\n  - s1: runs reasoning.analytical, reads input\n  - s2: runs reasoning.critical, reads s1",
            ),
        ]
        assert _replay(reg, script) == [exp for _, _, exp in script]

    def test_agent_tool_replies(self) -> None:
        reg = create_agent_tools(new_agent_builder())
        script = [
            (
                "validate",
                {},
                "ERRORS: Agent name is required; The pattern to extend is required; The task text is required",
            ),
            (
                "get_summary",
                {},
                "=== Agent Builder Status ===\nName: (not set)\nDescription: (not set)\nPattern: (not set)\nOptions: none\nTask text: (not set)\n\nStill missing:\n  - Agent name\n  - Pattern\n  - Task text",
            ),
            (
                "set_overview",
                {"name": "Ag", "description": "An agent"},
                "Overview set: name='Ag'",
            ),
            ("set_base", {"extends": "plan_execute"}, "Pattern set to 'plan_execute'"),
            (
                "set_base",
                {"extends": "bogus"},
                "Error: Unknown pattern 'bogus'. Valid: plan_execute",
            ),
            ("set_task", {"task_template": "Plan: {{request}}"}, "Task text set"),
            (
                "set_option",
                {"name": "max_replans", "value": "1"},
                "Option 'max_replans' set",
            ),
            (
                "set_option",
                {"name": "temperature", "value": "0.2"},
                "Option 'temperature' set",
            ),
            (
                "validate",
                {},
                "ERRORS: body: options give defaults to undeclared options ['temperature']",
            ),
            ("remove_option", {"name": "temperature"}, "Removed option 'temperature'"),
            (
                "remove_option",
                {"name": "temperature"},
                "Option 'temperature' not found",
            ),
            ("validate", {}, "Valid: no errors or warnings"),
            (
                "get_summary",
                {},
                "=== Agent Builder Status ===\nName: Ag\nDescription: An agent\nPattern: plan_execute\nOptions: {'max_replans': 1}\nTask text: Plan: {{request}}",
            ),
        ]
        assert _replay(reg, script) == [exp for _, _, exp in script]

    @pytest.mark.parametrize(
        ("artifact_type", "factory", "tool_names", "validate_reply"),
        [
            (
                ArtifactType.FSM,
                FSMArtifactBuilder,
                [
                    "add_state",
                    "add_transition",
                    "get_summary",
                    "remove_state",
                    "remove_transition",
                    "set_initial_state",
                    "set_overview",
                    "update_state",
                    "validate",
                ],
                "ERRORS: FSM name is required; FSM description is required; At least one state is required; Initial state is required",
            ),
            (
                ArtifactType.WORKFLOW,
                WorkflowArtifactBuilder,
                [
                    "add_step",
                    "get_summary",
                    "remove_step",
                    "set_overview",
                    "validate",
                ],
                "ERRORS: Workflow name is required; At least one step is required",
            ),
            (
                ArtifactType.AGENT,
                AgentArtifactBuilder,
                [
                    "get_summary",
                    "remove_option",
                    "set_base",
                    "set_option",
                    "set_overview",
                    "set_task",
                    "validate",
                ],
                "ERRORS: Agent name is required; The pattern to extend is required; The task text is required",
            ),
        ],
    )
    def test_dispatch_tool_set_and_validate_reply(
        self, artifact_type, factory, tool_names, validate_reply
    ) -> None:
        reg = create_builder_tools(factory(), artifact_type)
        assert sorted(t.name for t in reg.list_tools()) == tool_names
        assert reg.execute(_make_call("validate")).result == validate_reply


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


def _make_call(tool_name: str, **kwargs):
    """Create a ToolCall for testing."""
    from fsm_llm.tools import ToolCall

    return ToolCall(tool_name=tool_name, parameters=kwargs)


def _replay(registry, script) -> list[str]:
    """Run (tool, kwargs, _) steps in order and return each tool's reply text."""
    replies = []
    for tool_name, kwargs, _ in script:
        result = registry.execute(_make_call(tool_name, **kwargs))
        assert result.success, result.error
        replies.append(result.result)
    return replies


class TestToolWarningIsolation:
    """Tool replies carry only their own call's warnings (ParallelReact threads)."""

    def test_concurrent_calls_keep_their_own_warnings(self) -> None:
        builder = FSMArtifactBuilder()
        reg = create_fsm_tools(builder)
        clean = {"name": "Bot", "description": "A bot"}
        noisy = {"name": "", "description": ""}

        def reply(args: dict) -> str:
            return reg.execute(_make_call("set_overview", **args)).result

        expected = {"clean": reply(clean), "noisy": reply(noisy)}
        assert "warnings" not in expected["clean"]
        assert "warnings" in expected["noisy"]

        n_threads, rounds = 8, 400
        barrier = threading.Barrier(n_threads)
        bad: list[tuple[str, str]] = []

        def worker() -> None:
            barrier.wait()
            for _ in range(rounds):
                for kind, args in (("clean", clean), ("noisy", noisy)):
                    got = reply(args)
                    if got != expected[kind]:
                        bad.append((kind, got))

        old = sys.getswitchinterval()
        sys.setswitchinterval(1e-6)
        try:
            threads = [threading.Thread(target=worker) for _ in range(n_threads)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        finally:
            sys.setswitchinterval(old)
        assert not bad, f"{len(bad)} wrong replies, first: {bad[0]}"

    def test_leftover_direct_mutator_warnings_do_not_leak(self) -> None:
        builder = FSMArtifactBuilder()
        builder.add_state("a", description="d", purpose="p")
        builder.add_state("a", description="d", purpose="p")  # overwrite warning
        reg = create_fsm_tools(builder)
        result = reg.execute(
            _make_call("set_overview", name="Bot", description="A bot")
        )
        assert result.result == "Overview set: name='Bot'"
