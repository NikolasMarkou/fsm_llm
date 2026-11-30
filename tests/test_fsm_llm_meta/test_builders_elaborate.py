from __future__ import annotations

"""Elaborate tests for artifact builders: edge cases, type validation,
config validation, WorkflowArtifactBuilder ClassVar, and false-positive fixes."""

import copy
import pickle

import pytest

from fsm_llm.agents.constants import MetaDefaults
from fsm_llm.agents.exceptions import BuilderError
from fsm_llm.agents.meta_builders import (
    AgentArtifactBuilder,
    FSMArtifactBuilder,
    WorkflowArtifactBuilder,
)
from fsm_llm.agents.meta_tools import create_fsm_tools
from fsm_llm.core.definitions import FSMDefinition
from fsm_llm.core.definitions.schema import SCHEMA_VERSION_DEFAULT

# ---- FSMArtifactBuilder Edge Cases -------------------------------------------


class TestFSMBuilderUpdateStateTypeChecking:
    """Bug fix: update_state should reject non-string values."""

    def test_none_value_warns(self, populated_fsm_builder: FSMArtifactBuilder):
        warnings = populated_fsm_builder.update_state(
            "greeting", description=None
        ).take_warnings()
        assert any("None" in w for w in warnings)
        # Original value should be preserved
        assert populated_fsm_builder.states["greeting"]["description"] != ""

    def test_int_value_converts_with_warning(
        self, populated_fsm_builder: FSMArtifactBuilder
    ):
        warnings = populated_fsm_builder.update_state(
            "greeting", purpose=42
        ).take_warnings()
        assert any("string" in w.lower() for w in warnings)
        assert populated_fsm_builder.states["greeting"]["purpose"] == "42"

    def test_dict_value_converts_with_warning(
        self, populated_fsm_builder: FSMArtifactBuilder
    ):
        warnings = populated_fsm_builder.update_state(
            "greeting", description={"bad": "value"}
        ).take_warnings()
        assert any("string" in w.lower() for w in warnings)


class TestFSMBuilderToDict:
    """Fix false positive: verify to_dict produces correct field values."""

    def test_to_dict_field_values(self, populated_fsm_builder: FSMArtifactBuilder):
        d = populated_fsm_builder.to_dict()
        assert d["name"] == "GreetingBot"
        assert d["description"] == "A simple greeting bot"
        assert d["persona"] == "Friendly assistant"
        assert d["initial_state"] == "greeting"
        assert d["version"] == SCHEMA_VERSION_DEFAULT
        assert set(d["states"].keys()) == {"greeting", "ask_name", "farewell"}

    def test_to_dict_produces_valid_fsm_with_values(
        self, populated_fsm_builder: FSMArtifactBuilder
    ):
        d = populated_fsm_builder.to_dict()
        definition = FSMDefinition(**d)
        assert definition.name == "GreetingBot"
        assert len(definition.states) == 3
        assert definition.initial_state == "greeting"

    def test_to_dict_transitions_preserved(
        self, populated_fsm_builder: FSMArtifactBuilder
    ):
        d = populated_fsm_builder.to_dict()
        greeting_transitions = d["states"]["greeting"]["transitions"]
        assert len(greeting_transitions) == 1
        assert greeting_transitions[0]["target_state"] == "ask_name"


class TestFSMBuilderEdgeCases:
    def test_self_transition(self, fsm_builder: FSMArtifactBuilder):
        fsm_builder.add_state("s1", "State", "Purpose")
        fsm_builder.add_transition("s1", "s1", "Loop")
        assert len(fsm_builder.states["s1"]["transitions"]) == 1

    def test_multiple_transitions_from_same_source(
        self, fsm_builder: FSMArtifactBuilder
    ):
        fsm_builder.add_state("s1", "State 1", "P1")
        fsm_builder.add_state("s2", "State 2", "P2")
        fsm_builder.add_state("s3", "State 3", "P3")
        fsm_builder.add_transition("s1", "s2", "To s2")
        fsm_builder.add_transition("s1", "s3", "To s3")
        assert len(fsm_builder.states["s1"]["transitions"]) == 2

    def test_remove_only_state_leaves_empty(self, fsm_builder: FSMArtifactBuilder):
        fsm_builder.add_state("s1", "State", "Purpose")
        fsm_builder.remove_state("s1")
        assert len(fsm_builder.states) == 0
        assert fsm_builder.initial_state is None

    def test_add_transition_uses_defaults_constant(self):
        b = FSMArtifactBuilder()
        b.add_state("s1", "S1", "P1")
        b.add_state("s2", "S2", "P2")
        b.add_transition("s1", "s2", "Go")
        t = b.states["s1"]["transitions"][0]
        assert t["priority"] == MetaDefaults.DEFAULT_PRIORITY


# ---- Workflow and agent documents: edge cases --------------------------------


class TestWorkflowBuilderEdgeCases:
    def test_a_blank_reads_means_the_input(
        self, workflow_builder: WorkflowArtifactBuilder
    ):
        workflow_builder.add_step("s1", "reasoning.analytical", "  ")
        assert workflow_builder.steps == [
            {"id": "s1", "run": "reasoning.analytical", "reads": ["input"]}
        ]

    def test_the_key_a_step_reads_is_the_engines_own_for_the_step_id(
        self, workflow_builder: WorkflowArtifactBuilder
    ):
        from fsm_llm.core.definitions.executable_workflow import executable_step_keys

        workflow_builder.add_step("first", "reasoning.analytical")
        workflow_builder.add_step("second", "reasoning.critical", "first")
        steps = workflow_builder.to_dict()["body"]["steps"]
        assert steps["second"]["inputs"] == {
            "problem_statement": "executable_first_answer"
        }
        assert "executable_first_answer" in executable_step_keys("first")
        assert steps["first"]["inputs"] == {"problem_statement": "text"}

    def test_the_closing_step_and_the_outputs_are_the_codes(
        self, workflow_builder: WorkflowArtifactBuilder
    ):
        workflow_builder.add_step("a", "reasoning.analytical")
        workflow_builder.add_step("b", "reasoning.critical", "a")
        doc = workflow_builder.to_dict()
        assert doc["body"]["steps"]["b"]["success_step_id"] == "done"
        assert doc["body"]["steps"]["done"]["type"] == "AutoStep"
        assert doc["contract"] == {
            "inputs": ["text"],
            "outputs": ["executable_b_answer"],
        }
        assert doc["requires"] == {
            "tools": "none",
            "executables": ["reasoning.analytical", "reasoning.critical"],
        }

    def test_a_builder_with_no_targets_passes_no_step(self):
        builder = WorkflowArtifactBuilder().set_overview("W", "d")
        builder.add_step("s1", "reasoning.analytical")
        assert any("allow-list" in e for e in builder.validate_complete())

    def test_an_empty_workflow_still_has_a_document(self):
        doc = WorkflowArtifactBuilder().to_dict()
        assert doc["body"]["initial_step_id"] == "done"
        assert doc["contract"]["outputs"] == []


class TestAgentBuilderEdgeCases:
    def test_a_builder_with_no_bases_takes_any_name_and_the_check_refuses_it(self):
        builder = AgentArtifactBuilder().set_overview("A", "d")
        builder.set_base("plan_execute").set_task("go {{request}}")
        assert builder.extends == "plan_execute"
        assert builder.validate_complete()

    def test_an_empty_base_raises(self, agent_builder: AgentArtifactBuilder):
        with pytest.raises(BuilderError, match="Unknown pattern"):
            agent_builder.set_base("  ")

    def test_the_document_has_no_lifecycle_requires_or_model(
        self, agent_builder: AgentArtifactBuilder
    ):
        agent_builder.set_overview("A b", "d").set_base("plan_execute").set_task(
            "{{request}}"
        )
        doc = agent_builder.to_dict()
        assert set(doc) == {
            "schema",
            "kind",
            "id",
            "name",
            "description",
            "contract",
            "body",
        }
        assert doc["id"] == "a_b"

    def test_the_options_are_shown_with_their_defaults(self):
        from fsm_llm.agents.meta_builders.executables import agent_bases
        from tests.test_fsm_llm_meta.conftest import meta_registry

        bases = {t.id: t for t in agent_bases(meta_registry())}
        assert bases["plan_execute"].takes == "max_replans=2"
        assert "debate" not in bases  # its file declares variables a preset cannot fill


class TestExceptionAttributes:
    def test_builder_error_action(self):
        e = BuilderError("test error", action="add_state")
        assert e.action == "add_state"
        assert str(e) == "test error"

    def test_builder_error_no_action(self):
        e = BuilderError("test error")
        assert e.action is None

    def test_meta_validation_error_errors(self):
        from fsm_llm.agents.exceptions import MetaValidationError

        e = MetaValidationError("validation failed", errors=["err1", "err2"])
        assert e.errors == ["err1", "err2"]

    def test_meta_validation_error_default_errors(self):
        from fsm_llm.agents.exceptions import MetaValidationError

        e = MetaValidationError("validation failed")
        assert e.errors == []

    def test_output_error_path(self):
        from fsm_llm.agents.exceptions import OutputError

        e = OutputError("write failed", path="/tmp/test.json")
        assert e.path == "/tmp/test.json"

    def test_output_error_no_path(self):
        from fsm_llm.agents.exceptions import OutputError

        e = OutputError("write failed")
        assert e.path is None

    def test_exception_hierarchy(self):
        from fsm_llm.agents.exceptions import (
            BuilderError,
            MetaBuilderError,
            MetaValidationError,
            OutputError,
        )

        assert issubclass(MetaBuilderError, Exception)
        assert issubclass(BuilderError, MetaBuilderError)
        assert issubclass(MetaValidationError, MetaBuilderError)
        assert issubclass(OutputError, MetaBuilderError)


# ---- Definitions Validators ------------------------------------------


class TestMetaBuilderConfigValidators:
    """MetaBuilderConfig inherits from AgentConfig. AgentConfig now validates
    temperature (0.0-2.0) and max_tokens (>= 1). These tests verify enforcement."""

    def test_temperature_below_zero_rejected(self):
        import pytest

        from fsm_llm.agents.definitions import MetaBuilderConfig

        with pytest.raises(Exception, match="temperature"):
            MetaBuilderConfig(temperature=-0.1)

    def test_temperature_above_two_rejected(self):
        import pytest

        from fsm_llm.agents.definitions import MetaBuilderConfig

        with pytest.raises(Exception, match="temperature"):
            MetaBuilderConfig(temperature=2.1)

    def test_temperature_boundary_zero(self):
        from fsm_llm.agents.definitions import MetaBuilderConfig

        config = MetaBuilderConfig(temperature=0.0)
        assert config.temperature == 0.0

    def test_temperature_boundary_two(self):
        from fsm_llm.agents.definitions import MetaBuilderConfig

        config = MetaBuilderConfig(temperature=2.0)
        assert config.temperature == 2.0

    def test_max_tokens_zero_rejected(self):
        import pytest

        from fsm_llm.agents.definitions import MetaBuilderConfig

        with pytest.raises(Exception, match="max_tokens"):
            MetaBuilderConfig(max_tokens=0)

    def test_max_tokens_negative_rejected(self):
        import pytest

        from fsm_llm.agents.definitions import MetaBuilderConfig

        with pytest.raises(Exception, match="max_tokens"):
            MetaBuilderConfig(max_tokens=-1)

    def test_max_tokens_valid(self):
        from fsm_llm.agents.definitions import MetaBuilderConfig

        config = MetaBuilderConfig(max_tokens=1)
        assert config.max_tokens == 1


# ---- Summary Detail Levels Content Assertions ------------------------


class TestSummaryContentAssertions:
    """Replace fragile length-based test with content assertions."""

    def test_minimal_omits_extraction_instructions(
        self, populated_fsm_builder: FSMArtifactBuilder
    ):
        summary = populated_fsm_builder.get_summary("minimal")
        assert "extraction:" not in summary
        assert "response:" not in summary

    def test_standard_omits_extraction_instructions(
        self, populated_fsm_builder: FSMArtifactBuilder
    ):
        summary = populated_fsm_builder.get_summary("standard")
        assert "extraction:" not in summary

    def test_full_includes_extraction_instructions(
        self, populated_fsm_builder: FSMArtifactBuilder
    ):
        summary = populated_fsm_builder.get_summary("full")
        assert "extraction:" in summary

    def test_minimal_has_state_count(self, populated_fsm_builder: FSMArtifactBuilder):
        summary = populated_fsm_builder.get_summary("minimal")
        assert "States (3)" in summary

    def test_standard_has_transition_targets(
        self, populated_fsm_builder: FSMArtifactBuilder
    ):
        summary = populated_fsm_builder.get_summary("standard")
        assert "-> ask_name" in summary

    def test_full_has_persona(self, populated_fsm_builder: FSMArtifactBuilder):
        summary = populated_fsm_builder.get_summary("full")
        assert "Persona:" in summary
        assert "Friendly assistant" in summary


class _NoSuperFSMBuilder(FSMArtifactBuilder):
    """A subclass that skips ``super().__init__()``."""

    def __init__(self) -> None:
        self.name = None
        self.description = None
        self.persona = None
        self.initial_state = None
        self.states = {}


class TestLazyWarnings:
    """``_warnings`` exists for a builder subclass that skips ``__init__``."""

    def test_subclass_without_super_init_survives(self):
        b = _NoSuperFSMBuilder()
        assert b.take_warnings() == []
        assert _NoSuperFSMBuilder().take_warnings() == []
        b.set_overview("Bot", "A bot")
        b.add_state("a", "desc", "purpose")
        b.update_state("a", description=None)
        assert any("None" in w for w in b.take_warnings())
        registry = create_fsm_tools(b)
        for name in ("validate", "get_summary"):
            out = registry.get(name).execute_fn()
            assert isinstance(out, str)

    def test_instances_do_not_share_warnings(self):
        a, b = FSMArtifactBuilder(), FSMArtifactBuilder()
        a._warnings.append("x")
        assert b.take_warnings() == []

    def test_copy_and_pickle_keep_warnings(self):
        b = FSMArtifactBuilder()
        b._warnings.append("kept")
        assert copy.deepcopy(b).take_warnings() == ["kept"]
        assert pickle.loads(pickle.dumps(b)).take_warnings() == ["kept"]
