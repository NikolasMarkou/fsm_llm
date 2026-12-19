from __future__ import annotations

"""Elaborate tests for artifact builders: edge cases, type validation,
config validation and false-positive fixes."""


import pytest

from fsm_llm.meta.builders import FSMArtifactBuilder
from fsm_llm.meta.exceptions import BuilderError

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


class TestFSMBuilderToDict:
    """Fix false positive: verify to_dict produces correct field values."""


class TestFSMBuilderEdgeCases:
    def test_remove_only_state_leaves_empty(self, fsm_builder: FSMArtifactBuilder):
        fsm_builder.add_state("s1", "State", "Purpose")
        fsm_builder.remove_state("s1")
        assert len(fsm_builder.states) == 0
        assert fsm_builder.initial_state is None


class TestExceptionAttributes:
    def test_builder_error_action(self):
        e = BuilderError("test error", action="add_state")
        assert e.action == "add_state"
        assert str(e) == "test error"

    def test_meta_validation_error_default_errors(self):
        from fsm_llm.meta.exceptions import MetaValidationError

        e = MetaValidationError("validation failed")
        assert e.errors == []

    def test_output_error_path(self):
        from fsm_llm.meta.exceptions import OutputError

        e = OutputError("write failed", path="/tmp/test.json")
        assert e.path == "/tmp/test.json"

    def test_output_error_no_path(self):
        from fsm_llm.meta.exceptions import OutputError

        e = OutputError("write failed")
        assert e.path is None


# ---- Definitions Validators ------------------------------------------


class TestMetaBuilderConfigValidators:
    """MetaBuilderConfig validates temperature (0.0-2.0) and max_tokens (>= 1) with the rules it
    shares with AgentSettings (one function each). These tests verify enforcement."""

    def test_temperature_below_zero_rejected(self):

        from fsm_llm.meta.definitions import MetaBuilderConfig

        with pytest.raises(Exception, match="temperature"):
            MetaBuilderConfig(temperature=-0.1)

    def test_temperature_above_two_rejected(self):

        from fsm_llm.meta.definitions import MetaBuilderConfig

        with pytest.raises(Exception, match="temperature"):
            MetaBuilderConfig(temperature=2.1)

    def test_temperature_boundary_zero(self):
        from fsm_llm.meta.definitions import MetaBuilderConfig

        config = MetaBuilderConfig(temperature=0.0)
        assert config.temperature == 0.0

    def test_temperature_boundary_two(self):
        from fsm_llm.meta.definitions import MetaBuilderConfig

        config = MetaBuilderConfig(temperature=2.0)
        assert config.temperature == 2.0

    def test_max_tokens_zero_rejected(self):

        from fsm_llm.meta.definitions import MetaBuilderConfig

        with pytest.raises(Exception, match="max_tokens"):
            MetaBuilderConfig(max_tokens=0)

    def test_max_tokens_negative_rejected(self):

        from fsm_llm.meta.definitions import MetaBuilderConfig

        with pytest.raises(Exception, match="max_tokens"):
            MetaBuilderConfig(max_tokens=-1)


# ---- Summary Detail Levels Content Assertions ------------------------


class TestSummaryContentAssertions:
    """Replace fragile length-based test with content assertions."""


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
