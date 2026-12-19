from __future__ import annotations

"""Tests for meta-agent definitions and models."""

import pytest

from fsm_llm.meta.definitions import (
    ArtifactType,
    BuildProgress,
    MetaBuilderConfig,
    MetaBuilderResult,
)


class TestArtifactType:
    def test_invalid_raises(self):
        with pytest.raises(ValueError):
            ArtifactType("invalid")


class TestBuildProgress:
    def test_percentage_empty(self):
        p = BuildProgress()
        assert p.percentage == 0.0


class TestMetaBuilderConfig:
    def test_removed_build_fields_are_rejected(self, subtests):
        """D-012 of plan 944e2692: the three unread build_* fields are removed;
        the config is extra="forbid", so an old caller gets an error naming
        the key (the parent commit accepted them)."""
        for field, value in [
            ("build_temperature", 0.3),
            ("build_max_iterations", 25),
            ("build_timeout_seconds", 120.0),
        ]:
            with subtests.test(field=field, value=value):
                from pydantic import ValidationError

                assert field not in MetaBuilderConfig.model_fields
                with pytest.raises(ValidationError, match=field):
                    MetaBuilderConfig(**{field: value})

    def test_invalid_max_turns(self):
        with pytest.raises(ValueError, match="max_turns must be at least 1"):
            MetaBuilderConfig(max_turns=0)


# The settings of an agent that the meta-builder never reads are refused by name, at their default or
# off it (plan f2de25c6 D-016): the rows are in ``test_standalone_models.py``.


class TestMetaBuilderResult:
    def test_with_errors(self):
        result = MetaBuilderResult(
            artifact_type=ArtifactType.WORKFLOW,
            is_valid=False,
            validation_errors=["Missing name"],
        )
        assert not result.is_valid
        assert len(result.validation_errors) == 1
