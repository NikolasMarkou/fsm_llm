"""
Unit tests for reasoning engine Pydantic models.
"""

import json
from datetime import datetime

import pytest

from fsm_llm.context.filtering import redacting_json_default
from fsm_llm.reasoning.definitions import (
    ReasoningClassificationResult,
    ReasoningTrace,
    TimestampedModel,
)


class TestTimestampedModel:
    """Test base timestamped model."""

    def test_auto_timestamp(self):
        m = TimestampedModel()
        assert isinstance(m.timestamp, datetime)
        assert m.timestamp.tzinfo is not None

    def test_age_seconds(self):
        m = TimestampedModel()
        assert m.age_seconds >= 0
        assert m.age_seconds < 5  # should be near-instant


class TestReasoningTrace:
    """Test ReasoningTrace model."""

    def test_empty_trace(self):
        trace = ReasoningTrace()
        assert trace.total_steps == 0
        assert trace.reasoning_complexity == "simple"
        assert trace.unique_states_visited == []
        assert trace.average_step_time is None

    def test_with_steps(self):
        steps = [
            {"from": "start", "to": "analyze"},
            {"from": "analyze", "to": "synthesize"},
        ]
        trace = ReasoningTrace(steps=steps, reasoning_types_used={"analytical"})
        assert trace.total_steps == 2
        assert set(trace.unique_states_visited) == {"start", "analyze", "synthesize"}

    def test_complexity_levels(self):
        simple = ReasoningTrace(steps=[{"x": 1}] * 3, reasoning_types_used={"a"})
        moderate = ReasoningTrace(steps=[{"x": 1}] * 8, reasoning_types_used={"a", "b"})
        complex_t = ReasoningTrace(
            steps=[{"x": 1}] * 15, reasoning_types_used={"a", "b", "c"}
        )
        highly = ReasoningTrace(
            steps=[{"x": 1}] * 25, reasoning_types_used={"a", "b", "c", "d"}
        )

        assert simple.reasoning_complexity == "simple"
        assert moderate.reasoning_complexity == "moderate"
        assert complex_t.reasoning_complexity == "complex"
        assert highly.reasoning_complexity == "highly_complex"

    def test_reasoning_types_dump_as_sorted_list(self):
        trace = ReasoningTrace(reasoning_types_used={"b", "a"})
        assert trace.model_dump()["reasoning_types_used"] == ["a", "b"]
        assert trace.model_dump(mode="json")["reasoning_types_used"] == ["a", "b"]

    def test_reasoning_types_dump_is_not_redacted_by_json_hook(self):
        dump = ReasoningTrace(reasoning_types_used={"analytical"}).model_dump()
        text = json.dumps(dump, default=redacting_json_default)
        assert "redacted" not in text
        assert json.loads(text)["reasoning_types_used"] == ["analytical"]

    def test_average_step_time(self):
        trace = ReasoningTrace(steps=[{"x": 1}] * 10, execution_time_seconds=5.0)
        assert trace.average_step_time == 0.5

    def test_computed_fields_stripped_from_input(self):
        """Computed fields in input dict should not cause validation errors."""
        trace = ReasoningTrace(
            steps=[],
            total_steps=999,  # should be stripped
            unique_states_visited=["fake"],  # should be stripped
        )
        assert trace.total_steps == 0


class TestReasoningClassificationResult:
    """Test classification result model."""

    def test_basic(self):
        r = ReasoningClassificationResult(
            recommended_type="analytical", justification="systematic analysis needed"
        )
        assert r.has_alternatives is False
        assert "analytical" in r.classification_summary

    def test_alternatives_deduped(self):
        r = ReasoningClassificationResult(
            recommended_type="analytical",
            justification="test",
            alternatives=["creative", "creative", "deductive"],
        )
        assert r.alternatives == ["creative", "deductive"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


_SORTED_TYPES = ["alpha", "beta", "gamma", "mid", "zeta"]
_SET_PROBE = """
import json
from fsm_llm.reasoning.definitions import ReasoningTrace
types = {"alpha", "mid", "beta", "zeta", "gamma"}
trace = ReasoningTrace(reasoning_types_used=types)
print(json.dumps([
    json.loads(trace.model_dump_json())["reasoning_types_used"],
    trace.model_dump()["reasoning_types_used"],
]))
"""


class TestSetFieldsSerializeSortedInJson:
    """F3 (reasoning audit 2.4c): a set field is written to JSON as a sorted list,
    so two processes (two hash seeds) write the same bytes."""

    @pytest.mark.parametrize("seed", ["1", "2", "3"])
    def test_every_hash_seed_gives_the_same_sorted_list(self, seed):
        import os
        import subprocess
        import sys

        env = {**os.environ, "PYTHONHASHSEED": seed}
        done = subprocess.run(
            [sys.executable, "-c", _SET_PROBE],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )

        assert json.loads(done.stdout) == [_SORTED_TYPES] * 2
