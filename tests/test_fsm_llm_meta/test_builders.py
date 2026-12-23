from __future__ import annotations

"""Tests for artifact builders."""

import pytest

from fsm_llm.meta.builders.fsm import _FsmDocument
from fsm_llm.meta.exceptions import BuilderError

# ===================================================================
# _FsmDocument Tests
# ===================================================================


class TestFSMBuilderStates:
    def test_add_state_empty_id_raises(self, fsm_builder: _FsmDocument):
        with pytest.raises(BuilderError, match="empty"):
            fsm_builder.add_state("", "desc", "purpose")


class TestFSMBuilderTransitions:
    def test_add_transition_missing_source_raises(self, fsm_builder: _FsmDocument):
        fsm_builder.add_state("b", "B", "Purpose")
        with pytest.raises(BuilderError, match="not found"):
            fsm_builder.add_transition("a", "b", "desc")

    def test_add_transition_missing_target_raises(self, fsm_builder: _FsmDocument):
        fsm_builder.add_state("a", "A", "Purpose")
        with pytest.raises(BuilderError, match="not found"):
            fsm_builder.add_transition("a", "b", "desc")

    def test_set_initial_state_nonexistent_raises(self, fsm_builder: _FsmDocument):
        with pytest.raises(BuilderError, match="not found"):
            fsm_builder.set_initial_state("nope")


class TestFSMBuilderValidation:
    def test_validate_complete_empty(self, fsm_builder: _FsmDocument):
        errors = fsm_builder.validate_complete()
        assert len(errors) > 0
        assert any("name" in e.lower() for e in errors)

    def test_get_missing_fields_empty(self, fsm_builder: _FsmDocument):
        missing = fsm_builder.get_missing_fields()
        assert "FSM name" in missing
        assert "FSM description" in missing

    def test_get_missing_fields_partial(self, fsm_builder: _FsmDocument):
        fsm_builder.set_overview("Bot", "Desc")
        missing = fsm_builder.get_missing_fields()
        assert "At least one state" in missing


class TestFSMBuilderSummary:
    def test_summary_empty(self, fsm_builder: _FsmDocument):
        summary = fsm_builder.get_summary()
        assert "FSM Builder Status" in summary
        assert "(not set)" in summary
        assert summary.endswith(
            "\nStill missing:\n  - FSM name\n  - FSM description\n  - At least one state"
        )


# ===================================================================
# Tiered Summary Tests
# ===================================================================


class TestCallTimeRefusal:
    def test_call_time_refusal_still_raises(self):
        with pytest.raises(BuilderError) as exc:
            _FsmDocument().add_state("", "d", "p")
        assert exc.value.action == "add_state"


class TestBuilderErrorHierarchy:
    def test_is_both_build_error_and_meta_builder_error(self):
        from fsm_llm import BuildError
        from fsm_llm.meta.exceptions import MetaBuilderError

        err = BuilderError("boom", action="add_state", details={"k": 1})
        assert isinstance(err, BuildError)
        assert isinstance(err, MetaBuilderError)
        assert isinstance(err, ValueError)
        assert err.action == "add_state"
        assert err.details == {"k": 1}
        assert err.errors == ["boom"]
        assert str(err) == "boom"


class TestFSMBuilderReportsAnOrphanOnce:
    """F-XD-12: the builder's own reachability walk no longer repeats the fact
    FSMDefinition already reported (plan 5980fbb7, step 6)."""

    def test_one_orphan_is_one_error(self):
        b = _FsmDocument()
        b.set_overview("Test", "Test FSM")
        b.add_state("start", "Start", "Start")
        b.add_state("mid", "Mid", "Mid")
        b.add_state("orphan", "Orphan", "Orphan")
        b.add_transition("start", "mid", "go")
        b.initial_state = "start"
        errors = [e for e in b.validate_complete() if "orphan" in e.lower()]
        assert len(errors) == 1, errors

    def test_an_orphan_is_still_reported_when_a_field_error_hides_the_model_check(
        self,
    ):
        b = _FsmDocument()
        b.set_overview("Test", "Test FSM")
        b.add_state("start", "Start", "Start")
        b.add_state("mid", "Mid", "Mid")
        b.add_state("orphan", "Orphan", "Orphan")
        b.add_transition("start", "mid", "go")
        b.initial_state = "start"
        b.states["mid"]["description"] = "x" * 5000
        errors = b.validate_complete()
        assert any("orphan" in e.lower() for e in errors), errors


# ===================================================================
# Package layout (plan d454fd62, step 89)
# ===================================================================


class TestSerializationAndProgressEdges:
    """Two edges the step 89 mutation proof found no test for (only a differential saw others)."""


class TestBuilderEdgesOnlyTheDifferentialSaw:
    """Edges of the builders that no earlier test pinned (step 89 mutation proof).

    Each case was a mutant of the split that only a 400-program differential killed.
    """

    def test_a_graph_with_no_terminal_state_is_missing_one(self):
        b = _FsmDocument()
        b.set_overview("Bot", "d")
        b.add_state("a", "d", "p")
        b.add_state("b", "d", "p")
        b.add_transition("a", "b", "x")
        b.add_transition("b", "a", "y")
        assert b.get_missing_fields() == [
            "At least one terminal state (state with no outgoing transitions)"
        ]
        b.add_state("end", "d", "p")
        assert b.get_missing_fields() == []
