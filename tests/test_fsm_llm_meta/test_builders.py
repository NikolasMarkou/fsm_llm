from __future__ import annotations

"""Tests for artifact builders."""

import pytest

from fsm_llm.meta.builders import FSMArtifactBuilder
from fsm_llm.meta.exceptions import BuilderError

# ===================================================================
# FSMArtifactBuilder Tests
# ===================================================================


class TestFSMBuilderOverview:
    def test_empty_name_warns(self, fsm_builder: FSMArtifactBuilder):
        warnings = fsm_builder.set_overview("", "desc").take_warnings()
        assert any("empty" in w.lower() for w in warnings)


class TestFSMBuilderStates:
    def test_add_state_empty_id_raises(self, fsm_builder: FSMArtifactBuilder):
        with pytest.raises(BuilderError, match="empty"):
            fsm_builder.add_state("", "desc", "purpose")

    def test_remove_nonexistent(self, fsm_builder: FSMArtifactBuilder):
        assert fsm_builder.remove_state("nope") is fsm_builder
        assert fsm_builder.states == {}

    def test_update_nonexistent_raises(self, fsm_builder: FSMArtifactBuilder):
        with pytest.raises(BuilderError, match="not found"):
            fsm_builder.update_state("nope", description="x")

    def test_update_ignores_unknown_fields(self, fsm_builder: FSMArtifactBuilder):
        fsm_builder.add_state("s1", "desc", "purpose")
        warnings = fsm_builder.update_state("s1", unknown_field="value").take_warnings()
        assert any("Ignoring" in w for w in warnings)


class TestFSMBuilderTransitions:
    def test_add_transition_missing_source_raises(
        self, fsm_builder: FSMArtifactBuilder
    ):
        fsm_builder.add_state("b", "B", "Purpose")
        with pytest.raises(BuilderError, match="not found"):
            fsm_builder.add_transition("a", "b", "desc")

    def test_add_transition_missing_target_raises(
        self, fsm_builder: FSMArtifactBuilder
    ):
        fsm_builder.add_state("a", "A", "Purpose")
        with pytest.raises(BuilderError, match="not found"):
            fsm_builder.add_transition("a", "b", "desc")

    def test_remove_nonexistent_transition(self, fsm_builder: FSMArtifactBuilder):
        fsm_builder.add_state("a", "A", "Purpose")
        assert fsm_builder.remove_transition("a", "b") is fsm_builder
        assert fsm_builder.states["a"]["transitions"] == []

    def test_set_initial_state_nonexistent_raises(
        self, fsm_builder: FSMArtifactBuilder
    ):
        with pytest.raises(BuilderError, match="not found"):
            fsm_builder.set_initial_state("nope")


class TestFSMBuilderValidation:
    def test_validate_complete_empty(self, fsm_builder: FSMArtifactBuilder):
        errors = fsm_builder.validate_complete()
        assert len(errors) > 0
        assert any("name" in e.lower() for e in errors)

    def test_get_missing_fields_empty(self, fsm_builder: FSMArtifactBuilder):
        missing = fsm_builder.get_missing_fields()
        assert "FSM name" in missing
        assert "FSM description" in missing

    def test_get_missing_fields_partial(self, fsm_builder: FSMArtifactBuilder):
        fsm_builder.set_overview("Bot", "Desc")
        missing = fsm_builder.get_missing_fields()
        assert "At least one state" in missing


class TestFSMBuilderSummary:
    def test_summary_empty(self, fsm_builder: FSMArtifactBuilder):
        summary = fsm_builder.get_summary()
        assert "FSM Builder Status" in summary
        assert "(not set)" in summary
        assert summary.endswith(
            "\nStill missing:\n  - FSM name\n  - FSM description\n  - At least one state"
        )


# ===================================================================
# Tiered Summary Tests
# ===================================================================


class TestFSMBuilderTieredSummary:
    """Tests for FSMArtifactBuilder tiered summary levels."""

    def test_minimal_empty_builder(self, fsm_builder: FSMArtifactBuilder):
        minimal = fsm_builder.get_summary("minimal")
        assert "none yet" in minimal


# ===================================================================
# Fluent mutators, take_warnings(), strict build()
# ===================================================================


def _complete_fsm() -> FSMArtifactBuilder:
    return (
        FSMArtifactBuilder()
        .set_overview("Bot", "A bot")
        .add_state("a", "A", "Start")
        .add_state("b", "B", "End")
        .add_transition("a", "b", "go")
    )


class TestFluentMutators:
    def test_take_warnings_without_mutation_is_empty(self):
        assert FSMArtifactBuilder().take_warnings() == []

    def test_call_time_refusal_still_raises(self):
        with pytest.raises(BuilderError) as exc:
            FSMArtifactBuilder().add_state("", "d", "p")
        assert exc.value.action == "add_state"


class TestStrictBuild:
    def test_incomplete_raises_build_error(self):
        from fsm_llm import BuildError

        builder = FSMArtifactBuilder()
        expected = builder.validate_complete()
        assert expected
        with pytest.raises(BuildError) as exc:
            builder.build()
        assert exc.value.errors == expected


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
        b = FSMArtifactBuilder()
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
        b = FSMArtifactBuilder()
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


class TestMetaBuildersPackageLayout:
    """``meta/builders`` is a package: one builder class and the document profiles."""

    def test_a_log_record_is_named_after_its_module(self):
        from loguru import logger

        names: list[str] = []
        logger.enable("fsm_llm")
        sink = logger.add(lambda m: names.append(m.record["name"]), level="DEBUG")
        try:
            b = FSMArtifactBuilder()
            b.add_state("a", "d", "p")
            b.add_state("b", "d", "p")
            b.add_transition("a", "b", "go")
            b.remove_state("b")
        finally:
            logger.remove(sink)
            logger.disable("fsm_llm")
        assert names == ["fsm_llm.meta.builders.fsm"] * 4


class TestSerializationAndProgressEdges:
    """Two edges the step 89 mutation proof found no test for (only a differential saw others)."""


class TestBuilderEdgesOnlyTheDifferentialSaw:
    """Edges of the builders that no earlier test pinned (step 89 mutation proof).

    Each case was a mutant of the split that only a 400-program differential killed.
    """

    def test_a_graph_with_no_terminal_state_is_missing_one(self):
        b = FSMArtifactBuilder().set_overview("Bot", "d")
        b.add_state("a", "d", "p").add_state("b", "d", "p")
        b.add_transition("a", "b", "x").add_transition("b", "a", "y")
        assert b.get_missing_fields() == [
            "At least one terminal state (state with no outgoing transitions)"
        ]
        b.add_state("end", "d", "p")
        assert b.get_missing_fields() == []
