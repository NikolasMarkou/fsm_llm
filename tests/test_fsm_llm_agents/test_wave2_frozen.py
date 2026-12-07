"""The handler outcomes of the wave-two patterns and presets, frozen before plan 791517ca converts them.

``tests/fixtures/executables/handler_expected_wave2.json`` records what the HANDLER path does for the
presets ``code-review``, ``data-extraction``, ``summarize``, ``verified_react`` and ``auto_memory`` and the
patterns ``maker_checker``, ``debate``, ``evaluator_optimizer`` and ``prompt_chain`` on a scripted model
(``tests/wave2_frozen.py``). This module proves the fixture faithful TODAY: every scenario is run again on
the live handler path and must equal its cell. The graph twins of the later steps (3 to 7) are pinned
against the same cells; the step that converts a family flips the ``handler path`` test of that family to
its graph assertion and keeps the cells untouched. Step 3 of plan 791517ca converted the five presets
(``code-review``, ``data-extraction``, ``summarize``, ``verified_react``, ``auto_memory``): their cells are
held equal by the graph run below, in ``outcome``, ``marks`` and ``extra`` with no listed difference (the
parameters of a tool call are not in a cell), and the writer refuses to run since then
(``_refuse_after_conversion``): the cells of the four pattern families are still handler paths.
Step 4 converted ``maker_checker``: its four cells are held equal by the graph run too. Step 6
converted ``evaluator_optimizer``: its six cells likewise (the evaluator is a tool there). Step 7
converted ``prompt_chain``: its seven cells likewise (a gate is a tool there; ``gate_raises`` included).
"""

from __future__ import annotations

import json

import pytest

from tests import wave2_frozen as w

FAMILIES = {
    "code-review": 3,
    "data-extraction": 3,
    "summarize": 3,
    "verified_react": 3,
    "auto_memory": 3,
    "maker_checker": 4,
    "debate": 5,
    "evaluator_optimizer": 6,
    "prompt_chain": 7,
}


class TestTheFixtureHoldsTheTable:
    def test_every_scenario_has_a_cell_and_every_cell_a_scenario(self):
        assert sorted(w.data()["scenarios"]) == sorted(w.SCENARIOS)

    def test_the_meta_says_what_was_frozen_and_how_many(self):
        meta = w.data()["_meta"]

        assert meta["frozen_at"] == w.FROZEN_AT
        assert meta["scenarios"] == len(w.SCENARIOS)

    @pytest.mark.parametrize("family", FAMILIES)
    def test_each_family_has_at_least_two_scenarios_and_its_converting_step(
        self, family
    ):
        names = [n for n in w.SCENARIOS if n.split("/")[0] == family]

        assert len(names) >= 2
        assert {w.SCENARIOS[n].step for n in names} == {FAMILIES[family]}

    @pytest.mark.parametrize("family", FAMILIES)
    def test_each_family_freezes_more_than_one_ending(self, family):
        """The cells are not vacuous: a family that always ends the same way pins nothing."""
        endings = {
            (c["outcome"]["status"], c["outcome"]["stop_reason"])
            for n, c in w.data()["scenarios"].items()
            if n.split("/")[0] == family
        }

        assert len(endings) >= 2, endings

    def test_no_scenario_raised_while_it_was_frozen(self):
        raised = [
            n for n, c in w.data()["scenarios"].items() if "raised" in c["outcome"]
        ]

        assert raised == []

    def test_a_scenario_that_was_never_frozen_names_the_way_to_extend_it(self):
        with pytest.raises(KeyError, match="cannot be rewritten once a family"):
            w.cell("maker_checker/never_frozen")

    def test_the_file_is_deterministic_json(self):
        text = w.PATH.read_text(encoding="utf-8")

        assert text == (
            json.dumps(json.loads(text), indent=1, sort_keys=True, ensure_ascii=True)
            + "\n"
        )


#: the families converted to graphs so far (step 3: the presets; step 4: maker_checker; step 6:
#: evaluator_optimizer; step 7: prompt_chain) and the ones still on the handler path
CONVERTED = {f for f, step in FAMILIES.items() if step in (3, 4, 6, 7)}
HANDLER_FAMILIES = {f for f in FAMILIES if f not in CONVERTED}


def _names(families: set[str]) -> list[str]:
    return sorted(n for n in w.SCENARIOS if n.split("/")[0] in families)


class TestTheHandlerPathStillDoesWhatTheFixtureSays:
    @pytest.mark.parametrize("name", _names(HANDLER_FAMILIES))
    def test_a_scenario_run_again_equals_its_cell(self, name):
        assert w.run_scenario(name) == w.cell(name)

    @pytest.mark.parametrize("name", _names(HANDLER_FAMILIES))
    def test_a_scenario_runs_the_handler_library_today(self, name):
        """Flipped by the step that converts the family (see the module text): then it asserts graph mode."""
        assert w._on_handler_path(name)

    def test_the_writer_refuses_once_a_family_is_converted(self):
        """The fixture is the handler path: the writer would record a graph twin as if it were the handler."""
        with pytest.raises(SystemExit, match="no longer build a handler-path agent"):
            w._refuse_after_conversion()


class TestTheConvertedFamiliesOnTheGraphEqualTheirCells:
    """Plan 791517ca: the converted families run as graphs and every scenario ends as the handler path did."""

    @pytest.mark.parametrize("name", _names(CONVERTED))
    def test_a_scenario_runs_in_graph_mode(self, name):
        _model, agent, _rec = w._build(name)

        assert agent._graph and not w._on_handler_path(name)

    @pytest.mark.parametrize("name", _names(CONVERTED))
    def test_the_outcome_is_the_cell(self, name):
        got, want = w.run_scenario(name), w.cell(name)

        assert got["outcome"] == want["outcome"]

    @pytest.mark.parametrize("name", _names(CONVERTED))
    def test_the_marks_and_what_the_hosts_objects_hold_are_the_cell(self, name):
        got, want = w.run_scenario(name), w.cell(name)

        assert got["marks"] == want["marks"]
        assert got["extra"] == want["extra"]

    @pytest.mark.parametrize("name", _names(CONVERTED))
    def test_a_marker_the_cell_saw_reaches_the_graphs_requests_too(self, name):
        """A cell whose mark is True only counts when the graph run shows the same text to the model."""
        got = w.run_scenario(name)["marks"]

        assert got == w.cell(name)["marks"]
        if "retry_then_accepted" in name or "recall_all" in name or "periodic" in name:
            assert any(got.values()), name

    def test_every_cell_of_the_converted_families_was_compared(self):
        names = _names(CONVERTED)

        assert len(names) == 42
        assert {n.split("/")[0] for n in names} == CONVERTED


class TestWhatTheCellsPin:
    """A few cells, read as sentences: what each later step has to reproduce."""

    def test_a_pass_that_is_forced_is_a_failed_run_that_still_ships_its_output(self):
        for name, answer in (
            ("maker_checker/cap_forced", "draft-3"),
            ("evaluator_optimizer/cap_forced", "gen-3"),
        ):
            outcome = w.cell(name)["outcome"]
            assert (outcome["status"], outcome["success"]) == ("failed", False)
            assert outcome["stop_reason"] == "forced_pass"
            assert outcome["answer"] == answer

    def test_a_gate_that_fails_stops_the_chain_at_that_step(self):
        outcome = w.cell("prompt_chain/gate_fails_middle")["outcome"]

        assert outcome["stop_reason"] == "gate_failed"
        assert outcome["answer"] == "result-2"

    def test_the_retry_feedback_reaches_the_second_attempt_only_when_it_is_rejected(
        self,
    ):
        accepted = w.cell("verified_react/accepted_first")["marks"]
        retried = w.cell("verified_react/retry_then_accepted")["marks"]

        assert accepted == {"retry-note-1": False}
        assert retried == {"retry-note-1": True}

    def test_a_recall_floor_drops_the_memory_under_it(self):
        everything = w.cell("auto_memory/recall_all")["marks"]
        floor = w.cell("auto_memory/recall_floor")["marks"]

        assert everything == {"second shelf": True, "Beta is unrelated": True}
        assert floor == {"second shelf": True, "Beta is unrelated": False}

    def test_a_memory_run_stores_its_interaction_unless_told_not_to(self):
        stored = {
            n: len(w.cell(n)["extra"]["memory"])
            for n in (
                "auto_memory/recall_all",
                "auto_memory/no_remember",
                "auto_memory/only_on_success_failed",
            )
        }

        assert stored == {
            "auto_memory/recall_all": 3,
            "auto_memory/no_remember": 2,
            "auto_memory/only_on_success_failed": 2,
        }

    def test_a_structured_reply_is_parsed_into_the_schema(self):
        outcome = w.cell("data-extraction/structured")["outcome"]

        assert outcome["structured_output"] == {"answer": "extracted", "score": 3}

    def test_the_evaluator_is_handed_the_whole_context_today(self):
        """The break of D2 (plan 791517ca): the callable gets internal keys now and a named copy later."""
        keys = w.cell("evaluator_optimizer/refine_then_pass")["informational"][
            "evaluator_context_keys"
        ][0]

        assert "_conversation_id" in keys
        assert "task" in keys
