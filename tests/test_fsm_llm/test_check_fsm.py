"""check_fsm: the one real check (loader, validator, flow, hollow and silent rules).

Plan 276ef57a step 2. The shapes below are the ones the meta-builder produced live (a pizza
bot whose edges were all unconditional) and the ones the analyses are known for.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any

import pytest

from fsm_llm.core.verify import FSMValidator
from fsm_llm.core.verify.check import CheckFinding, CheckReport, check_fsm

REPO = Path(__file__).resolve().parents[2]


def _state(
    sid: str,
    *,
    keys: tuple[str, ...] = (),
    reply: str | None = "Say something",
    edges: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    state: dict[str, Any] = {
        "id": sid,
        "description": f"{sid} state",
        "purpose": f"{sid} purpose",
        "transitions": edges or [],
    }
    if keys:
        state["required_context_keys"] = list(keys)
        state["extraction_instructions"] = f"Extract {', '.join(keys)}"
    if reply is not None:
        state["response_instructions"] = reply
    return state


def _edge(target: str, *gate_keys: str, priority: int = 100, logic: Any = None):
    edge: dict[str, Any] = {
        "target_state": target,
        "description": f"to {target}",
        "priority": priority,
    }
    if gate_keys or logic:
        edge["conditions"] = [
            {
                "description": "gate",
                "requires_context_keys": list(gate_keys),
                **({"logic": logic} if logic else {}),
            }
        ]
    return edge


def _fsm(*states: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {
        "name": "Bot",
        "description": "A bot",
        "initial_state": states[0]["id"],
        "states": {s["id"]: s for s in states},
        **extra,
    }


_COLOR_IS_RED = {"==": [{"var": "color"}, "red"]}


def _clean() -> dict[str, Any]:
    return _fsm(
        _state("ask", keys=("size",), edges=[_edge("done", "size")]),
        _state("done"),
    )


def _codes(report: CheckReport) -> list[tuple[str, str, str]]:
    return [(f.severity, f.code, f.state) for f in report.findings]


class TestFindings:
    def test_a_valid_gated_fsm_is_clean(self):
        report = check_fsm(_clean())
        assert report.findings == ()
        assert report.is_valid and not report.needs_repair
        assert report.repair_text() == ""

    def test_the_hollow_pizza_shape_is_hollow_and_silent(self):
        # What the builder wrote before step 1: keys collected, every edge unconditional,
        # no closing message.
        pizza = _fsm(
            _state("ask_size", keys=("size",), edges=[_edge("ask_toppings")]),
            _state("ask_toppings", keys=("toppings",), edges=[_edge("confirm")]),
            _state("confirm", reply=None),
        )
        report = check_fsm(pizza)
        assert _codes(report) == [
            ("warning", "hollow-state", "ask_size"),
            ("warning", "hollow-state", "ask_toppings"),
            ("warning", "silent-state", "confirm"),
        ]
        assert report.is_valid  # warnings never make an FSM invalid
        assert report.needs_repair  # and they still trigger repair
        assert report.errors == []
        assert len(report.warnings) == 3

    def test_the_validators_own_hollow_warning_is_not_said_twice(self):
        pizza = _fsm(
            _state("ask", keys=("size",), edges=[_edge("done")]),
            _state("done"),
        )
        assert "no transitions with conditions" in " ".join(
            FSMValidator(pizza).validate().warnings
        )
        report = check_fsm(pizza)
        assert _codes(report) == [("warning", "hollow-state", "ask")]

    def test_a_gate_on_exists_is_a_gate_not_hollow(self):
        # `exists` compiles to requires_context_keys alone (no logic): still a real gate.
        report = check_fsm(_clean())
        assert not [f for f in report.findings if f.code == "hollow-state"]

    def test_a_gate_on_another_key_is_still_a_gate_for_the_hollow_rule(self):
        fsm = _fsm(
            _state("a", keys=("x",), edges=[_edge("b", "x")]),
            _state(
                "b", keys=("y",), edges=[_edge("c", logic={"==": [{"var": "x"}, 1]})]
            ),
            _state("c"),
        )
        assert not [f for f in check_fsm(fsm).findings if f.code == "hollow-state"]

    def test_a_gated_edge_beside_an_unconditional_fallback_is_not_hollow(self):
        # step 10.2, mutant `any -> all` of the hollow rule: the usual shape of a state that
        # waits for its key and falls back on another edge
        fsm = _fsm(
            _state(
                "a",
                keys=("x",),
                edges=[_edge("b", "x", priority=10), _edge("c", priority=900)],
            ),
            _state("b"),
            _state("c"),
        )
        assert not [f for f in check_fsm(fsm).findings if f.code == "hollow-state"]

    def test_a_terminal_state_with_keys_and_no_edges_is_not_hollow(self):
        fsm = _fsm(
            _state("a", keys=("x",), edges=[_edge("b", "x")]),
            _state("b", keys=("note",)),
        )
        assert [f.code for f in check_fsm(fsm).findings if f.state == "b"] == [
            f.code
            for f in check_fsm(fsm).findings
            if f.code != "hollow-state" and f.state == "b"
        ]
        assert "hollow-state" not in {f.code for f in check_fsm(fsm).findings}

    def test_a_blank_response_instructions_is_silent(self):
        fsm = _fsm(
            _state("a", keys=("x",), edges=[_edge("b", "x")], reply="   "),
            _state("b"),
        )
        assert _codes(check_fsm(fsm)) == [("warning", "silent-state", "a")]

    def test_a_state_of_another_kind_is_not_silent(self):
        # a completion state replaces Pass 1 and has no reply text by design
        fsm = _fsm(
            {
                "id": "call",
                "description": "d",
                "purpose": "p",
                "llm": {"response_format_key": "_fmt", "instructions": "Answer"},
                "transitions": [_edge("done", "completion_result")],
            },
            _state("done"),
        )
        report = check_fsm(fsm)
        assert report.is_valid
        assert not [f for f in report.findings if f.code == "silent-state"]

    def test_a_logic_gate_on_an_uncollected_key_is_an_undeclared_read_error(self):
        fsm = _fsm(
            _state("ask", keys=("size",), edges=[_edge("done", logic=_COLOR_IS_RED)]),
            _state("done"),
        )
        report = check_fsm(fsm)
        assert ("error", "undeclared-read", "ask") in _codes(report)
        assert not report.is_valid
        assert any("'color'" in m for m in report.errors)

    def test_a_key_the_edge_requires_is_collected_by_its_state(self):
        # core extracts every key an outgoing condition requires, so naming it is declaring it
        fsm = _fsm(
            _state("ask", keys=("size",), edges=[_edge("done", "color")]),
            _state("done"),
        )
        assert check_fsm(fsm).is_valid

    def test_a_loop_that_cannot_end_is_a_trap_error(self):
        fsm = _fsm(
            _state(
                "a", edges=[_edge("end", "go", priority=20), _edge("b", priority=10)]
            ),
            _state("b", edges=[_edge("c")]),
            _state("c", edges=[_edge("b")]),
            _state("end"),
        )
        report = check_fsm(fsm)
        assert ("error", "trap", "b") in _codes(report)
        assert not report.is_valid

    def test_two_unconditional_edges_at_one_priority_are_a_permanent_tie_error(self):
        fsm = _fsm(
            _state("a", edges=[_edge("b"), _edge("c")]),
            _state("b"),
            _state("c"),
        )
        assert ("error", "permanent-tie", "a") in _codes(check_fsm(fsm))

    def test_an_edge_after_an_unconditional_one_is_a_shadowed_edge_error(self):
        fsm = _fsm(
            _state("a", edges=[_edge("b", priority=10), _edge("c", "k", priority=20)]),
            _state("b"),
            _state("c"),
        )
        assert ("error", "shadowed-edge", "a") in _codes(check_fsm(fsm))

    def test_bulk_extraction_is_a_warning(self):
        state = _state("a", edges=[_edge("b")])
        state["extraction_instructions"] = "Extract anything useful"
        report = check_fsm(_fsm(state, _state("b")))
        assert ("warning", "bulk-extraction", "a") in _codes(report)
        assert report.is_valid

    def test_a_long_path_is_shown_and_never_asked_for_repair(self):
        names = [f"s{i}" for i in range(45)]
        # each state asks something: a chain of bare narration states is a `narration-state`
        # note per state (plan fbd481b2 step 1), which this row is not about
        states = [
            _state(n, reply="What next?", edges=[_edge(names[i + 1])])
            for i, n in enumerate(names[:-1])
        ]
        report = check_fsm(_fsm(*states, _state(names[-1])))
        assert _codes(report) == [("warning", "path-exceeds-budget", "s0")]
        assert report.is_valid
        assert not report.needs_repair
        assert report.repair_text() == ""
        assert len(report.warnings) == 1  # still reported to the user

    def test_inputs_declare_keys_the_driver_provides(self):
        fsm = _fsm(
            _state("ask", edges=[_edge("done", logic={"==": [{"var": "token"}, "t"]})]),
            _state("done"),
        )
        assert ("error", "undeclared-read", "ask") in _codes(check_fsm(fsm))
        assert check_fsm(fsm, inputs=("token",)).is_valid


class TestLoaderAndValidator:
    def test_an_fsm_the_loader_refuses_is_invalid_with_the_validators_lines_only(self):
        broken = _clean()
        broken["states"]["ask"]["id"] = "other"
        report = check_fsm(broken)
        verdict = FSMValidator(broken).validate()
        assert not report.is_valid
        assert (
            report.errors == verdict.errors
        )  # no flow noise on a definition that does not load
        assert {f.code for f in report.findings} <= {"schema", "structure"}

    def test_a_dangling_edge_is_reported_at_the_state_that_holds_it(self):
        # the message names the missing target too, which is no state of the definition
        broken = _clean()
        broken["states"]["ask"]["transitions"].append(_edge("ghost", "size"))
        report = check_fsm(broken)
        dangling = [f for f in report.findings if "non-existent state" in f.message]
        assert dangling
        assert {f.state for f in dangling} == {"ask"}
        assert "[ask]" in report.repair_text() and "[ghost]" not in report.repair_text()

    def test_validator_warnings_are_warnings_with_the_state_they_name(self):
        fsm = _clean()
        fsm["states"]["ask"]["bogus_key"] = 1
        report = check_fsm(fsm)
        assert report.is_valid
        assert [f.code for f in report.findings] == ["validator-warning"]

    def test_hostile_shapes_are_an_error_never_a_raise(self, subtests):
        for data in [None, [], "x", 3, [1], {}, {"states": 3}, {"states": {"a": 5}}]:
            with subtests.test(data=data):
                report = check_fsm(data)
                assert not report.is_valid
                assert report.errors
                assert isinstance(report.repair_text(), str)
                json.dumps(report.as_dict())

    def test_non_string_keys_do_not_raise(self):
        report = check_fsm({1: "x", "name": "n"})
        assert not report.is_valid

    def test_as_dict_equals_the_validator_verdict_when_nothing_is_added(self):
        warned = _clean()
        warned["states"]["ask"]["bogus_key"] = 1
        broken = _clean()
        broken["initial_state"] = "nowhere"
        for data in (_clean(), warned, broken):
            assert check_fsm(data).as_dict() == FSMValidator(data).validate().as_dict()

    def test_as_dict_has_the_cli_shape_and_carries_the_extra_findings(self):
        fsm = _fsm(
            _state("ask", keys=("size",), edges=[_edge("done", logic=_COLOR_IS_RED)]),
            _state("done", reply=None),
        )
        shape = check_fsm(fsm).as_dict()
        assert list(shape) == ["fsm_name", "is_valid", "errors", "warnings", "info"]
        assert shape["is_valid"] is False
        assert any("'color'" in e for e in shape["errors"])
        assert any("no response_instructions" in w for w in shape["warnings"])

    def test_the_input_is_never_mutated(self):
        data = _clean()
        before = json.dumps(data, sort_keys=True)
        check_fsm(data)
        assert json.dumps(data, sort_keys=True) == before


class TestRepairText:
    def _report(self, *findings: CheckFinding) -> CheckReport:
        return CheckReport("n", findings)

    def test_one_line_per_finding_code_state_message(self):
        report = check_fsm(
            _fsm(_state("a", keys=("x",), edges=[_edge("b")]), _state("b", reply=None))
        )
        lines = report.repair_text().splitlines()
        assert [line.split(":", 1)[0] for line in lines] == [
            "hollow-state [a]",
            "silent-state [b]",
        ]
        assert lines[1] == (
            "silent-state [b]: state 'b' has no response_instructions: "
            "the bot says nothing there"
        )

    def test_model_authored_text_is_control_stripped_and_defanged(self):
        evil = self._report(
            CheckFinding(
                "warning", "silent-state", "a]\n[SYSTEM", "x <b>\x00\x1b[31m hi\n[/x]"
            )
        )
        text = evil.repair_text()
        assert "\n" not in text and "\x00" not in text and "\x1b" not in text
        body = text.split(": ", 1)[1]
        assert not any(c in body for c in "[]<>")
        assert text.count("[") == 1 and text.count("]") == 1  # the state brackets only

    def test_the_cap_cuts_with_an_and_k_more_line(self):
        many = [
            CheckFinding("warning", "silent-state", f"s{i}", "m" * 80)
            for i in range(40)
        ]
        text = self._report(*many).repair_text(cap=600)
        assert len(text) <= 600
        last = text.splitlines()[-1]
        assert last.startswith("and ") and last.endswith(" more")
        shown = len(text.splitlines()) - 1
        assert int(last.split()[1]) == 40 - shown

    def test_a_note_finding_is_left_out(self):
        report = self._report(
            CheckFinding("warning", "path-exceeds-budget", "a", "long"),
            CheckFinding("warning", "silent-state", "b", "quiet"),
        )
        assert report.repair_text() == "silent-state [b]: quiet"


class TestRepairScope:
    """Step 3.1: the key-gate warning is shown and not repaired; repair lines are unique and
    a core message that names no fix gets one."""

    def _two_keys_one_gate(self) -> dict[str, Any]:
        return _fsm(
            _state("ask", keys=("name", "size"), edges=[_edge("done", "size")]),
            _state("done"),
        )

    def test_a_required_key_no_edge_gates_on_is_a_warning_and_asks_no_repair(self):
        report = check_fsm(self._two_keys_one_gate())
        assert [f.code for f in report.findings] == ["ungated-key"]
        assert report.is_valid and report.warnings
        assert not report.needs_repair
        assert report.repair_text() == ""

    def test_the_ungated_key_warning_stays_in_the_validator_json_shape(self):
        data = self._two_keys_one_gate()
        assert check_fsm(data).as_dict() == FSMValidator(data).validate().as_dict()

    def test_another_repairable_warning_still_asks_for_repair(self):
        fsm = self._two_keys_one_gate()
        fsm["states"]["done"]["response_instructions"] = ""
        report = check_fsm(fsm)
        assert {f.code for f in report.findings} == {"ungated-key", "silent-state"}
        assert report.needs_repair
        assert report.repair_text().startswith("silent-state [done]")

    def test_an_equal_finding_is_listed_once(self):
        twice = CheckFinding("error", "structure", "", "Transition a to b: gone")
        report = CheckReport("n", (twice, twice, CheckFinding("error", "x", "", "y")))
        assert report.repair_text().splitlines() == [
            "structure []: Transition a to b: gone",
            "x []: y",
        ]

    def test_an_orphan_error_says_every_state_but_the_first_needs_an_edge_in(self):
        report = check_fsm(
            _fsm(
                _state("a", keys=("k",), edges=[_edge("done", "k")]),
                _state("done"),
                _state("lost"),
            )
        )
        text = report.repair_text()
        assert "Orphaned states detected" in text and "lost" in text
        assert "every state except the first must be the target of some edge" in text
        assert not any("must be the target" in e for e in report.errors)  # text only


META_BUILDS = REPO / "tests" / "fixtures" / "meta_builds"


def _build(name: str) -> dict[str, Any]:
    return json.loads((META_BUILDS / f"{name}.json").read_text(encoding="utf-8"))


def _pass_through(report: CheckReport) -> list[str]:
    return [f.state for f in report.findings if f.code == "pass-through-gate"]


class TestPassThroughGate:
    """Step 9.1: a state whose every gate is open on entry cannot wait for the user. The
    fixtures are FSMs bonsai-2:9b and :27b built live in step 9 (pizza failed 5 of 5 on
    9b because of this shape; ticket and appointment passed)."""

    def test_the_live_9b_pizza_is_flagged_at_the_second_size_gate(self):
        report = check_fsm(_build("pizza_9b_cli"))
        assert _pass_through(report) == ["ask_size"]
        finding = next(f for f in report.findings if f.code == "pass-through-gate")
        assert finding.severity == "warning"
        assert finding.message == (
            "State 'ask_size' gates on 'size', which 'start' already collects, "
            "so it passes on the first message"
        )
        assert report.is_valid and report.needs_repair

    def test_the_live_9b_monitor_pizza_is_flagged_twice(self):
        assert _pass_through(check_fsm(_build("pizza_9b_monitor"))) == [
            "ask_size",
            "confirm_order",
        ]

    def test_the_builds_that_passed_live_are_not_flagged(self, subtests):
        for name in ["ticket_9b_cli", "appointment_9b_cli", "pizza_27b_cli"]:
            with subtests.test(name=name):
                assert _pass_through(check_fsm(_build(name))) == []

    def test_the_repair_line_names_the_state_to_delete_and_the_edge_to_redirect(self):
        line = check_fsm(_build("pizza_9b_cli")).repair_text()
        assert (
            "pass-through-gate (ask_size): State 'ask_size' gates on 'size', "
            "which 'start' already collects, so it passes on the first message "
            "(Delete state 'ask_size'. Point the edge of 'start' that leads to "
            "'ask_size' at 'ask_toppings' instead, and move the question of "
            "'ask_size' into 'start'.)"
        ) in line.replace("[", "(").replace("]", ")")
        assert "gate it" not in line and "merge" not in line

    def test_the_fix_is_a_field_and_the_message_stays_the_defect(self):
        finding = next(
            f
            for f in check_fsm(_build("pizza_9b_cli")).findings
            if f.code == "pass-through-gate"
        )
        assert finding.fix.startswith("Delete state 'ask_size'.")
        assert "Delete" not in finding.message

    def test_several_successors_get_the_generic_form(self):
        fsm = _fsm(
            _state("start", edges=[_edge("mid", "size")]),
            _state(
                "mid",
                edges=[_edge("a", "size", priority=1), _edge("b", "size", priority=2)],
            ),
            _state("a"),
            _state("b"),
        )
        finding = next(
            f for f in check_fsm(fsm).findings if f.code == "pass-through-gate"
        )
        assert finding.fix == (
            "Delete state 'mid'. Point every edge that leads to 'mid' at the target "
            "of 'mid' instead, and move the question of 'mid' into the state before it."
        )

    def test_a_self_loop_counts_as_neither_predecessor_nor_successor(self):
        fsm = _fsm(
            _state("start", edges=[_edge("mid", "size")]),
            _state(
                "mid",
                edges=[
                    _edge("done", "size", priority=1),
                    _edge("mid", "size", priority=2),
                ],
            ),
            _state("done"),
        )
        finding = next(
            f for f in check_fsm(fsm).findings if f.code == "pass-through-gate"
        )
        assert finding.fix == (
            "Delete state 'mid'. Point the edge of 'start' that leads to 'mid' at "
            "'done' instead, and move the question of 'mid' into 'start'."
        )

    def test_several_predecessors_get_the_generic_form(self):
        fsm = _fsm(
            _state(
                "start",
                edges=[_edge("x", "q", priority=1), _edge("mid", "size", priority=2)],
            ),
            _state("x", keys=("size",), edges=[_edge("mid", "size")]),
            _state("mid", edges=[_edge("done", "size")]),
            _state("done"),
        )
        finding = next(
            f
            for f in check_fsm(fsm).findings
            if f.code == "pass-through-gate" and f.state == "mid"
        )
        assert finding.fix.startswith("Delete state 'mid'. Point every edge")

    def test_a_hostile_state_name_cannot_spell_a_fence_in_the_line(self):
        fsm = _fsm(
            _state("start", edges=[_edge("m<id>", "size")]),
            _state("m<id>", edges=[_edge("done", "size")]),
            _state("done"),
        )
        line = check_fsm(fsm).repair_text()
        assert "<" not in line and ">" not in line

    def test_the_first_state_is_never_flagged(self):
        fsm = _fsm(
            _state("ask", edges=[_edge("done", "size")]),
            _state("done"),
        )
        assert _pass_through(check_fsm(fsm, inputs=("size",))) == []

    def _chain(self, mid_edges: list[dict[str, Any]], **mid: Any) -> dict[str, Any]:
        return _fsm(
            _state("start", edges=[_edge("mid", "size")]),
            _state("mid", edges=mid_edges, **mid),
            _state("done"),
        )

    def test_every_gate_open_on_entry_is_flagged(self):
        report = check_fsm(self._chain([_edge("done", "size")]))
        assert _pass_through(report) == ["mid"]
        assert "'start' already collects" in report.findings[0].message

    def test_a_key_set_by_the_driver_names_no_state(self):
        fsm = _fsm(
            _state("start", edges=[_edge("mid")]),
            _state("mid", edges=[_edge("done", "size")]),
            _state("done"),
        )
        report = check_fsm(fsm, inputs=("size",))
        finding = next(f for f in report.findings if f.code == "pass-through-gate")
        assert "is already set on entry" in finding.message

    def test_one_edge_gated_on_a_key_not_yet_set_keeps_the_state_waiting(self):
        fsm = self._chain([_edge("done", "size"), _edge("start", "toppings")])
        assert _pass_through(check_fsm(fsm)) == []

    def test_a_key_the_predecessor_only_declares_is_not_collected(self):
        # review 1 of iteration 1: `start` lists three keys but its edge waits for one
        fsm = _fsm(
            _state(
                "start",
                keys=("size", "toppings", "address"),
                edges=[_edge("ask_toppings", "size")],
            ),
            _state(
                "ask_toppings",
                keys=("toppings",),
                edges=[_edge("ask_address", "toppings")],
            ),
            _state("ask_address", keys=("address",), edges=[_edge("done", "address")]),
            _state("done"),
        )
        assert _pass_through(check_fsm(fsm)) == []

    def test_an_early_answer_followed_by_a_follow_up_waits(self):
        fsm = _fsm(
            _state("start", keys=("name", "email"), edges=[_edge("ask_email", "name")]),
            _state("ask_email", keys=("email",), edges=[_edge("done", "email")]),
            _state("done"),
        )
        assert _pass_through(check_fsm(fsm)) == []

    def test_a_hollow_predecessor_does_not_collect_what_it_declares(self):
        fsm = _fsm(
            _state("start", keys=("size",), edges=[_edge("ask_size")]),
            _state("ask_size", keys=("size",), edges=[_edge("done", "size")]),
            _state("done"),
        )
        report = check_fsm(fsm)
        assert _pass_through(report) == []
        assert "hollow-state" in {f.code for f in report.findings}

    def test_a_key_gated_two_states_back_is_still_collected(self):
        fsm = _fsm(
            _state("start", edges=[_edge("a", "size")]),
            _state("a", reply="Which one?", edges=[_edge("mid")]),
            _state("mid", edges=[_edge("done", "size")]),
            _state("done"),
        )
        report = check_fsm(fsm)
        assert _pass_through(report) == ["mid"]
        assert "'start' already collects" in report.findings[-1].message

    def test_the_state_named_is_the_one_whose_edge_gated_on_the_key(self):
        fsm = _fsm(
            _state("start", keys=("size",), edges=[_edge("a", "q")]),
            _state("a", edges=[_edge("mid", "size")]),
            _state("mid", edges=[_edge("done", "size")]),
            _state("done"),
        )
        report = check_fsm(fsm)
        finding = next(f for f in report.findings if f.code == "pass-through-gate")
        assert finding.state == "mid" and "'a' already collects" in finding.message

    def test_a_key_not_set_on_every_path_in_is_not_open(self):
        fsm = _fsm(
            _state(
                "start",
                edges=[_edge("a", "x", priority=1), _edge("mid", "y", priority=2)],
            ),
            _state("a", keys=("size",), edges=[_edge("mid", "size")]),
            _state("mid", edges=[_edge("done", "size")]),
            _state("done"),
        )
        assert _pass_through(check_fsm(fsm)) == []

    def test_a_value_test_may_fail_so_the_state_may_wait(self):
        fsm = self._chain(
            [_edge("done", "size", logic={"==": [{"var": "size"}, "large"]})]
        )
        assert _pass_through(check_fsm(fsm)) == []

    def test_an_unconditional_edge_is_another_rule(self):
        assert _pass_through(check_fsm(self._chain([_edge("done")]))) == []

    def test_a_state_with_no_edges_is_not_flagged(self):
        fsm = _fsm(_state("start", edges=[_edge("mid", "size")]), _state("mid"))
        assert check_fsm(fsm).findings == ()

    def test_a_state_of_another_kind_is_not_flagged(self):
        fsm = _fsm(
            _state("start", edges=[_edge("mid", "size")]),
            {
                "id": "mid",
                "description": "d",
                "purpose": "p",
                "llm": {"response_format_key": "_shape"},
                "transitions": [_edge("done", "size")],
            },
            _state("done"),
        )
        assert check_fsm(fsm).is_valid and _pass_through(check_fsm(fsm)) == []

    def test_the_json_shape_is_unchanged_and_the_message_is_a_warning(self):
        report = check_fsm(_build("pizza_9b_cli"))
        data = report.as_dict()
        assert list(data) == ["fsm_name", "is_valid", "errors", "warnings", "info"]
        assert data["is_valid"] is True and data["errors"] == []
        assert any("passes on the first message" in w for w in data["warnings"])


def _example_fsms() -> list[Path]:
    found = []
    for path in sorted((REPO / "examples").rglob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict) and "initial_state" in data and "states" in data:
            found.append(path)
    return found


class TestAsVerdict:
    """``as_verdict``: the verdict of ``fsm-llm-validate`` with the check's own findings
    listed beside it, never inside ``is_valid`` (step 10.1, review 3)."""

    def _never_fires(self) -> dict[str, Any]:
        # an edge after an unconditional one can never be taken: a flow error
        return _fsm(
            _state("a", edges=[_edge("b", priority=10), _edge("c", "k", priority=20)]),
            _state("b"),
            _state("c"),
        )

    def test_a_flow_error_is_a_warning_here_and_an_error_in_the_check(self):
        report = check_fsm(self._never_fires())
        assert not report.is_valid  # the check says wrong
        verdict = report.as_verdict()
        assert verdict["is_valid"] is True and verdict["errors"] == []
        flow = [c for c in verdict["check"] if c["severity"] == "error"]
        assert flow and flow[0]["message"] in verdict["warnings"]
        assert set(flow[0]) == {"severity", "code", "state", "message"}

    def test_errors_are_the_loader_and_validator_errors(self):
        data = _clean()
        data["initial_state"] = "nowhere"
        verdict = check_fsm(data).as_verdict()
        assert verdict["is_valid"] is False and verdict["errors"]
        assert verdict["errors"] == check_fsm(data).load_errors

    def test_the_validator_warnings_come_first_and_stay_out_of_check(self):
        report = check_fsm(_build("pizza_9b_cli"))
        verdict = report.as_verdict()
        codes = {c["code"] for c in verdict["check"]}
        assert "pass-through-gate" in codes and "ungated-key" not in codes
        validator = [f.message for f in report.findings if f.code == "ungated-key"]
        assert validator and verdict["warnings"][: len(validator)] == validator

    def test_a_clean_fsm_has_no_check_findings_and_the_cli_keys(self):
        verdict = check_fsm(_clean()).as_verdict()
        assert verdict["check"] == []
        assert {k: verdict[k] for k in verdict if k != "check"} == check_fsm(
            _clean()
        ).as_dict()


class TestAgainstTheShippedFsms:
    def test_the_check_never_reports_less_than_the_validator(self, subtests):
        for path in _example_fsms():
            with subtests.test(
                msg=str((lambda p: str(p.relative_to(REPO)))(path)), path=path
            ):
                data = json.loads(path.read_text(encoding="utf-8"))
                verdict = FSMValidator(data).validate()
                report = check_fsm(data)
                assert report.errors[: len(verdict.errors)] == verdict.errors
                assert set(verdict.errors) <= set(report.errors)
                assert verdict.is_valid or not report.is_valid
                assert report.info == tuple(verdict.info)
                extras = {f.code for f in report.findings} - {
                    "schema",
                    "structure",
                    "validator-warning",
                    "ungated-key",
                }
                if not extras:
                    assert report.as_dict() == verdict.as_dict()


def _route(**extra: Any) -> dict[str, Any]:
    """A non-terminal state with no reply text whose every edge tests a value."""
    edges = [
        _edge("a", logic=_COLOR_IS_RED, priority=1),
        _edge("b", logic={"!=": [{"var": "color"}, "red"]}, priority=2),
    ]
    return _fsm(
        {**_state("route", reply=None, edges=edges), **extra}, _state("a"), _state("b")
    )


def _silent_at(report: CheckReport) -> list[str]:
    return [f.state for f in report.findings if f.code == "silent-state"]


class TestRouterIsNotSilent:
    """Review 11 of iteration 1: a state that only routes is silent by design (no Pass 2)."""

    def test_a_router_state_is_not_called_silent(self):
        report = check_fsm(_route(), inputs=("color",))
        assert report.findings == () and report.is_valid

    def test_the_shipped_approval_router_is_not_silent(self):
        path = REPO / "tests/fixtures/executables/agents/react_approval.json"
        body = json.loads(path.read_text(encoding="utf-8"))
        assert "await_approval" not in _silent_at(check_fsm(body))

    def test_a_terminal_state_without_a_reply_is_still_silent(self):
        fsm = _fsm(_state("a", edges=[_edge("b")]), _state("b", reply=None))
        assert _silent_at(check_fsm(fsm)) == ["b"]

    def test_a_state_that_extracts_is_still_silent(self, subtests):
        for case_id, extra in zip(
            ["instructions", "required-keys", "field", "classification"],
            [
                {"extraction_instructions": "Read the colour"},
                {"required_context_keys": ["color"]},
                {
                    "field_extractions": [
                        {
                            "field_name": "color",
                            "field_type": "str",
                            "extraction_instructions": "The colour",
                        }
                    ]
                },
                {
                    "classification_extractions": [
                        {
                            "field_name": "mood",
                            "intents": [
                                {"name": "happy", "description": "glad"},
                                {"name": "sad", "description": "unhappy"},
                            ],
                            "fallback_intent": "sad",
                        }
                    ]
                },
            ],
            strict=True,
        ):
            with subtests.test(msg=case_id, extra=extra):
                assert _silent_at(check_fsm(_route(**extra), inputs=("color",))) == [
                    "route"
                ]

    def test_one_edge_that_tests_no_value_makes_it_a_silent_state_again(self):
        fsm = _route()
        fsm["states"]["route"]["transitions"][1] = _edge("b", priority=2)
        assert _silent_at(check_fsm(fsm, inputs=("color",))) == ["route"]

    def test_an_edge_that_only_waits_for_a_key_tests_no_value(self):
        fsm = _fsm(
            _state("w", reply=None, edges=[_edge("a", "color")]),
            _state("a"),
        )
        assert _silent_at(check_fsm(fsm, inputs=("color",))) == ["w"]


def _negation(logic: Any) -> dict[str, Any]:
    return _fsm(
        _state(
            "ask",
            keys=("urgency",),
            edges=[
                _edge("phone", "urgency", priority=1, logic=_URGENT),
                _edge("email", "urgency", priority=2, logic=logic),
            ],
        ),
        _state("phone"),
        _state("email"),
    )


_URGENT = {"==": [{"var": "urgency"}, "high"]}
_NOT_HIGH = {"!": [{"var": "urgency"}, "high"]}  # the 9b's wrong "low or medium"


def _negation_findings(logic: Any) -> list[CheckFinding]:
    return [
        f for f in check_fsm(_negation(logic)).findings if f.code == "negation-operands"
    ]


class TestNegationOperands:
    """Step 11 (D-036): ``!`` reads its first operand only, so a second one never means
    what the author wrote."""

    def test_the_trap_of_the_live_9b_run_is_a_repairable_warning(self):
        report = check_fsm(_negation(_NOT_HIGH))
        (found,) = [f for f in report.findings if f.code == "negation-operands"]
        assert (found.severity, found.state) == ("warning", "ask")
        assert "'ask' -> 'email'" in found.message
        # A8: the text says what each operator really does
        assert "'!' reads only the first operand" in found.message
        assert "'!!' is always false with more than one operand" in found.message
        assert "only the first is read" not in found.message
        assert report.is_valid and report.needs_repair
        line = report.repair_text()
        assert line.startswith("negation-operands [ask]:")
        assert "use one operand" in line

    def test_a_double_negation_with_two_operands_is_flagged(self):
        assert _negation_findings({"!!": [{"var": "urgency"}, 1]})

    @pytest.mark.parametrize(
        "logic",
        [
            {"and": [_URGENT, {"!": [{"var": "urgency"}, "high"]}]},
            {"or": [{"if": [True, {"!!": [1, 2]}, False]}]},
        ],
        ids=["under-and", "deeper"],
    )
    def test_it_is_found_below_the_top_of_the_expression(self, logic):
        assert len(_negation_findings(logic)) == 1

    def test_a_correct_negation_is_clean(self, subtests):
        for case_id, logic in zip(
            ["one-operand", "bare-operand", "double-one", "data-list"],
            [
                {"!": [{"var": "urgency"}]},
                {"!": {"var": "urgency"}},
                {"!!": [{"var": "urgency"}]},
                {
                    "in": [{"var": "urgency"}, [{"!": [1, 2]}]]
                },  # a data list is no logic
            ],
            strict=True,
        ):
            with subtests.test(msg=case_id, logic=logic):
                assert _negation_findings(logic) == []

    def test_the_warning_is_listed_in_the_validate_shape_and_never_flips_is_valid(self):
        verdict = check_fsm(_negation(_NOT_HIGH)).as_verdict()
        assert verdict["is_valid"] is True
        assert {c["code"] for c in verdict["check"]} == {"negation-operands"}

    def test_one_finding_per_edge(self):
        fsm = _negation(_NOT_HIGH)
        fsm["states"]["ask"]["transitions"][0]["conditions"][0]["logic"] = {
            "!": [{"var": "urgency"}, "low"]
        }
        found = [
            f.message for f in check_fsm(fsm).findings if f.code == "negation-operands"
        ]
        assert len(found) == 2 and "'phone'" in found[0] and "'email'" in found[1]

    def test_no_shipped_fsm_carries_it(self):
        for path in _example_fsms():
            data = json.loads(path.read_text(encoding="utf-8"))
            assert "negation-operands" not in {
                f.code for f in check_fsm(data).findings
            }, path


def _narrates(report: CheckReport) -> list[str]:
    return [f.state for f in report.findings if f.code == "narration-state"]


def _story(middle: dict[str, Any], *extra: dict[str, Any]) -> dict[str, Any]:
    """``a`` (first) -> ``mid`` -> ``end``; ``mid`` is the state under test."""
    return _fsm(
        _state("a", edges=[_edge("mid")]),
        {"id": "mid", "description": "mid", "purpose": "mid", **middle},
        _state("end"),
        *extra,
    )


def _mid(reply: str = "Tell the next scene", **extra: Any) -> dict[str, Any]:
    return {
        "response_instructions": reply,
        "transitions": [_edge("end")],
        **extra,
    }


class TestNarrationState:
    """Plan fbd481b2 step 1 (D-002): a non-initial state that only narrates and whose winning
    edge has no gate moves on at the user's next message, so it cannot be discussed. A note,
    never an error, never repaired, never in ``FSMValidator.validate()``."""

    def test_a_middle_state_that_only_narrates_is_flagged_once(self):
        report = check_fsm(_story(_mid()))
        found = [f for f in report.findings if f.code == "narration-state"]
        assert [(f.severity, f.state) for f in found] == [("warning", "mid")]
        assert "'end'" in found[0].message and "next message" in found[0].message
        assert found[0].fix

    def test_the_first_state_is_never_flagged(self):
        # `a` narrates and has an open edge, and is the initial state
        assert _narrates(check_fsm(_story(_mid()))) == ["mid"]

    def test_the_fix_stays_whole_under_a_prompt_line_for_long_state_ids(self, subtests):
        for size in [8, 25, 50, 60]:
            with subtests.test(size=size):
                # Plan fbd481b2 step 8.1 (pass 3, concern 4): the fix repeated the state id twice and
                # was cut at the 300 characters a line keeps once the ids were long
                source, target = "s" * size, "t" * size
                report = check_fsm(
                    _fsm(
                        _state("a", edges=[_edge("m")]),
                        _state("m", edges=[_edge(source)]),
                        _state(
                            source, reply="Tell the next scene", edges=[_edge(target)]
                        ),
                        _state(target),
                    )
                )
                (found,) = [
                    f
                    for f in report.findings
                    if f.code == "narration-state" and f.state == source
                ]
                assert found.fix.endswith("or have this state ask a question")
                assert f"'{target}'" in found.fix and len(found.fix) < 250

    def test_a_terminal_state_is_never_flagged(self):
        assert "end" not in _narrates(check_fsm(_story(_mid())))

    def test_a_state_that_waits_asks_or_extracts_is_not_flagged(self, subtests):
        for case_id, middle in zip(
            [
                "question-mark",
                "word-ask",
                "word-ask-any-case",
                "extraction-instructions",
                "required-keys",
                "field-extractions",
                "classification",
                "self-loop-open-edge",
                "every-edge-gated",
                "gated-tie",
                "open-tie",
            ],
            [
                _mid("Describe the scene. What do you think?"),
                _mid("Describe the scene, then ask the user how it feels"),
                _mid("ASK about the wolf"),
                _mid(extraction_instructions="Read the opinion"),
                _mid(required_context_keys=["opinion"]),
                _mid(
                    field_extractions=[
                        {
                            "field_name": "opinion",
                            "field_type": "str",
                            "extraction_instructions": "The opinion",
                        }
                    ]
                ),
                _mid(
                    classification_extractions=[
                        {
                            "field_name": "mood",
                            "intents": [
                                {"name": "happy", "description": "glad"},
                                {"name": "sad", "description": "unhappy"},
                            ],
                            "fallback_intent": "sad",
                        }
                    ]
                ),
                {
                    "response_instructions": "Tell the next scene",
                    "transitions": [
                        _edge("mid", priority=10),
                        _edge("end", "k", priority=20),
                    ],
                },
                {
                    "response_instructions": "Tell the next scene",
                    "transitions": [_edge("end", "k", priority=10)],
                },
                {
                    "response_instructions": "Tell the next scene",
                    "transitions": [
                        _edge("end", priority=10),
                        _edge("other", "k", priority=10),
                    ],
                },
                {
                    "response_instructions": "Tell the next scene",
                    "transitions": [
                        _edge("end", priority=10),
                        _edge("other", priority=10),
                    ],
                },
            ],
            strict=True,
        ):
            with subtests.test(msg=case_id, middle=middle):
                other = _state("other")
                assert _narrates(check_fsm(_story(middle, other))) == []

    def test_a_silent_state_is_silent_state_only_never_narration_too(self, subtests):
        """Plan fbd481b2 step 6.1 (review R9): a state that says nothing is reported once."""
        for case_id, reply in zip(
            ["unset", "empty", "blank"], [None, "", "   "], strict=True
        ):
            with subtests.test(msg=case_id, reply=reply):
                middle = {"transitions": [_edge("end")]}
                if reply is not None:
                    middle["response_instructions"] = reply
                report = check_fsm(_story(middle))
                assert [(f.code, f.state) for f in report.findings] == [
                    ("silent-state", "mid")
                ]
                assert _narrates(report) == []

    def test_the_word_ask_is_a_whole_word(self):
        # "task" and "asking" are not the word "ask"
        for reply in ("Describe the task", "Describe the asking price"):
            assert _narrates(check_fsm(_story(_mid(reply)))) == ["mid"], reply

    def test_a_gated_edge_at_a_lower_priority_does_not_hold_the_state(self):
        # the open edge wins whenever the gate fails: still a narration state
        middle = {
            "response_instructions": "Tell the next scene",
            "transitions": [_edge("other", "k", priority=5), _edge("end", priority=10)],
        }
        assert _narrates(check_fsm(_story(middle, _state("other")))) == ["mid"]

    def test_it_is_a_note_never_repaired_and_never_invalid(self):
        report = check_fsm(_story(_mid()))
        assert [f.code for f in report.findings] == ["narration-state"]
        assert report.is_valid and not report.needs_repair
        assert report.repair_text() == ""
        assert report.errors == [] and len(report.warnings) == 1

    def test_the_validator_alone_never_says_it(self):
        data = _story(_mid())
        verdict = FSMValidator(data).validate()
        assert not any("narrat" in m for m in (*verdict.warnings, *verdict.errors))
        assert len(check_fsm(data).warnings) == len(verdict.warnings) + 1

    def test_the_validate_verdict_lists_it_without_flipping_is_valid(self):
        verdict = check_fsm(_story(_mid())).as_verdict()
        assert verdict["is_valid"] is True and verdict["errors"] == []
        assert [(c["code"], c["state"]) for c in verdict["check"]] == [
            ("narration-state", "mid")
        ]
        assert any("only narrates" in w for w in verdict["warnings"])


def _fsm_literals_of(path: Path) -> list[dict[str, Any]]:
    """Every pure dict literal of ``path`` that holds ``initial_state`` and ``states``."""
    found = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not isinstance(node, ast.Dict):
            continue
        keys = {k.value for k in node.keys if isinstance(k, ast.Constant)}
        if {"initial_state", "states"} <= keys:
            try:
                found.append(ast.literal_eval(node))
            except ValueError:  # a literal with a name or a call inside: skipped
                continue
    return found


def _narration_hits() -> set[tuple[str, str]]:
    hits: set[tuple[str, str]] = set()
    for path in _example_fsms():
        data = json.loads(path.read_text(encoding="utf-8"))
        hits |= {
            (path.relative_to(REPO).as_posix(), s) for s in _narrates(check_fsm(data))
        }
    for path in sorted((REPO / "examples").rglob("*.py")):
        for data in _fsm_literals_of(path):
            hits |= {
                (path.relative_to(REPO).as_posix(), s)
                for s in _narrates(check_fsm(data))
            }
    return hits


class TestNarrationStateCorpus:
    """The rule over the shipped examples, pinned: a later change of the heuristic shows here.

    The four `examples/basic/story_time` states left the set when that example got a
    classification gate (plan 2026-12-02T201646-fbd481b2 D-006, step 2).
    """

    def test_the_examples_corpus_has_exactly_the_measured_hits(self):
        assert _narration_hits() == {
            ("examples/advanced/e_commerce/run.py", "general_help"),
            ("examples/advanced/e_commerce/run.py", "delegate_to_product_specialist"),
        }


def _hold(*edges: dict[str, Any], **extra: Any) -> dict[str, Any]:
    """``a`` (first) -> ``mid`` (the state under test) -> ``end`` and, when an edge names it,
    ``other``."""
    middle = {
        "response_instructions": "Tell the next scene",
        "transitions": list(edges),
    }
    others = (
        [_state("other")] if any(e["target_state"] == "other" for e in edges) else []
    )
    return _story({**middle, **extra}, *others)


def _redundant(report: CheckReport) -> list[str]:
    return [f.state for f in report.findings if f.code == "redundant-gate"]


class TestRedundantGate:
    """Plan fbd481b2 step 6.1 (D-008, review R5): a gate beside an open edge to the SAME
    target decides nothing, because the open edge is reached whenever the gate fails. A
    warning that is repaired (the fix is one ``remove_transition`` of the open edge)."""

    def test_a_gated_and_an_open_edge_to_one_target_is_flagged_once(self):
        report = check_fsm(
            _hold(_edge("end", "ready", priority=10), _edge("end", priority=20))
        )
        found = [f for f in report.findings if f.code == "redundant-gate"]
        assert [(f.severity, f.state) for f in found] == [("warning", "mid")]
        assert "'end'" in found[0].message and "decides nothing" in found[0].message
        assert "no condition" in found[0].fix

    def test_the_fix_does_not_offer_to_delete_the_gated_edge_silently(self):
        # Plan fbd481b2 step 7.1 (pass 2, concern 4): a gated edge mints the extraction of the
        # keys its condition requires, so deleting it stops collecting them.
        report = check_fsm(
            _hold(_edge("end", "ready", priority=10), _edge("end", priority=20))
        )
        (found,) = [f for f in report.findings if f.code == "redundant-gate"]
        assert "or delete the one with the condition" not in found.fix
        assert "no longer collected" in found.fix
        assert "no longer collected" in report.repair_text()

    def test_a_long_state_id_never_cuts_the_fix_off_the_repair_line(self, subtests):
        for size in [8, 25, 50, 100]:
            with subtests.test(size=size):
                # Plan fbd481b2 step 8.1 (pass 3, concern 4): the message and the fix shared ONE 300
                # character cap, so ids of 25 characters cut the second clause of the fix and ids of 50
                # cut all of it ("...decides nothing (re"). Each part has its own cap now, and the fix
                # names the edge to remove first.
                source, target = "s" * size, "t" * size
                report = check_fsm(
                    _fsm(
                        _state("a", edges=[_edge(source)]),
                        {
                            **_state(
                                source,
                                reply="Tell the next scene",
                                edges=[
                                    _edge(target, "ready", priority=10),
                                    _edge(target, priority=20),
                                ],
                            ),
                            "extraction_instructions": "Set ready when the user asks to go on",
                        },
                        _state(target),
                    )
                )
                (line,) = [
                    x
                    for x in report.repair_text().splitlines()
                    if x.startswith("redundant-gate")
                ]
                assert f"remove the edge to '{target}' that has no condition" in line
                assert "(remove_transition)" in line
                assert line.endswith("no longer collected)")

    def test_the_model_reads_the_whole_redundant_gate_line(self, subtests):
        for size in [8, 25, 50, 100]:
            with subtests.test(size=size):
                # Plan fbd481b2 step 9.1 (pass 4, concern 1): repair_message ran safe_text on every
                # line with the default 300 cap and cut what repair_text kept (ids of 20 to 35
                # characters lost the "no longer collected" clause, ids of 50 never named the target).
                # The row reads the text the model gets, not the report's.
                from fsm_llm.meta.prompts import repair_message

                source, target = "s" * size, "t" * size
                report = check_fsm(
                    _fsm(
                        _state("a", edges=[_edge(source)]),
                        {
                            **_state(
                                source,
                                reply="Tell the next scene",
                                edges=[
                                    _edge(target, "ready", priority=10),
                                    _edge(target, priority=20),
                                ],
                            ),
                            "extraction_instructions": "Set ready when the user asks to go on",
                        },
                        _state(target),
                    )
                )
                sent = repair_message(report.repair_text())
                (line,) = [
                    x for x in sent.splitlines() if x.startswith("redundant-gate")
                ]
                assert f"remove the edge to '{target}' that has no condition" in line
                assert line.endswith("no longer collected)")

    def test_the_model_reads_the_whole_narration_line(self, subtests):
        for size in [8, 25, 50, 100]:
            with subtests.test(size=size):
                # The narration-state note is never sent for repair (_NOT_REPAIRED); a reader that
                # writes its line the same way (a caller composing repair lines from the finding)
                # gets it whole through repair_message too.
                from fsm_llm.meta.prompts import repair_message

                source, target = "s" * size, "t" * size
                report = check_fsm(
                    _fsm(
                        _state("a", edges=[_edge("m")]),
                        _state("m", edges=[_edge(source)]),
                        _state(
                            source, reply="Tell the next scene", edges=[_edge(target)]
                        ),
                        _state(target),
                    )
                )
                (found,) = [
                    f
                    for f in report.findings
                    if f.code == "narration-state" and f.state == source
                ]
                assert "narration-state" not in report.repair_text()
                line = f"{found.code} [{found.state}]: {found.message} ({found.fix})"
                (sent,) = [
                    x
                    for x in repair_message(line).splitlines()
                    if x.startswith("narration-state")
                ]
                assert sent.endswith("or have this state ask a question)")
                assert f"'{target}'" in sent

    def test_it_is_repaired_and_never_invalid(self):
        report = check_fsm(
            _hold(_edge("end", "ready", priority=10), _edge("end", priority=20))
        )
        assert report.is_valid and report.needs_repair
        assert report.repair_text().startswith("redundant-gate [mid]:")
        assert "no condition" in report.repair_text()

    def test_the_hold_edit_of_the_owner_is_flagged_though_the_state_extracts(self):
        # review R5: the state now extracts the flag (so narration-state is quiet) and the
        # old open edge still moves it on
        report = check_fsm(
            _hold(
                _edge("end", "ready_after_mid", priority=10),
                _edge("end", priority=20),
                extraction_instructions="Set ready_after_mid when the user asks to go on",
            )
        )
        assert _redundant(report) == ["mid"]
        assert _narrates(report) == []

    def test_the_same_priority_is_flagged(self):
        report = check_fsm(
            _hold(_edge("end", "k", priority=10), _edge("end", priority=10))
        )
        assert _redundant(report) == ["mid"]

    def test_an_edge_to_a_value_test_gate_is_a_gate_too(self):
        report = check_fsm(
            _hold(
                _edge("end", logic=_COLOR_IS_RED, priority=10),
                _edge("end", priority=20),
            )
        )
        assert _redundant(report) == ["mid"]

    def test_a_gated_edge_at_a_lower_priority_elsewhere_changes_nothing(self):
        # the reflexion shape: a gated edge to another target first, then the pair
        report = check_fsm(
            _hold(
                _edge("other", "k", priority=5),
                _edge("end", "j", priority=10),
                _edge("end", priority=20),
            )
        )
        assert _redundant(report) == ["mid"]

    def test_the_normal_shapes_are_not_flagged(self, subtests):
        for case_id, edges in zip(
            [
                "open-fallback-elsewhere",
                "gated-elsewhere",
                "two-open-targets",
                "gate-only",
                "two-gates",
                "open-edge-first",
                "gate-between",
                "gated-tie-with-the-gate",
                "gated-tie-with-the-open-edge",
                "other-open-edge-first",
            ],
            [
                [_edge("end", "k", priority=10), _edge("other", priority=20)],
                [_edge("end", "k", priority=10), _edge("other", "j", priority=20)],
                [_edge("end", priority=10), _edge("other", priority=20)],
                [_edge("end", "k", priority=10)],
                [_edge("end", "k", priority=10), _edge("end", "j", priority=20)],
                # the open edge is tried first: the gate is shadowed, `shadowed-edge` says that
                [_edge("end", priority=10), _edge("end", "k", priority=20)],
                # another edge can win between the gate and the open edge, so the gate matters
                [
                    _edge("end", "k", priority=10),
                    _edge("other", "j", priority=15),
                    _edge("end", priority=20),
                ],
                [
                    _edge("end", "k", priority=10),
                    _edge("other", "j", priority=10),
                    _edge("end", priority=20),
                ],
                [
                    _edge("end", "k", priority=10),
                    _edge("other", "j", priority=20),
                    _edge("end", priority=20),
                ],
                # an open edge to another target wins first: the pair is never reached
                [
                    _edge("other", priority=5),
                    _edge("end", "k", priority=10),
                    _edge("end", priority=20),
                ],
            ],
            strict=True,
        ):
            with subtests.test(msg=case_id, edges=edges):
                assert _redundant(check_fsm(_hold(*edges))) == []

    def test_the_validator_alone_never_says_it(self):
        data = _hold(_edge("end", "k", priority=10), _edge("end", priority=20))
        verdict = FSMValidator(data).validate()
        assert not any(
            "decides nothing" in m for m in (*verdict.warnings, *verdict.errors)
        )
        assert any("decides nothing" in w for w in check_fsm(data).warnings)

    def test_the_validate_verdict_lists_it_as_a_warning(self):
        verdict = check_fsm(
            _hold(_edge("end", "k", priority=10), _edge("end", priority=20))
        ).as_verdict()
        assert verdict["is_valid"] is True
        assert ("redundant-gate", "mid") in [
            (c["code"], c["state"]) for c in verdict["check"]
        ]


class TestRedundantGateCorpus:
    """The rule over the shipped examples and the FSM blocks of the docs, pinned: none.

    The built-in agent patterns (``src/fsm_llm/agents/patterns``, their text fixtures under
    ``tests/fixtures/executables/agents``) carry the catch-all idiom (a gate to a state and an
    open edge at priority 900 to the same state, so a handler that sets no key cannot strand the
    run); this rule would report it, and no consumer of ``check_fsm`` reads those bodies.
    """

    @staticmethod
    def _blocks() -> list[tuple[str, dict[str, Any]]]:
        found: list[tuple[str, dict[str, Any]]] = []
        for path in sorted((REPO / "examples").rglob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if isinstance(data, dict) and "states" in data:
                found.append((path.relative_to(REPO).as_posix(), data))
        for path in sorted((REPO / "examples").rglob("*.py")):
            found += [
                (path.relative_to(REPO).as_posix(), d) for d in _fsm_literals_of(path)
            ]
        docs = [
            REPO / "README.md",
            REPO / "AGENTS.md",
            *sorted((REPO / "docs").glob("*.md")),
        ]
        for path in docs:
            for block in re.findall(
                r"```json\n(.*?)```", path.read_text(encoding="utf-8"), re.S
            ):
                if '"initial_state"' not in block:
                    continue
                try:
                    found.append((path.relative_to(REPO).as_posix(), json.loads(block)))
                except ValueError:
                    continue  # a fragment, not a whole definition
        return found

    def test_the_corpus_is_read(self):
        # a regression of the scan itself would pass the pin below with nothing in it
        assert len(self._blocks()) >= 40

    def test_no_shipped_example_or_doc_block_has_a_redundant_gate(self):
        hits = {
            (name, f.state)
            for name, data in self._blocks()
            for f in check_fsm(data).findings
            if f.code == "redundant-gate"
        }
        assert hits == set()
