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

from fsm_llm.core.verify import FSMValidator
from fsm_llm.core.verify.check import CheckFinding, CheckReport, check_fsm
from tests.state_shapes import raw_state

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
        "conversation": {
            "purpose": f"{sid} purpose",
        },
        "transitions": edges or [],
    }
    if keys:
        state["conversation"]["required_context_keys"] = list(keys)
        state["conversation"]["extraction_instructions"] = f"Extract {', '.join(keys)}"
    if reply is not None:
        state["conversation"]["response_instructions"] = reply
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

    def test_a_logic_gate_on_an_uncollected_key_is_an_undeclared_read_error(self):
        fsm = _fsm(
            _state("ask", keys=("size",), edges=[_edge("done", logic=_COLOR_IS_RED)]),
            _state("done"),
        )
        report = check_fsm(fsm)
        assert ("error", "undeclared-read", "ask") in _codes(report)
        assert not report.is_valid
        assert any("'color'" in m for m in report.errors)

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


class TestRepairText:
    def _report(self, *findings: CheckFinding) -> CheckReport:
        return CheckReport("n", findings)


class TestRepairScope:
    """Step 3.1: the key-gate warning is shown and not repaired; repair lines are unique and
    a core message that names no fix gets one."""

    def _two_keys_one_gate(self) -> dict[str, Any]:
        return _fsm(
            _state("ask", keys=("name", "size"), edges=[_edge("done", "size")]),
            _state("done"),
        )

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

    def test_a_value_test_may_fail_so_the_state_may_wait(self):
        fsm = self._chain(
            [_edge("done", "size", logic={"==": [{"var": "size"}, "large"]})]
        )
        assert _pass_through(check_fsm(fsm)) == []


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

    def test_the_shipped_approval_router_is_not_silent(self):
        path = REPO / "tests/fixtures/executables/agents/react_approval.json"
        body = json.loads(path.read_text(encoding="utf-8"))
        assert "await_approval" not in _silent_at(check_fsm(body))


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


def _narrates(report: CheckReport) -> list[str]:
    return [f.state for f in report.findings if f.code == "narration-state"]


def _story(middle: dict[str, Any], *extra: dict[str, Any]) -> dict[str, Any]:
    """``a`` (first) -> ``mid`` -> ``end``; ``mid`` is the state under test."""
    return _fsm(
        _state("a", edges=[_edge("mid")]),
        raw_state({"id": "mid", "description": "mid", "purpose": "mid", **middle}),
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

    def test_the_first_state_is_never_flagged(self):
        # `a` narrates and has an open edge, and is the initial state
        assert _narrates(check_fsm(_story(_mid()))) == ["mid"]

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

    def test_it_is_repaired_and_never_invalid(self):
        report = check_fsm(
            _hold(_edge("end", "ready", priority=10), _edge("end", priority=20))
        )
        assert report.is_valid and report.needs_repair
        assert report.repair_text().startswith("redundant-gate [mid]:")
        assert "no condition" in report.repair_text()

    def test_the_validator_alone_never_says_it(self):
        data = _hold(_edge("end", "k", priority=10), _edge("end", priority=20))
        verdict = FSMValidator(data).validate()
        assert not any(
            "decides nothing" in m for m in (*verdict.warnings, *verdict.errors)
        )
        assert any("decides nothing" in w for w in check_fsm(data).warnings)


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

    def test_no_shipped_example_or_doc_block_has_a_redundant_gate(self):
        hits = {
            (name, f.state)
            for name, data in self._blocks()
            for f in check_fsm(data).findings
            if f.code == "redundant-gate"
        }
        assert hits == set()
