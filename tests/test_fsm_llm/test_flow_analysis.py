"""Tests for `fsm_llm.core.verify.flow` and `definitions.logic_has_unresolvable_reads`.

Plan 2cefeb61 step 2. The first section is a refactor proof: a golden table of
`FSMValidator._find_trap_components` written BEFORE the Tarjan function moved
out of the validator, green on the parent commit and still green after.
"""

from __future__ import annotations

import glob
import json
import random
from collections import Counter
from pathlib import Path

import pytest

from fsm_llm.core import definitions
from fsm_llm.core.definitions import FSMDefinition
from fsm_llm.core.verify import FSMValidator
from fsm_llm.core.verify import flow as flow_analysis
from tests.state_shapes import raw_state

_REPO = Path(__file__).resolve().parents[2]


def _graph(edges: dict[str, list[str]]) -> dict:
    """An FSM dict from `{state: [targets]}`; the first key is the initial
    state, a state with no targets is terminal, dict order is definition order."""
    return {
        "name": "G",
        "initial_state": next(iter(edges)),
        "states": {
            state: {
                "id": state,
                "transitions": [{"target_state": target} for target in targets],
            }
            for state, targets in edges.items()
        },
    }


# --------------------------------------------------------------
# strongly_connected_components
# --------------------------------------------------------------


def _scc(edges: dict[str, list[str]]) -> list[list[str]]:
    order = {node: i for i, node in enumerate(edges)}
    return flow_analysis.strongly_connected_components(edges, order)


class TestStronglyConnectedComponents:
    def test_empty_graph(self):
        assert _scc({}) == []

    def test_interlocking_cycles_are_one_component(self):
        edges = {"a": ["b"], "b": ["a", "c"], "c": ["b"]}
        assert _scc(edges) == [["a", "b", "c"]]

    def test_a_target_that_is_not_a_node_raises(self):
        with pytest.raises(KeyError):
            _scc({"a": ["ghost"]})


# --------------------------------------------------------------
# logic_has_unresolvable_reads
# --------------------------------------------------------------


class TestLogicHasUnresolvableReads:
    def test_malformed_logic_raises_like_its_sibling(self):
        with pytest.raises(ValueError):
            definitions.logic_has_unresolvable_reads({"a": 1, "b": 2})


# --------------------------------------------------------------
# G3 data flow (plan 2cefeb61 step 3)
# --------------------------------------------------------------


def _gate(key: str) -> dict:
    return {"==": [{"var": key}, 1]}


def _edge(target: str, *keys: str, logic: dict | None = None, priority: int = 100):
    """A transition dict; `keys` go to `requires_context_keys`."""
    condition: dict = {"description": "gate"}
    if keys:
        condition["requires_context_keys"] = list(keys)
    if logic is not None:
        condition["logic"] = logic
    edge: dict = {"target_state": target, "description": "e", "priority": priority}
    if len(condition) > 1:
        edge["conditions"] = [condition]
    return edge


def _state(sid: str, **spec) -> dict:
    return raw_state({"id": sid, "description": "d", "purpose": "p", **spec})


def _def(states: dict, handler_only=()) -> FSMDefinition:
    """An FSMDefinition from `{id: spec}`; the first key is the initial state."""
    return FSMDefinition(
        name="G",
        description="d",
        initial_state=next(iter(states)),
        handler_only_keys=list(handler_only),
        states={sid: _state(sid, **spec) for sid, spec in states.items()},
    )


def _field(name: str) -> dict:
    return {"field_name": name, "field_type": "str", "extraction_instructions": "x"}


_INTENTS = {
    "field_name": "intent",
    "intents": [{"name": "x", "description": "d"}, {"name": "y", "description": "d"}],
    "fallback_intent": "y",
}
_FINAL = {"==": [{"var": "completion_result.status"}, "ok"]}
_NOT_GUARANTEED = "return-key-not-guaranteed"
_UNDECLARED = "return-key-undeclared"

# name -> (states, expected [(code, state)], options). Options: handler_only,
# inputs, return_keys, guaranteed (the require_guaranteed_return_keys flag).
_FLOW_CASES = {
    "clean_linear": (
        {
            "a": {"required_context_keys": ["x"], "transitions": [_edge("b", "x")]},
            "b": {},
        },
        [],
        {"return_keys": ("x",)},
    ),
    "undeclared_logic_read": (
        {"a": {"transitions": [_edge("b", logic=_gate("ghost"))]}, "b": {}},
        [("undeclared-read", "a")],
        {},
    ),
    "handler_only_unproduced": (
        {"a": {"transitions": [_edge("b", "flag")]}, "b": {}},
        [("undeclared-read", "a")],
        {"handler_only": ("flag",)},
    ),
    "completion_result_is_produced": (
        {
            "a": {
                "llm": {"response_format_key": "_rf"},
                "transitions": [_edge("b", logic=_FINAL)],
            },
            "b": {"transitions": [_edge("c", logic=_gate("completion_result"))]},
            "c": {},
        },
        [],
        {},
    ),
    "unresolvable_read": (
        {
            "a": {"transitions": [_edge("b", logic={"var": {"cat": ["a", "b"]}})]},
            "b": {},
        },
        [("unresolvable-read", "a")],
        {},
    ),
    "bulk_extraction": (
        {
            "a": {"extraction_instructions": "collect", "transitions": [_edge("b")]},
            "b": {},
        },
        [("bulk-extraction", "a")],
        {},
    ),
    "bulk_with_a_declared_field": (
        {
            "a": {
                "extraction_instructions": "collect",
                "field_extractions": [_field("x")],
                "transitions": [_edge("b")],
            },
            "b": {},
        },
        [],
        {},
    ),
    "bulk_when_the_required_key_is_handler_only": (
        {
            "a": {
                "extraction_instructions": "collect",
                "required_context_keys": ["x"],
                "transitions": [_edge("b")],
            },
            "b": {},
        },
        [("bulk-extraction", "a")],
        {"handler_only": ("x",)},
    ),
    "input_provided_read": (
        {"a": {"transitions": [_edge("b", logic=_gate("uid"))]}, "b": {}},
        [],
        {"inputs": ("uid",)},
    ),
    "input_missing_read": (
        {"a": {"transitions": [_edge("b", logic=_gate("uid"))]}, "b": {}},
        [("undeclared-read", "a")],
        {},
    ),
    "diamond_one_branch_produces": (
        {
            "a": {"transitions": [_edge("b"), _edge("c")]},
            "b": {"required_context_keys": ["k"], "transitions": [_edge("d")]},
            "c": {"transitions": [_edge("d")]},
            "d": {"transitions": [_edge("e", logic=_gate("k"))]},
            "e": {},
        },
        [("undeclared-read", "d")],
        {},
    ),
    "diamond_both_branches_produce": (
        {
            "a": {"transitions": [_edge("b"), _edge("c")]},
            "b": {"required_context_keys": ["k"], "transitions": [_edge("d")]},
            "c": {"required_context_keys": ["k"], "transitions": [_edge("d")]},
            "d": {"transitions": [_edge("e", logic=_gate("k"))]},
            "e": {},
        },
        [],
        {},
    ),
    "cycle_reads_a_key_made_before_it": (
        {
            "a": {"required_context_keys": ["k"], "transitions": [_edge("b")]},
            "b": {"transitions": [_edge("a"), _edge("c", logic=_gate("k"))]},
            "c": {},
        },
        [],
        {},
    ),
    "cycle_key_made_only_inside_the_loop": (
        {
            "a": {"transitions": [_edge("b", logic=_gate("k"))]},
            "b": {
                "required_context_keys": ["k"],
                "transitions": [_edge("a"), _edge("c")],
            },
            "c": {},
        },
        [("undeclared-read", "a")],
        {},
    ),
    "classification_owned_gate_key": (
        {
            "a": {
                "classification_extractions": [_INTENTS],
                "transitions": [_edge("b", "intent")],
            },
            "b": {},
        },
        [],
        {"return_keys": ("intent",)},
    ),
    # D-002 of plan 52ce5464: a listed handler_only key stays classifiable, so
    # it is produced; a framework result key is closed to classification.
    "handler_only_classification_field": (
        {
            "a": {
                "classification_extractions": [_INTENTS],
                "transitions": [_edge("b", logic=_gate("intent"))],
            },
            "b": {},
        },
        [],
        {"handler_only": ("intent",)},
    ),
    "result_key_classification_field": (
        {
            "a": {
                "classification_extractions": [
                    {**_INTENTS, "field_name": "completion_result"}
                ],
                "transitions": [_edge("b", logic=_gate("completion_result"))],
            },
            "b": {
                "llm": {"response_format_key": "_rf"},
                "transitions": [_edge("c", logic=_FINAL)],
            },
            "c": {},
        },
        [("undeclared-read", "a")],
        {},
    ),
    "return_key_produced_not_gated": (
        {"a": {"required_context_keys": ["k"], "transitions": [_edge("b")]}, "b": {}},
        [(_NOT_GUARANTEED, "b")],
        {"return_keys": ("k",)},
    ),
    "return_key_not_gated_but_flag_off": (
        {"a": {"required_context_keys": ["k"], "transitions": [_edge("b")]}, "b": {}},
        [],
        {"return_keys": ("k",), "guaranteed": False},
    ),
    "return_key_never_produced": (
        {"a": {"transitions": [_edge("b")]}, "b": {}},
        [(_UNDECLARED, "b")],
        {"return_keys": ("zzz",)},
    ),
    "return_key_never_produced_flag_off": (
        {"a": {"transitions": [_edge("b")]}, "b": {}},
        [(_UNDECLARED, "b")],
        {"return_keys": ("zzz",), "guaranteed": False},
    ),
    "return_key_gated_by_the_incoming_edge": (
        {"a": {"transitions": [_edge("b", "k")]}, "b": {}},
        [],
        {"return_keys": ("k",)},
    ),
    "return_key_from_inputs": (
        {"a": {"transitions": [_edge("b")]}, "b": {}},
        [],
        {"inputs": ("k",), "return_keys": ("k",)},
    ),
    "return_key_gated_on_one_branch_only": (
        {
            "a": {"transitions": [_edge("b", "k"), _edge("c", priority=200)]},
            "b": {},
            "c": {},
        },
        [(_NOT_GUARANTEED, "c")],
        {"return_keys": ("k",)},
    ),
    "return_key_proven_by_an_earlier_edge": (
        {
            "a": {"transitions": [_edge("b", "k")]},
            "b": {"transitions": [_edge("c")]},
            "c": {},
        },
        [],
        {"return_keys": ("k",)},
    ),
}


def _run_case(states, options):
    definition = _def(states, options.get("handler_only", ()))
    return flow_analysis.analyze_data_flow(
        definition,
        inputs=options.get("inputs", ()),
        return_keys=options.get("return_keys", ()),
        require_guaranteed_return_keys=options.get("guaranteed", True),
    )


class TestAnalyzeDataFlowTable:
    def test_exact_codes(self, subtests):
        for name in sorted(_FLOW_CASES):
            with subtests.test(name=name):
                states, expected, options = _FLOW_CASES[name]
                findings = _run_case(states, options)
                assert sorted((f.code, f.state) for f in findings) == sorted(expected)

    def test_every_code_has_a_case(self):
        codes = {
            code for _, expected, _ in _FLOW_CASES.values() for code, _ in expected
        }
        assert codes == {
            "undeclared-read",
            "unresolvable-read",
            "bulk-extraction",
            _NOT_GUARANTEED,
            _UNDECLARED,
        }


# --------------------------------------------------------------
# Seeded differential: worklist vs. brute-force path enumeration
# --------------------------------------------------------------

_KEYS = ("k0", "k1", "k2")


def _random_edge(rng: random.Random, target: str) -> dict:
    keys = [k for k in _KEYS if rng.random() < 0.3]
    logic = _gate(rng.choice(_KEYS)) if rng.random() < 0.25 else None
    return _edge(target, *keys, logic=logic)


def _random_fsm(rng: random.Random):
    """(states spec, handler_only, inputs, return_keys); every state is
    reachable and the last has no edge, so the definition always loads."""
    n = rng.randint(2, 6)
    ids = [f"s{i}" for i in range(n)]
    targets: dict[str, list[str]] = {sid: [] for sid in ids}
    for i in range(1, n):
        targets[ids[rng.randrange(i)]].append(ids[i])
    for _ in range(rng.randint(0, 3)):
        targets[rng.choice(ids[:-1])].append(rng.choice(ids))
    states: dict = {}
    for sid in ids:
        spec: dict = {"transitions": [_random_edge(rng, t) for t in targets[sid]]}
        required = [k for k in _KEYS if rng.random() < 0.3]
        fields = [_field(k) for k in _KEYS if rng.random() < 0.2]
        if required:
            spec["required_context_keys"] = required
        if fields:
            spec["field_extractions"] = fields
        states[sid] = spec

    def pick(p: float) -> list[str]:
        return [k for k in _KEYS if rng.random() < p]

    return states, pick(0.2), pick(0.25), pick(0.4)


def _brute_force(states, handler_only, inputs, return_keys):
    """The abstract rules by enumeration: a key is available at a state when
    EVERY simple path from the initial state makes it (a walk with a cycle only
    adds keys, so simple paths carry the intersection)."""

    def condition(t):
        return (t.get("conditions") or [{}])[0]

    def reads(spec):
        out = set()
        for t in spec["transitions"]:
            out |= set(condition(t).get("requires_context_keys", ()))
            if "logic" in condition(t):
                out.add(condition(t)["logic"]["=="][0]["var"])
        return out

    def produced(spec):
        keys = set(spec.get("required_context_keys", ()))
        keys |= {f["field_name"] for f in spec.get("field_extractions", ())}
        for t in spec["transitions"]:
            keys |= set(condition(t).get("requires_context_keys", ()))
        return keys - set(handler_only)

    declared: dict[str, set] = {}
    guaranteed: dict[str, set] = {}

    def walk(sid, visited, made, proven):
        out = made | produced(states[sid])
        declared[sid] = declared[sid] & out if sid in declared else set(out)
        guaranteed[sid] = guaranteed[sid] & proven if sid in guaranteed else set(proven)
        for t in states[sid]["transitions"]:
            if t["target_state"] not in visited | {sid}:
                walk(
                    t["target_state"],
                    visited | {sid},
                    out,
                    proven | set(condition(t).get("requires_context_keys", ())),
                )

    walk(next(iter(states)), set(), set(inputs), set(inputs))
    expected: Counter = Counter()
    for sid in declared:
        for _ in reads(states[sid]) - declared[sid]:
            expected[("undeclared-read", sid)] += 1
    ever = set(inputs).union(*(produced(states[sid]) for sid in declared))
    for sid in declared:
        if states[sid]["transitions"]:
            continue
        for key in dict.fromkeys(return_keys):
            if key not in ever:
                expected[(_UNDECLARED, sid)] += 1
            elif key not in guaranteed[sid]:
                expected[(_NOT_GUARANTEED, sid)] += 1
    return declared, expected


class TestDifferentialAgainstPathEnumeration:
    def test_300_random_fsms_agree_with_brute_force(self):
        rng = random.Random(20261110)
        seen: Counter = Counter()
        for _ in range(300):
            states, handler_only, inputs, return_keys = _random_fsm(rng)
            definition = _def(states, handler_only)
            declared, expected = _brute_force(states, handler_only, inputs, return_keys)
            got = flow_analysis.declared_available(definition, inputs)
            assert {k: set(v) for k, v in got.items()} == declared
            findings = flow_analysis.analyze_data_flow(
                definition, inputs=inputs, return_keys=return_keys
            )
            assert Counter((f.code, f.state) for f in findings) == expected
            seen.update(code for code, _ in expected)
        # not vacuous: every data-flow code the generator can reach was met
        assert {"undeclared-read", _UNDECLARED, _NOT_GUARANTEED} <= set(seen)


# --------------------------------------------------------------
# The produced-keys mirror, pinned to the pipeline (D-017 item 7)
# --------------------------------------------------------------


# --------------------------------------------------------------
# G4: analyze_liveness
# --------------------------------------------------------------


def _chain(n: int, tail: list | None = None) -> dict:
    """s0 -> s1 -> ... -> s{n-1}; the last state is terminal or has `tail`."""
    states = {f"s{i}": {"transitions": [_edge(f"s{i + 1}")]} for i in range(n - 1)}
    states[f"s{n - 1}"] = {"transitions": tail or []}
    return states


_GHOST = _gate("ghost")  # read by no state: never declared
_TRAP, _NO_EXIT, _SHADOW = "trap", "cycle-no-exit", "shadowed-edge"
_TIE, _BUDGET = "permanent-tie", "path-exceeds-budget"

# name -> (states, expected [(code, state)], options). Options: inputs,
# max_turns. A gated edge's `requires_context_keys` key is minted at its own
# state, so it is always fireable there; a `logic` read of "ghost" never is.
_LIVE_CASES = {
    "loop_with_a_gated_exit": (
        {
            "a": {"transitions": [_edge("b")]},
            "b": {"transitions": [_edge("a"), _edge("end", "k", priority=10)]},
            "end": {},
        },
        [],
        {},
    ),
    "self_loop_with_an_exit": (
        {
            "s": {"transitions": [_edge("s"), _edge("end", "k", priority=10)]},
            "end": {},
        },
        [],
        {},
    ),
    "self_loop_without_an_exit": (
        {
            "a": {"transitions": [_edge("t", "k"), _edge("end", "k", priority=200)]},
            "t": {"transitions": [_edge("t")]},
            "end": {},
        },
        [(_TRAP, "t")],
        {},
    ),
    "interlocking_cycles_are_one_trap": (
        {
            "a": {"transitions": [_edge("b", "k"), _edge("end", "k", priority=200)]},
            "b": {"transitions": [_edge("c")]},
            # "m", not "k": k is proven on every path to c, which would make this
            # edge unconditional and tie with c -> b (a permanent-tie, not the trap)
            "c": {"transitions": [_edge("b"), _edge("d", "m")]},
            "d": {"transitions": [_edge("c")]},
            "end": {},
        },
        [(_TRAP, "b")],
        {},
    ),
    "exit_gated_on_a_key_no_path_produces": (
        {
            "a": {"transitions": [_edge("b")]},
            "b": {"transitions": [_edge("c")]},
            "c": {"transitions": [_edge("b"), _edge("end", logic=_GHOST)]},
            "end": {},
        },
        [(_NO_EXIT, "b")],
        {},
    ),
    "the_same_exit_with_the_key_as_an_input": (
        {
            "a": {"transitions": [_edge("b")]},
            "b": {"transitions": [_edge("c")]},
            "c": {"transitions": [_edge("b"), _edge("end", logic=_GHOST)]},
            "end": {},
        },
        [],
        {"inputs": ("ghost",)},
    ),
    "exit_shadowed_by_an_unconditional_loop": (
        {
            "a": {"transitions": [_edge("b")]},
            "b": {
                "transitions": [_edge("b", priority=1), _edge("end", "k", priority=5)]
            },
            "end": {},
        },
        [(_SHADOW, "b"), (_NO_EXIT, "b")],
        {},
    ),
    "shadowed_edge_alone": (
        {
            "a": {"transitions": [_edge("x", priority=1), _edge("end", priority=2)]},
            "x": {"transitions": [_edge("end")]},
            "end": {},
        },
        [(_SHADOW, "a")],
        {},
    ),
    "equal_priority_edges_to_one_target_are_not_a_tie": (
        {"a": {"transitions": [_edge("end"), _edge("end")]}, "end": {}},
        [],
        {},
    ),
    "unconditional_edges_to_two_targets_tie_forever": (
        {
            "a": {"transitions": [_edge("x"), _edge("end")]},
            "x": {"transitions": [_edge("end")]},
            "end": {},
        },
        [(_TIE, "a")],
        {},
    ),
    "a_lower_ranked_gated_edge_means_no_permanent_tie": (
        {
            "a": {
                "transitions": [_edge("x", "k", priority=1), _edge("x"), _edge("end")]
            },
            "x": {"transitions": [_edge("end")]},
            "end": {},
        },
        [],
        {},
    ),
    # A lower-ranked edge whose gate reads a key declared nowhere can never win, so
    # it does not hide the tie of the two unconditional edges below it.
    "an_unsatisfiable_lower_ranked_edge_does_not_hide_the_tie": (
        {
            "a": {
                "transitions": [
                    _edge("x", logic=_gate("ghost"), priority=1),
                    _edge("x"),
                    _edge("end"),
                ]
            },
            "x": {"transitions": [_edge("end")]},
            "end": {},
        },
        [(_TIE, "a")],
        {},
    ),
    "chain_one_over_the_budget": (_chain(6), [(_BUDGET, "s0")], {"max_turns": 4}),
    "chain_exactly_at_the_budget": (_chain(6), [], {"max_turns": 5}),
    "a_loop_weighs_its_state_count": (
        {
            "a": {"transitions": [_edge("b")]},
            "b": {"transitions": [_edge("c"), _edge("end", "k", priority=10)]},
            "c": {"transitions": [_edge("b")]},
            "end": {},
        },
        [(_BUDGET, "a")],
        {"max_turns": 2},
    ),
    # An edge gated only on keys guaranteed on arrival (an input, or a key every
    # path proved) and with no `logic` always passes: it shadows and ties.
    "a_loop_gated_on_an_input_shadows_the_exit": (
        {
            "ask": {
                "transitions": [
                    _edge("ask", "topic", priority=1),
                    _edge("end", "answer", priority=2),
                ]
            },
            "end": {},
        },
        [(_SHADOW, "ask"), (_NO_EXIT, "ask")],
        {"inputs": ("topic",)},
    ),
    "the_same_loop_without_the_input_is_clean": (
        {
            "ask": {
                "transitions": [
                    _edge("ask", "topic", priority=1),
                    _edge("end", "answer", priority=2),
                ]
            },
            "end": {},
        },
        [],
        {},
    ),
    "a_loop_gated_on_a_key_every_path_proved_shadows_the_exit": (
        {
            "a": {"transitions": [_edge("b", "k")]},
            "b": {
                "transitions": [
                    _edge("b", "k", priority=1),
                    _edge("end", "j", priority=2),
                ]
            },
            "end": {},
        },
        [(_SHADOW, "b"), (_NO_EXIT, "b")],
        {},
    ),
    "a_key_proved_on_one_path_only_is_not_guaranteed": (
        {
            "a": {"transitions": [_edge("b", "k", priority=1), _edge("c", priority=2)]},
            "b": {"transitions": [_edge("d")]},
            "c": {"transitions": [_edge("d")]},
            "d": {
                "transitions": [
                    _edge("d", "k", priority=1),
                    _edge("end", "j", priority=2),
                ]
            },
            "end": {},
        },
        [],
        {},
    ),
    "a_gate_with_logic_stays_conditional_even_on_an_input": (
        {
            "ask": {
                "transitions": [
                    _edge("ask", "topic", logic=_gate("topic"), priority=1),
                    _edge("end", "answer", priority=2),
                ]
            },
            "end": {},
        },
        [],
        {"inputs": ("topic",)},
    ),
    "two_edges_gated_on_an_input_to_two_targets_tie_forever": (
        {
            "a": {"transitions": [_edge("x", "topic"), _edge("end", "topic")]},
            "x": {"transitions": [_edge("end")]},
            "end": {},
        },
        [(_TIE, "a")],
        {"inputs": ("topic",)},
    ),
}


def _liveness(states, options):
    return flow_analysis.analyze_liveness(
        _def(states),
        inputs=options.get("inputs", ()),
        max_turns=options.get("max_turns", 40),
    )


class TestAnalyzeLivenessTable:
    def test_exact_codes(self, subtests):
        for name in sorted(_LIVE_CASES):
            with subtests.test(name=name):
                states, expected, options = _LIVE_CASES[name]
                findings = _liveness(states, options)
                assert sorted((f.code, f.state) for f in findings) == sorted(expected)

    def test_every_code_has_a_case(self):
        codes = {c for _, expected, _ in _LIVE_CASES.values() for c, _ in expected}
        assert codes == {_TRAP, _NO_EXIT, _SHADOW, _TIE, _BUDGET}


# --------------------------------------------------------------
# Examples probe (read-only): G3 and G4 over every loadable example
# --------------------------------------------------------------


def _clean_examples():
    for path in sorted(glob.glob(str(_REPO / "examples/**/*.json"), recursive=True)):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        try:
            definition = FSMDefinition(**data)
        except Exception:
            continue
        if FSMValidator(data).validate().is_valid:
            yield str(Path(path).relative_to(_REPO)), definition
