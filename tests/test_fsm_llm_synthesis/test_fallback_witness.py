"""
Tests for the best-effort witness of an edge outside the G6a fragment (plan
51fde95b D-027, part 4b): it fills ``edge_witnesses(best_effort=True)`` for
``happy_path`` and never decides anything G6a reports.
"""

from typing import Any

from fsm_llm.core.definitions import FSMContext, FSMDefinition
from fsm_llm.core.transition_evaluator import TransitionEvaluator
from fsm_llm.synthesis import dryrun
from fsm_llm.synthesis.dryrun import analyze_dryrun, edge_witnesses

from .test_dryrun import _edge, _field, _fsm, _fuzz_case, _state, _var

SUM = {">": [{"+": [_var("a"), _var("b")]}, 10]}
AB = {">": [_var("a"), _var("b")]}


def _ask(logic: Any, kind: str = "int", names=("a", "b"), **extra: Any):
    return _fsm(
        _state(
            "ask",
            [_edge("done", logic, requires=names)],
            field_extractions=[_field(n, kind) for n in names],
            **extra,
        ),
        _state("done"),
    )


def _opens(definition: FSMDefinition, found: dict[str, Any] | None) -> bool:
    state = definition.states["ask"]
    result = TransitionEvaluator().evaluate_transitions(
        state, FSMContext(data=found or {})
    )
    return result.deterministic_transition == "done"


class TestWhatTheFallbackDoesNotDo:
    def test_a_computed_key_name_is_unknown(self):
        gate = {"==": [{"var": {"cat": ["a", "b"]}}, 1]}
        definition = _fsm(_state("ask", [_edge("done", gate)]), _state("done"))
        assert edge_witnesses(definition, best_effort=True)["ask"] == {0: None}

    def test_g6a_never_reads_the_fallback(self, monkeypatch):
        def boom(*args: Any, **kw: Any):
            raise AssertionError("G6a consulted the fallback")

        monkeypatch.setattr(dryrun, "fallback_witness", boom)
        bools = _ask(SUM, "bool")  # unknown to G6a, truly unfireable: no finding
        assert analyze_dryrun(bools) == []
        assert analyze_dryrun(_ask(AB)) == []
        for seed in range(40):  # the fuzz set: G6a never reaches the fallback
            try:
                definition = _fuzz_case(seed)[0]
            except ValueError:  # a random case the loader refuses
                continue
            analyze_dryrun(definition)


class TestTheSearchIsBoundedAsAWhole:
    """Plan 51fde95b D-050: one evaluation budget per call, never a clock."""

    @staticmethod
    def _hostile(states: int = 12, edges: int = 5):
        names = [f"s{i}" for i in range(states)] + ["done"]
        out = []
        for i in range(states):
            keys = [_var(f"k{i}_{j}") for j in range(3)]
            never = {
                "and": [
                    {">": [{"*": [{"+": [*keys, 7, 11, 13]}, 0]}, 10]},
                    {"<": [keys[0], keys[1]]},
                ]
            }
            out.append(
                _state(
                    names[i],
                    [_edge(names[i + 1], never, priority=100 + n) for n in range(edges)]
                    + [_edge(names[i + 1], None, priority=900)],
                    field_extractions=[_field(f"k{i}_{j}", "int") for j in range(3)],
                )
            )
        return _fsm(*out, _state("done"))

    def test_a_hostile_definition_spends_at_most_the_budget(self, monkeypatch):
        tried = []
        real = dryrun.TransitionEvaluator.evaluate_transitions

        def count(self, state, context):
            tried.append(1)
            return real(self, state, context)

        monkeypatch.setattr(dryrun.TransitionEvaluator, "evaluate_transitions", count)
        definition = self._hostile()
        tried.clear()
        edge_witnesses(definition)
        plain = len(tried)
        tried.clear()
        edge_witnesses(definition, best_effort=True)
        assert len(tried) - plain <= 2 * dryrun.MAX_ASSIGNMENTS
