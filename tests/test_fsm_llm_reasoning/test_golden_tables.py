"""Golden hashes of the reasoning FSM definitions and strategy tables.

Captured from the code before the prompt sentences, the per-state ``id`` and the
strategy tables were generated from one place (plan 5980fbb7 step 18). A hash
that moves means a prompt, an alias, a description, a merged key or the solution
order changed: update it only on purpose.
"""

from __future__ import annotations

import hashlib
import json

import pytest

from fsm_llm.reasoning.constants import ContextKeys, ReasoningType
from fsm_llm.reasoning.solving import final_solution
from fsm_llm.reasoning.strategy_files import (
    FSM_NAMES,
    STRATEGY_ORDER,
    load_fsm,
    solution_keys,
    strategy_facts,
)
from fsm_llm.reasoning.utilities import (
    get_available_reasoning_types,
    map_reasoning_type,
)

# Every key the strategy table knew an alias for, plus case, space and unknown probes.
_ALIAS_PROBES = (
    *"analytical deductive inductive creative critical hybrid simple_calculator "
    "abductive analogical arithmetic calculation math calculator compute numeric "
    "analyze analysis deduce deduction logic logical syllogism induce induction "
    "pattern observation generalize create innovation innovative brainstorm "
    "divergent critique evaluation evaluate assessment judge mixed combined multi "
    "explain explanation hypothesis abduction diagnose analogy comparison compare "
    "similar".split(),
    "direct computation",
    "direct calculation",
    "  Deductive ",
    "MATH",
    "no such type",
    "",
)

_GOLDEN_FSMS = {
    # Re-baselined on purpose (D-031 of plan baa37f40, step 15): `execute_reasoning` is a `call`
    # state with `choose`, `reasoning_push_pending` left `handler_only_keys`; the 51fde95b D-052
    # re-baseline (calculator keys in `handler_only_keys`) is inside it. Re-baselined again on
    # purpose (D-043 of plan baa37f40, step 27.1): `preferred_reasoning_type` is handler-only.
    # Re-baselined on purpose (D-017 of plan e2f26d0e, step 6.4): the classifier, the choice
    # and the validator are `call` states and the arrival fields replace the engine's handlers.
    "orchestrator": "4816b3cfd43cc7167d5547ed4557ebd91fd90f7b3837bea1e3ee6fb2165abce7",
    # Re-baselined on purpose (D-019 of plan baa37f40, step 5b): `recommend_strategy` classifies
    # through the nine closed intents; `test_classifier_intents` pins the file to its derivation.
    "classifier": "fe187a5446ca7564f7de07a9335169ff24c3de91b2f2ceee94818cff69bc29a5",
    "simple_calculator": "d67e6e9c33e011a3db7973d82cc7c1b5578ea57a917ab3faf93220e5c3a181b3",
    # The eight chat strategies below were re-baselined on purpose (D-048 of plan 276ef57a, step 22):
    # every state declares a `context_scope`, so a 27b run no longer crosses the 30000 character
    # prompt cap; `test_strategy_scopes.py` pins the rule. `analytical` and `critical` moved again
    # on purpose (D-080 of plan 276ef57a, step 20.1): five read keys the instruction text names
    # (`relationships`; `claims` and `arguments` twice), nothing else of the two files.
    "analytical": "40b99a13a5f5ce1d163db5cc8230459b33b4685b486b0676e1ce03d9dfa0c73d",
    "deductive": "94ecc6033ef81eedca21b3ecb4e354a7cbfe8f221a9e9f20546af1f0b62f063e",
    "inductive": "55202c340bb82bccadd650a3433137104c9d144866a04c79cfc4dc105a0fb982",
    "abductive": "88cffc0f689085aa458e43682e30347e4e89f00700c5c81eb31472f9e4adfe15",
    "analogical": "460c17cab80123a9ac4633233768d32788f3d9855225530eae194a4abcd7dd3e",
    "creative": "846bf70709cd60ece55405ad4341789f4ccbc7f38355de5b83cd9f7b95f6a3ab",
    "critical": "0e47f00e8b8f4bb463dc2e2839bc649f8798f45ec585478e7b4c3397ec8b9c82",
    "hybrid": "a5b7bcd5588b1bfb8b942af084744249985ef90381e4ce559b532484679ce0fd",
}
_GOLDEN_TABLES = {
    "enum": "31951ae8800944462c4c7a9694df81db56fd68dddf414125bf6fef0b4353561d",
    "fsm_registry_keys": "dfd445d472c78bb0f4fb0202001cf5029c4302154c3dd1c3b5fc7457c05c7829",
    "aliases": "553514a177ee4c9459754fae261202c64e49a4a0fc6c35a7398ff8da5ec1153a",
    "descriptions": "d96fb4b12d07b85ed0c9c1d24f597e07aef08f373d468a0c0c3e05351118099f",
    # The three merge tables went with `merge_reasoning_results` (D-031); the keys a strategy
    # returns are its `results` map, which `settle` merges (`test_call_settle`), and this one
    # table pins them.
    "results_maps": "eb887e6e853ef3d13671574b49f5f6fd8e0f10e3fe0ce0ad4fda1f2e59ba2f78",
    "solution_order": "d036c8b670b52e7a851e527724decf1ddffbac72a3f894cdbffef1e6ebc1132f",
}


def _hash(value: object) -> str:
    text = json.dumps(value, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _results_maps() -> dict[str, dict[str, str]]:
    """Each strategy's parent key to child key map, the keys a call state merges on its pop."""
    return {name: strategy_facts(name)["results"] for name in STRATEGY_ORDER}


def _solution_order() -> list[str]:
    """The keys ``extract_final_solution`` reads, in the order it reads them."""
    context = {
        key: f"answer:{key}"
        for key in vars(ContextKeys).values()
        if isinstance(key, str)
    }
    order = []
    for _ in range(len(context)):
        answer = final_solution(
            context,
            (
                ContextKeys.FINAL_SOLUTION,
                ContextKeys.PROPOSED_SOLUTION,
                *solution_keys(),
            ),
        )
        if not answer.startswith("answer:"):
            break
        key = answer.removeprefix("answer:")
        order.append(key)
        del context[key]
    return order


def _tables() -> dict[str, object]:
    return {
        "enum": [(m.name, m.value) for m in ReasoningType],
        "fsm_registry_keys": list(FSM_NAMES),
        "aliases": {p: map_reasoning_type(p) for p in _ALIAS_PROBES},
        "descriptions": list(get_available_reasoning_types().items()),
        "results_maps": _results_maps(),
        "solution_order": _solution_order(),
    }


@pytest.mark.parametrize("name", sorted(_GOLDEN_FSMS))
def test_fsm_definition_is_byte_identical(name):
    assert _hash(load_fsm(name)) == _GOLDEN_FSMS[name]


@pytest.mark.parametrize("name", sorted(_GOLDEN_TABLES))
def test_strategy_table_is_identical(name):
    assert _hash(_tables()[name]) == _GOLDEN_TABLES[name]


def test_solution_order_starts_final_proposed_calculation():
    order = _solution_order()
    assert order[:3] == [
        ContextKeys.FINAL_SOLUTION,
        ContextKeys.PROPOSED_SOLUTION,
        ContextKeys.CALCULATION_RESULT,
    ]
    assert len(order) == 11


def test_every_reasoning_type_has_an_fsm_a_description_and_an_alias():
    types = {t.value for t in ReasoningType}
    assert types <= set(FSM_NAMES)
    assert types == set(get_available_reasoning_types())
    assert all(map_reasoning_type(t) == t for t in types)


class TestOneStrategyTable:
    """F-RE-02, F-RE-03, F-RE-07: tables derive from one registry."""

    def test_strategies_cover_exactly_the_enum(self):
        assert set(STRATEGY_ORDER) == {t.value for t in ReasoningType}

    def test_every_state_id_is_its_key(self):
        for name in FSM_NAMES:
            fsm = load_fsm(name)
            assert all(s["id"] == key for key, s in fsm["states"].items())

    def test_load_fsm_returns_a_copy_and_names_the_missing(self):
        copy = load_fsm("orchestrator")
        copy["states"].clear()
        assert load_fsm("orchestrator")["states"]
        with pytest.raises(KeyError, match="nope"):
            load_fsm("nope")
