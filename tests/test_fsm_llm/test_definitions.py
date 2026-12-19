"""Definition-model behaviour: history summary, not-found error, entity coercer, version and session docs."""

from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from fsm_llm.core.definitions import FieldExtractionConfig, FSMDefinition, FSMError
from fsm_llm.core.definitions.schema import _models_in
from fsm_llm.core.loaders import load_fsm_definition
from tests.test_fsm_llm.support import _a2026_09_22_api, _fsm


class TestStep7HistorySizeZeroSummary:
    """P1-2: ``max_history_size=0`` digests exchanges before clearing them."""


class TestStep7FSMDefinitionNotFoundError:
    """Typed error for the registry-less id branch of ``load_fsm_definition``."""

    def test_id_branch_raises_typed_error_that_is_fsm_and_value_error(self):
        from fsm_llm import FSMDefinitionNotFoundError

        with pytest.raises(FSMDefinitionNotFoundError) as exc:
            load_fsm_definition("no-such-id")
        err = exc.value
        assert isinstance(err, FSMError)
        assert isinstance(err, ValueError)
        assert err.fsm_id == "no-such-id"
        msg = str(err)
        assert "Unknown FSM ID" in msg
        assert "no FSM registry" in msg
        assert "'no-such-id'" in msg

    def test_error_pickles_with_its_attributes(self):
        import pickle

        from fsm_llm.core.definitions import FSMDefinitionNotFoundError

        err = FSMDefinitionNotFoundError("abc123")
        clone = pickle.loads(pickle.dumps(err))
        assert type(clone) is FSMDefinitionNotFoundError
        assert str(clone) == str(err)
        assert clone.fsm_id == "abc123"
        assert clone.details == {"fsm_id": "abc123"}

    def test_api_loader_fallback_raises_the_typed_error(self):
        from fsm_llm.core.definitions import FSMDefinitionNotFoundError

        api = _a2026_09_22_api()
        with pytest.raises(FSMDefinitionNotFoundError):
            api.fsm_manager.fsm_loader("evicted-content-hash")


class TestStep7SharedEntityCoercer:
    """Both entity validators delegate to one module-level coercer."""


def _with_rules(rules: dict[str, Any]) -> dict[str, Any]:
    data = _fsm()
    data["states"]["a"]["field_extractions"] = [
        {
            "field_name": "age",
            "field_type": "int",
            "extraction_instructions": "the age",
            "validation_rules": rules,
        }
    ]
    return data


class TestValidationRuleBoundsAreTypedAtLoad:
    """F-DV-02: a mistyped min_value / max_value no longer disables the check."""

    def test_a_non_numeric_bound_is_refused(self, subtests):
        for key in ["min_value", "max_value"]:
            for bad in ["eighteen", None, True, [1], {"x": 1}, "nan"]:
                with subtests.test(key=key, bad=bad):
                    with pytest.raises(ValueError, match=key):
                        FieldExtractionConfig(
                            field_name="age",
                            extraction_instructions="the age",
                            validation_rules={key: bad},
                        )


class TestFSMInstancePersonaDefault:
    """F-DV-10: a bare FSMInstance must not out-rank the definition's persona
    (``prompts`` reads ``instance.persona or fsm_definition.persona``)."""


_REPO = Path(__file__).resolve().parents[2]


# The ids of the 14 example FSMs, computed with this rule over the models
# of e1f63a9 (the iteration-1 close, before `completion` existed): the
# same ids as at HEAD, so the fields this plan added changed none.
#
# Plan 9013b0e3 D-004 re-pinned seven of them (the examples that declare
# `"version": "4.1"` explicitly: classified_transitions x2, smart_helpdesk x2,
# adaptive_quiz, math_tutor, order_processing): the default moved to 4.2, so
# an explicit "4.1" is no longer a default and `version` is now hashed. The
# other seven (six declare "3.0", one omits `version`) kept their ids.
_E1F63A9_IDS: dict[str, str] = {
    "examples/advanced/yoga_instructions/fsm.json": (
        "fsm_Adaptive Yoga Instruction_bb1015b5"
    ),
    "examples/basic/form_filling/fsm.json": "fsm_Form Filling FSM_fbe5e0cc",
    "examples/basic/multi_turn_extraction/fsm.json": (
        "fsm_MultiTurnExtraction_d84a9e85"
    ),
    "examples/basic/simple_greeting/fsm.json": "fsm_Simple Greeting FSM_51af6495",
    # Re-pinned on purpose: plan 2026-12-02T201646-fbd481b2 D-006 reworked this
    # example with a per-state classification gate (was ..._aae22383), and step 6.1
    # (D-009) made its reply instructions read the stored story_intent (was ..._dea5138d), and
    # step 7.1 (pass 2) told each user_* field extraction to stay unset on a question (was
    # ..._7a753bde), and step 8.1 (pass 3) reworded them to fill the key from a view stated
    # beside a question and leave it unset only when the message states none (was ..._bb59f4e2).
    "examples/basic/story_time/fsm.json": (
        "fsm_Three Little Pigs Interactive Story_93b8703f"
    ),
    "examples/classification/classified_transitions/fsm.json": (
        "fsm_Classified Transitions Demo_1eea499b"
    ),
    "examples/classification/classified_transitions/fsm_manual.json": (
        "fsm_Classified Transitions Manual Mode_6f84fe4f"
    ),
    "examples/classification/smart_helpdesk/fsm_account.json": (
        "fsm_account_management_flow_95ee2191"
    ),
    "examples/classification/smart_helpdesk/fsm_troubleshooting.json": (
        "fsm_troubleshooting_flow_60018c91"
    ),
    "examples/intermediate/adaptive_quiz/fsm.json": "fsm_adaptive_quiz_cb228ef9",
    "examples/intermediate/book_recommendation/fsm.json": (
        "fsm_Book Recommendation System_1bd2d04b"
    ),
    "examples/intermediate/product_recommendation/fsm.json": (
        "fsm_Product Recommendation System_5f2f95d5"
    ),
    "examples/reasoning/math_tutor/fsm.json": "fsm_math_tutor_09bfbec2",
    "examples/workflows/order_processing/fsm_order_form.json": (
        "fsm_order_form_24b14bf2"
    ),
}


class TestFsmIdIgnoresDefaults:
    """Review area 2, concern 3 (D-030): the id hashed the full dump, so
    every optional field added to the models (``completion``) re-ided every
    FSM. It now hashes ``model_dump(exclude_defaults=True)``."""


def _nested(depth: int, leaf: Any = "a") -> Any:
    node = leaf
    for _ in range(depth):
        node = [node]
    return node


def _fsm_with_data_list(data: Any) -> dict[str, Any]:
    """An FSM whose only condition tests a key against a (free-form) data list."""
    return {
        "name": "t",
        "description": "d",
        "initial_state": "a",
        "states": {
            "a": {
                "id": "a",
                "description": "a",
                "purpose": "p",
                "transitions": [
                    {
                        "target_state": "b",
                        "description": "go",
                        "conditions": [
                            {
                                "description": "in the list",
                                "logic": {"in": [{"var": "k"}, data]},
                            }
                        ],
                    }
                ],
            },
            "b": {"id": "b", "description": "b", "purpose": "p"},
        },
    }


class _Model(BaseModel):
    n: int = 0


def _recursive_models_in(value: Any) -> list[BaseModel]:
    """The recursive walk `_models_in` replaced (plan 8525c797, step 9): the reference."""
    if isinstance(value, BaseModel):
        return [value]
    if isinstance(value, (list, tuple)):
        return [m for item in value for m in _recursive_models_in(item)]
    if isinstance(value, dict):
        return [m for item in value.values() for m in _recursive_models_in(item)]
    return []


def _random_tree(rng: random.Random, depth: int) -> Any:
    """A seeded random tree of lists, tuples, dicts, models and plain leaves, no shared node."""
    kind = rng.randrange(7) if depth > 0 else rng.randrange(3)
    if kind == 0:
        return _Model(n=rng.randrange(100))
    if kind == 1:
        return rng.choice(["x", "{{v}}", 7, None, 1.5, True])
    if kind == 2:
        return _Model(n=rng.randrange(100)) if rng.random() < 0.5 else "leaf"
    width = rng.randrange(4)
    items = [_random_tree(rng, depth - 1) for _ in range(width)]
    if kind in (3, 4):
        return items
    if kind == 5:
        return tuple(items)
    return {f"k{i}": item for i, item in enumerate(items)}


class TestDeeplyNestedDataNeverRaisesRecursionError:
    """A condition's data list is free-form and not depth-checked (D-014 of plan 8a03483a), so
    the walks over a loaded definition must not recurse (plan 8525c797, step 9)."""

    _DEPTH = 2 * sys.getrecursionlimit()

    def test_a_data_list_twice_the_recursion_limit_deep_loads(self):
        definition = FSMDefinition(**_fsm_with_data_list(_nested(self._DEPTH)))

        assert definition.initial_state == "a"

    def test_the_iterative_walk_equals_the_recursive_one_on_shallow_trees(
        self, subtests
    ):
        for seed in range(40):
            with subtests.test(seed=seed):
                tree = _random_tree(random.Random(seed), depth=5)

                assert [id(m) for m in _models_in(tree)] == [
                    id(m) for m in _recursive_models_in(tree)
                ]
