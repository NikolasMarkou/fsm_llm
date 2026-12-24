"""Definition-model behaviour: history summary, not-found error, entity coercer, version and session docs."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from fsm_llm.core.definitions import FieldExtractionConfig, FSMDefinition, FSMError
from fsm_llm.core.loaders import load_fsm_definition
from tests.test_fsm_llm.support import _a2026_09_22_api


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


_REPO = Path(__file__).resolve().parents[2]


# The ids of the 14 example FSMs, computed with this rule over the models
# of e1f63a9 (the iteration-1 close, before `completion` existed): the
# same ids as at HEAD, so the fields this plan added changed none.
#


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
                "conversation": {
                    "purpose": "p",
                },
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
            "b": {
                "id": "b",
                "description": "b",
                "conversation": {
                    "purpose": "p",
                },
            },
        },
    }


class _Model(BaseModel):
    n: int = 0


class TestDeeplyNestedDataNeverRaisesRecursionError:
    """A condition's data list is free-form and not depth-checked (D-014 of plan 8a03483a), so
    the walks over a loaded definition must not recurse (plan 8525c797, step 9)."""

    _DEPTH = 2 * sys.getrecursionlimit()

    def test_a_data_list_twice_the_recursion_limit_deep_loads(self):
        definition = FSMDefinition(**_fsm_with_data_list(_nested(self._DEPTH)))

        assert definition.initial_state == "a"
