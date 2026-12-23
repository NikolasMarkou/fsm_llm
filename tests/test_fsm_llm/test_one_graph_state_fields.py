"""Schema 5.0 and the arrival fields of a state (One Graph plan 31d45e86, step 3).

``State.set``, ``clear``, ``say``, ``result`` and ``origin`` are model-and-gates only here: the
loader judges them for every origin, the kind hooks and G3 understand them, G5 and V7 refuse
what a model may not write; `test_one_graph_effects.py` pins what the engine does with them.
"""

from __future__ import annotations

import json
from typing import Any, ClassVar

import pytest
from pydantic import ValidationError

from fsm_llm.constants import (
    RESERVED_CONTEXT_KEYS,
    RESERVED_PUBLIC_CONTEXT_KEYS,
)
from fsm_llm.core.definitions import (
    FSMDefinition,
    fsm_id_of,
)
from fsm_llm.core.definitions.limits import ARRIVAL_MAX_KEYS
from fsm_llm.core.definitions.schema import (
    SCHEMA_VERSION_DEFAULT,
)
from fsm_llm.core.state_kinds import kind_of
from fsm_llm.core.verify import FSMValidator
from fsm_llm.core.verify.executable import load_executable
from fsm_llm.synthesis.policy import SynthesisPolicy, check_policy
from tests.state_shapes import raw_state

_NEW_FIELDS = ("set", "clear", "result", "origin")


def _definition(
    start: dict[str, Any] | None = None,
    end: dict[str, Any] | None = None,
    **top: Any,
) -> dict[str, Any]:
    """A two-state definition; `start` and `end` add fields to the states.

    A state that gets `say` has no `response_instructions` (two reply sources are refused)."""
    data = {
        "name": "Pin",
        "description": "d",
        "initial_state": "a",
        **top,
        "states": {
            "a": raw_state(
                {
                    "id": "a",
                    "description": "a",
                    "purpose": "p",
                    "response_instructions": "hi",
                    "transitions": [
                        {"target_state": "b", "description": "go", "priority": 10}
                    ],
                    **(start or {}),
                }
            ),
            "b": raw_state(
                {
                    "id": "b",
                    "description": "b",
                    "purpose": "p",
                    "response_instructions": "bye",
                    **(end or {}),
                }
            ),
        },
    }
    for state in data["states"].values():
        if "say" in state["conversation"]:
            state["conversation"].pop("response_instructions", None)
    return data


def _refused(data: dict[str, Any]) -> str:
    """The loader refuses `data`, so does `FSMValidator` (never stricter, never laxer)."""
    with pytest.raises(ValidationError) as caught:
        FSMDefinition(**data)
    assert FSMValidator(data).validate().is_valid is False
    return str(caught.value)


class TestTheFieldsLoad:
    def test_a_state_without_them_has_every_field_at_none(self):
        state = FSMDefinition(**_definition()).states["a"]
        assert [getattr(state, name) for name in _NEW_FIELDS] == [None] * 4

    def test_none_of_them_is_a_state_kind(self):
        state = FSMDefinition(
            **_definition(start={"set": {"n": 1}, "say": "x", "clear": ["y"]})
        ).states["a"]
        assert kind_of(state).name == "conversation" and state.kind == "conversation"

    def test_a_removed_or_misspelt_result_keyword_raises(self):
        _refused(_definition(end={"result": {"state": "ok"}}))

    def test_an_empty_say_and_an_overlong_say_are_refused(self):
        _refused(_definition(end={"say": ""}))
        _refused(_definition(end={"say": "x" * 5001}))
        assert FSMDefinition(**_definition(end={"say": "x" * 5000}))

    def test_a_set_or_clear_with_too_many_keys_is_refused(self):
        many = {f"k{i}": i for i in range(ARRIVAL_MAX_KEYS + 1)}
        _refused(_definition(start={"set": many}))
        _refused(_definition(start={"clear": list(many)}))
        fits = dict(list(many.items())[:ARRIVAL_MAX_KEYS])
        assert FSMDefinition(**_definition(start={"set": fits, "clear": list(fits)}))


class TestResultIsTerminalOnly:
    def test_a_result_on_a_state_with_transitions_is_refused(self):
        message = _refused(_definition(start={"result": {"status": "ok"}}))
        assert "terminal" in message


class TestNamesAreValidated:
    def test_agent_trace_is_the_one_framework_key_a_set_may_write(self):
        """plan 984b4c50 D-005: an agent graph builds its trace entries with `obj`; a `clear` and
        a result key still refuse the name, and the model-origin gates refuse both (below)."""
        assert FSMDefinition(**_definition(start={"set": {"agent_trace": []}}))
        assert "public key names" in _refused(
            _definition(start={"clear": ["agent_trace"]})
        )
        assert "public key names" in _refused(
            _definition(start={"set": {"agent_trace": [], "_hidden": 1}})
        )

    def test_every_reserved_name_is_refused_as_a_set_key(self):
        for name in RESERVED_CONTEXT_KEYS | RESERVED_PUBLIC_CONTEXT_KEYS:
            _refused(_definition(start={"set": {name: 1}}))

    def test_a_duplicate_clear_entry_is_refused(self):
        assert "more than once" in _refused(_definition(start={"clear": ["x", "x"]}))


class TestSetExpressionsAreValidated:
    def test_an_unknown_operator_is_refused(self):
        message = _refused(_definition(start={"set": {"n": {"bogus": [1]}}}))
        assert "Unsupported JsonLogic operator" in message

    def test_a_malformed_expression_is_refused(self):
        _refused(_definition(start={"set": {"n": {}}}))
        _refused(_definition(start={"set": {"n": {"+": [1, 2], "-": [1, 2]}}}))

    def test_an_over_deep_expression_is_refused(self):
        expression: Any = 1
        for _ in range(60):
            expression = {"+": [expression, 1]}
        assert "depth" in _refused(_definition(start={"set": {"n": expression}}))


class TestAForgedGrantCannotBeSet:
    """`set: {"_approval_granted": true}` must not load, for any origin, by any door."""

    FORGED: ClassVar[dict[str, Any]] = {"set": {"_approval_granted": True}}

    def test_the_loader_refuses_it(self):
        _refused(_definition(start=self.FORGED))

    def test_a_clear_of_it_is_refused_too(self):
        _refused(_definition(start={"clear": ["_approval_granted"]}))

    def test_the_file_loader_and_api_refuse_it(self, tmp_path):
        from fsm_llm import API

        path = tmp_path / "forged.json"
        path.write_text(json.dumps(_definition(start=self.FORGED)), encoding="utf-8")
        with pytest.raises(Exception, match="public key names"):
            API.from_file(str(path), model="m")


class TestTheIdentityOfADefinitionWithoutTheFields:
    # Recorded on the PARENT commit (default version 4.4) with `_definition()`: an omitted
    # version keeps its id across the bump to 5.0, an explicit "4.4" moves (BREAKING), an
    # explicit older one never moved.
    OMITTED = "fsm_Pin_efa298c1"
    DIGEST = "abfe511108451a9508d6c20003f50a17d1a7152326cc1db5d06606ff5cf1575f"

    def test_the_default_spelled_out_is_the_omitted_id(self):
        assert SCHEMA_VERSION_DEFAULT == "6.0"
        explicit = FSMDefinition(**_definition(version="6.0"))
        assert fsm_id_of(explicit) == self.OMITTED


class TestModelOriginGates:
    def test_origin_is_refused_by_g5_and_by_v7(self):
        data = _definition(start={"origin": "expander.x"})
        assert [f.code for f in check_policy(data, SynthesisPolicy())] == ["origin-set"]
        document = {
            "schema": "fsm-llm/executable",
            "schema_version": "2.0",
            "id": "o",
            "body": {"fsm": data},
        }
        _, model = load_executable(document, origin="model", allow={})
        assert any("sets an origin" in m for m in model.errors), model.errors
        _, operator = load_executable(document, origin="operator")
        assert not any(m.startswith("[model]") for m in operator.errors)
