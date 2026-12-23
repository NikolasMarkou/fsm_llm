"""The template expander: ``$`` and ``$each``, bounds, origin, identity and the load wiring
(One Graph plan 984b4c50, step 5, D-004 and D-007).

A template is an FSM document with a top-level ``template`` header. ``expand_document`` evaluates
``{"$": expr}`` and ``{"$each": ...}`` at load, before ``FSMDefinition`` validation, and stamps
``origin`` on every state. A document with no header is returned untouched, so no existing
``fsm_id`` moves.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from fsm_llm import API
from fsm_llm.core.definitions import FSMError
from fsm_llm.core.definitions.expand import (
    EXPANSION_CODES,
    ExpansionError,
    expand_document,
    template_syntax_found,
)
from fsm_llm.core.loaders import load_fsm_from_file
from fsm_llm.core.verify import FSMValidator
from fsm_llm.core.verify.check import check_fsm
from fsm_llm.core.verify.executable import load_executable
from fsm_llm.core.verify.validator import validate_fsm_from_file
from fsm_llm.synthesis.policy import SynthesisPolicy, check_policy
from fsm_llm.testing import ScriptedLLM
from tests.state_shapes import raw_state

REPO = Path(__file__).resolve().parents[2]


def _var(name: str) -> dict[str, Any]:
    return {"var": name}


def _state(state_id: str, **fields: Any) -> dict[str, Any]:
    return raw_state(
        {
            "id": state_id,
            "description": state_id,
            "purpose": state_id,
            "response_instructions": "",
            **fields,
        }
    )


def _template(
    states: dict[str, Any], options: dict[str, Any] | None = None, **top: Any
) -> dict[str, Any]:
    return {
        "template": {"id": "demo", "options": options if options is not None else {}},
        "name": "Expanded",
        "description": "d",
        "initial_state": "start",
        **top,
        "states": states,
    }


def _use_states(tools: Any = None) -> dict[str, Any]:
    """The react-like graph: `start` picks a tool by a gate, `use_<tool>` records and ends.

    The tool names come from the option `tools`: one `$each` splices the edges of `start`
    (a list position), a second generates the `use_<tool>` states (an object position)."""
    return {
        "start": _state(
            "start",
            transitions=[
                {
                    "$each": {
                        "over": _var("options.tools"),
                        "as": "tool",
                        "index": "i",
                        "do": {
                            "target_state": {"$": {"cat": ["use_", _var("tool")]}},
                            "description": {"$": {"cat": ["run ", _var("tool")]}},
                            "priority": {"$": {"+": [_var("i"), 1]}},
                            "conditions": [
                                {
                                    "description": "the picked tool",
                                    "requires_context_keys": ["pick"],
                                    "logic": {
                                        "==": [_var("pick"), {"$": _var("tool")}]
                                    },
                                }
                            ],
                        },
                    }
                },
                {"target_state": "done", "description": "none picked", "priority": 100},
            ],
        ),
        "done": _state("done", say="done"),
        "$each": {
            "over": _var("options.tools"),
            "as": "tool",
            "do": {
                "$key": {"cat": ["use_", _var("tool")]},
                "$value": _state(
                    "unused",
                    **{
                        "id": {"$": {"cat": ["use_", _var("tool")]}},
                        "set": {"used": {"$": _var("tool")}},
                        "transitions": [
                            {"target_state": "done", "description": "back"},
                        ],
                    },
                ),
            },
        },
    }


def _react_like(tools: list[str] | None = None) -> dict[str, Any]:
    states = _use_states()
    states["done"]["conversation"].pop("response_instructions")
    return _template(states, {"tools": tools if tools is not None else ["a", "b"]})


def _code(call: Any) -> str:
    with pytest.raises(ExpansionError) as info:
        call()
    assert info.value.code in EXPANSION_CODES
    return info.value.code


# ---------------------------------------------------------------- `$`


class TestDollar:
    def test_an_undeclared_caller_option_is_refused(self):
        doc = _template({"start": _state("start")}, {"n": 3})
        assert _code(lambda: expand_document(doc, {"typo": 1})) == "unknown_option"

    def test_an_unbound_option_read_is_refused_not_none(self):
        doc = _template(
            {"start": _state("start", description={"$": _var("options.missing")})},
            {"n": 3},
        )
        assert _code(lambda: expand_document(doc)) == "unbound_option"

    def test_an_option_set_to_null_is_bound(self):
        doc = _template(
            {"start": _state("start", description={"$": _var("options.n")})},
            {"n": None},
        )
        assert expand_document(doc)["states"]["start"]["description"] is None

    def test_a_dollar_node_with_another_key_is_refused(self):
        doc = _template({"start": _state("start", description={"$": 1, "x": 2})})
        assert _code(lambda: expand_document(doc)) == "reserved_key"

    def test_an_operator_off_the_allow_list_is_refused(self):
        doc = _template({"start": _state("start", description={"$": {"now": []}})})
        assert _code(lambda: expand_document(doc)) == "bad_expression"

    def test_a_failing_operator_is_refused_not_raised_raw(self):
        doc = _template({"start": _state("start", description={"$": {"/": [1, 0]}})})
        assert _code(lambda: expand_document(doc)) == "bad_expression"

    def test_a_value_that_is_not_json_is_refused(self):
        # the `+` of two huge floats overflows to inf, which JSON cannot hold
        doc = _template(
            {"start": _state("start", description={"$": {"*": [1e308, 1e308]}})}
        )
        assert _code(lambda: expand_document(doc)) == "non_json"


# ---------------------------------------------------------------- `$each`


class TestEach:
    def test_a_key_produced_twice_is_refused(self):
        spec = {"over": ["k", "k"], "as": "n", "do": {"$key": _var("n"), "$value": 1}}
        doc = _template({"start": _state("start", **{"$each": spec})})
        assert _code(lambda: expand_document(doc)) == "duplicate_key"

    def test_an_empty_list_splices_nothing(self):
        doc = _template(
            {
                "start": _state(
                    "start", k=[1, {"$each": {"over": [], "as": "x", "do": 2}}]
                )
            }
        )
        assert expand_document(doc)["states"]["start"]["k"] == [1]

    def test_an_object_each_key_must_be_a_non_empty_string(self):
        spec = {"over": [1], "as": "n", "do": {"$key": _var("n"), "$value": 1}}
        doc = _template({"start": _state("start", **{"$each": spec})})
        assert _code(lambda: expand_document(doc)) == "bad_each"


# ---------------------------------------------------------------- reserved keys


class TestReservedKeys:
    def test_the_error_names_the_key_capped(self):
        doc = _template({"start": _state("start", where={"$" + "k" * 500: 1})})
        with pytest.raises(ExpansionError) as info:
            expand_document(doc)
        assert len(str(info.value)) < 200


# ---------------------------------------------------------------- the header


class TestHeader:
    def test_the_error_is_an_fsm_error_and_a_value_error(self):
        with pytest.raises(FSMError):
            expand_document(_template({}, {}) | {"template": 5})
        with pytest.raises(ValueError):
            expand_document(_template({}, {}) | {"template": 5})


# ---------------------------------------------------------------- bounds


class TestBounds:
    def test_a_list_past_the_item_bound_is_refused(self):
        doc = _template(
            {
                "start": _state(
                    "start",
                    k=[{"$each": {"over": list(range(257)), "as": "x", "do": 1}}],
                )
            }
        )
        assert _code(lambda: expand_document(doc)) == "too_many_items"

    def test_a_deep_options_value_is_refused_without_recursion_error(self):
        node: Any = 1
        for _ in range(100_000):
            node = {"k": node}
        doc = _template({"start": _state("start")}, {"deep": node})
        assert _code(lambda: expand_document(doc)) == "too_deep"

    def test_a_deep_dollar_value_is_refused(self):
        deep: Any = 1
        for _ in range(500):
            deep = [deep]
        doc = _template({"start": _state("start", v={"$": deep})})
        assert _code(lambda: expand_document(doc)) == "too_deep"


# ---------------------------------------------------------------- origin and identity


# ---------------------------------------------------------------- documents with no template


#: shipped plain documents (no ``template`` header): the strategy files of ``reasoning`` hold their FSM in
#: ``body.fsm``. The static graph twins of react and reflexion that pinned this rule before plan b6b24aef
#: became templates (``tests/fixtures/graph_templates/``).
_PLAIN = ("analytical", "deductive", "critical", "classifier")


# ---------------------------------------------------------------- the load pipeline


class TestLoadPipeline:
    def _file(self, tmp_path, doc: dict[str, Any] | None = None) -> str:
        path = tmp_path / "template.json"
        path.write_text(json.dumps(doc or _react_like()), encoding="utf-8")
        return str(path)

    def test_the_file_loader_reports_an_expansion_failure_as_a_value_error(
        self, tmp_path
    ):
        with pytest.raises(ValueError, match=r"not declared"):
            load_fsm_from_file(self._file(tmp_path), options={"nope": 1})

    def test_check_fsm_reports_a_failed_expansion_as_one_error(self):
        report = check_fsm(_template({"start": _state("start", d={"$ref": 1})}))
        errors = [f for f in report.findings if f.severity == "error"]
        assert len(errors) == 1
        assert errors[0].message.startswith("Template expansion failed")
        assert not report.is_valid

    def test_the_validator_reports_a_failed_expansion_once(self):
        result = FSMValidator(
            _template({"start": _state("start", d={"$ref": 1})})
        ).validate()
        assert not result.is_valid
        assert len(result.errors) == 1
        assert result.errors[0].startswith("Template expansion failed")

    def test_validate_from_file_fails_closed_on_a_bad_template(self, tmp_path):
        path = self._file(tmp_path, _template({"start": _state("start", d={"$x": 1})}))
        result = validate_fsm_from_file(path)
        assert not result.is_valid


class TestRunsThroughTheApi:
    def test_a_pick_matching_no_edge_takes_the_fallback(self):
        api = API(fsm_definition=_react_like(["a", "b"]), llm_interface=ScriptedLLM())
        cid, _ = api.start_conversation(initial_context={"pick": "zzz"})
        api.run_until_terminal(cid, max_steps=10)
        assert "used" not in api.get_data(cid)
        assert api.has_conversation_ended(cid)


# ---------------------------------------------------------------- the model never writes one


class TestModelOriginRefusal:
    def _g5(self, data: dict[str, Any]) -> list[str]:
        return [f.code for f in check_policy(data, SynthesisPolicy())]

    def _plain(self) -> dict[str, Any]:
        return {
            "name": "M",
            "description": "d",
            "initial_state": "a",
            "states": {
                "a": {
                    "id": "a",
                    "description": "a",
                    "conversation": {
                        "purpose": "p",
                        "response_instructions": "hi",
                    },
                    "transitions": [
                        {"target_state": "b", "description": "go", "priority": 10}
                    ],
                },
                "b": {
                    "id": "b",
                    "description": "b",
                    "conversation": {
                        "purpose": "p",
                        "response_instructions": "bye",
                    },
                },
            },
        }

    def test_g5_refuses_the_header(self):
        data = self._plain()
        data["template"] = {"id": "x"}
        assert "template-set" in self._g5(data)

    def test_g5_does_not_refuse_a_json_schema_ref(self):
        data = self._plain()
        data["states"]["a"]["description"] = {"$ref": "x"}
        assert "template-set" not in self._g5(data)

    def _envelope(self, fsm: dict[str, Any]) -> dict[str, Any]:
        return {
            "schema": "fsm-llm/executable",
            "schema_version": "2.0",
            "id": "o",
            "body": {"fsm": fsm},
        }

    def test_v7_refuses_the_header_and_the_syntax_for_a_model(self):
        fsm = self._plain()
        fsm["template"] = {"id": "x"}
        _, model = load_executable(self._envelope(fsm), origin="model", allow={})
        assert any("template syntax" in m for m in model.errors), model.errors
        nested = self._plain()
        nested["states"]["a"]["description"] = {"$": 1}
        _, model = load_executable(self._envelope(nested), origin="model", allow={})
        assert any("template syntax" in m for m in model.errors), model.errors

    def test_a_model_written_pattern_body_with_an_unknown_dollar_key_does_not_load(
        self,
    ):
        # not syntax of the expander (`template-set` says nothing), refused by the body rule
        fsm = self._plain()
        fsm["states"]["a"]["metadata"] = {"v": {"$other": "keys"}}
        assert template_syntax_found(fsm) is False
        envelope, result = load_executable(
            {
                "schema": "fsm-llm/executable",
                "schema_version": "2.0",
                "id": "demo/model",
                "body": {"fsm": fsm, "agent": {}},
            },
            origin="model",
            allow={},
        )
        assert envelope is None
        assert any("'$other'" in m for m in result.errors), result.errors


# ---------------------------------------------------------------- laziness
