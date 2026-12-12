"""The template expander: ``$`` and ``$each``, bounds, origin, identity and the load wiring
(One Graph plan 984b4c50, step 5, D-004 and D-007).

A template is an FSM document with a top-level ``template`` header. ``expand_document`` evaluates
``{"$": expr}`` and ``{"$each": ...}`` at load, before ``FSMDefinition`` validation, and stamps
``origin`` on every state. A document with no header is returned untouched, so no existing
``fsm_id`` moves.
"""

from __future__ import annotations

import copy
import glob
import json
from pathlib import Path
from typing import Any

import pytest

from fsm_llm import API
from fsm_llm.core.definitions import FSMDefinition, FSMError, fsm_id_of
from fsm_llm.core.definitions import expand as expand_module
from fsm_llm.core.definitions.expand import (
    EXPANSION_CODES,
    ExpansionError,
    expand_document,
    expand_template,
    is_template,
    template_identity,
    template_syntax_found,
)
from fsm_llm.core.loaders import load_fsm_definition, load_fsm_from_file
from fsm_llm.core.verify import FSMValidator
from fsm_llm.core.verify.check import check_fsm
from fsm_llm.core.verify.cli import main as validate_main
from fsm_llm.core.verify.executable import load_executable
from fsm_llm.core.verify.upgrade import upgrade_fsm_file
from fsm_llm.core.verify.validator import validate_fsm_from_file
from fsm_llm.synthesis.policy import SynthesisPolicy, check_policy
from fsm_llm.testing import ScriptedLLM

REPO = Path(__file__).resolve().parents[2]


def _var(name: str) -> dict[str, Any]:
    return {"var": name}


def _state(state_id: str, **fields: Any) -> dict[str, Any]:
    return {
        "id": state_id,
        "description": state_id,
        "purpose": state_id,
        "response_instructions": "",
        **fields,
    }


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
    states["done"].pop("response_instructions")
    return _template(states, {"tools": tools if tools is not None else ["a", "b"]})


def _code(call: Any) -> str:
    with pytest.raises(ExpansionError) as info:
        call()
    assert info.value.code in EXPANSION_CODES
    return info.value.code


# ---------------------------------------------------------------- `$`


class TestDollar:
    def test_an_expression_is_replaced_by_its_value_over_the_options(self):
        doc = _template(
            {
                "start": _state(
                    "start", description={"$": {"cat": ["n=", _var("options.n")]}}
                )
            },
            {"n": 3},
        )
        out = expand_document(doc)
        assert out["states"]["start"]["description"] == "n=3"

    def test_a_caller_option_overrides_a_declared_default(self):
        doc = _template(
            {"start": _state("start", description={"$": _var("options.n")})}, {"n": 3}
        )
        assert expand_document(doc, {"n": 9})["states"]["start"]["description"] == 9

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

    def test_the_context_is_not_readable(self):
        # only `options` and the bound names are in scope: a context key reads as None
        doc = _template(
            {"start": _state("start", description={"$": _var("user_name")})}
        )
        assert expand_document(doc)["states"]["start"]["description"] is None

    def test_a_value_that_is_not_json_is_refused(self):
        # the `+` of two huge floats overflows to inf, which JSON cannot hold
        doc = _template(
            {"start": _state("start", description={"$": {"*": [1e308, 1e308]}})}
        )
        assert _code(lambda: expand_document(doc)) == "non_json"

    def test_a_result_shares_no_object_with_the_options(self):
        options = {"tools": ["a"], "cfg": {"k": [1]}}
        doc = _template(
            {"start": _state("start", extra={"$": _var("options.cfg")})}, options
        )
        before = copy.deepcopy(doc)
        out = expand_document(doc)
        out["states"]["start"]["extra"]["k"].append(2)
        assert doc == before
        assert expand_document(doc)["states"]["start"]["extra"] == {"k": [1]}

    def test_a_dollar_key_is_built_by_an_expression(self):
        doc = _template(
            {"start": _state("start", schema={"$": {"obj": ["$ref", "#/x"]}})}
        )
        assert expand_document(doc)["states"]["start"]["schema"] == {"$ref": "#/x"}


# ---------------------------------------------------------------- `$each`


class TestEach:
    def test_a_list_each_splices_its_results_in_order(self):
        doc = _template(
            {
                "start": _state(
                    "start",
                    keys=[
                        "first",
                        {
                            "$each": {
                                "over": _var("options.xs"),
                                "as": "x",
                                "index": "i",
                                "do": {"$": {"cat": [_var("x"), _var("i")]}},
                            }
                        },
                        "last",
                    ],
                )
            },
            {"xs": ["p", "q"]},
        )
        assert expand_document(doc)["states"]["start"]["keys"] == [
            "first",
            "p0",
            "q1",
            "last",
        ]

    def test_an_object_each_adds_entries_beside_static_keys(self):
        out = expand_document(_react_like(["a", "b"]))
        assert list(out["states"]) == ["start", "done", "use_a", "use_b"]
        assert out["states"]["use_b"]["id"] == "use_b"
        assert out["states"]["use_b"]["set"] == {"used": "b"}

    def test_an_object_each_may_hold_a_list_of_specs(self):
        pair = lambda name: {  # noqa: E731
            "over": [name],
            "as": "n",
            "do": {"$key": _var("n"), "$value": {"v": {"$": _var("n")}}},
        }
        doc = _template({"start": _state("start", **{"$each": [pair("x"), pair("y")]})})
        out = expand_document(doc)["states"]["start"]
        assert (out["x"], out["y"]) == ({"v": "x"}, {"v": "y"})

    def test_a_key_produced_twice_is_refused(self):
        spec = {"over": ["k", "k"], "as": "n", "do": {"$key": _var("n"), "$value": 1}}
        doc = _template({"start": _state("start", **{"$each": spec})})
        assert _code(lambda: expand_document(doc)) == "duplicate_key"

    def test_a_generated_key_may_not_shadow_a_static_one(self):
        spec = {"over": ["id"], "as": "n", "do": {"$key": _var("n"), "$value": 1}}
        doc = _template({"start": _state("start", **{"$each": spec})})
        assert _code(lambda: expand_document(doc)) == "duplicate_key"

    def test_over_must_yield_a_list(self):
        doc = _template(
            {"start": _state("start", k=[{"$each": {"over": 5, "as": "x", "do": 1}}])}
        )
        assert _code(lambda: expand_document(doc)) == "bad_each_source"

    def test_an_empty_list_splices_nothing(self):
        doc = _template(
            {
                "start": _state(
                    "start", k=[1, {"$each": {"over": [], "as": "x", "do": 2}}]
                )
            }
        )
        assert expand_document(doc)["states"]["start"]["k"] == [1]

    @pytest.mark.parametrize(
        "spec",
        [
            {"as": "x", "do": 1},
            {"over": [], "do": 1},
            {"over": [], "as": "x"},
            {"over": [], "as": "x", "do": 1, "extra": 1},
            "not an object",
        ],
    )
    def test_a_malformed_spec_is_bad_each(self, spec):
        doc = _template({"start": _state("start", k=[{"$each": spec}])})
        assert _code(lambda: expand_document(doc)) == "bad_each"

    @pytest.mark.parametrize("name", ["", "1x", "a b", "options", 5, "x" * 65])
    def test_a_binding_name_is_a_plain_identifier(self, name):
        doc = _template(
            {
                "start": _state(
                    "start", k=[{"$each": {"over": [1], "as": name, "do": 1}}]
                )
            }
        )
        assert _code(lambda: expand_document(doc)) == "bad_binding"

    def test_as_and_index_may_not_share_a_name(self):
        each = {"over": [1], "as": "x", "index": "x", "do": 1}
        doc = _template({"start": _state("start", k=[{"$each": each}])})
        assert _code(lambda: expand_document(doc)) == "bad_binding"

    def test_an_inner_each_may_not_rebind_an_outer_name(self):
        inner = {"$each": {"over": [1], "as": "x", "do": 1}}
        outer = {"$each": {"over": [1], "as": "x", "do": [inner]}}
        doc = _template({"start": _state("start", k=[outer])})
        assert _code(lambda: expand_document(doc)) == "bad_binding"

    def test_an_inner_each_sees_the_outer_bindings(self):
        inner = {
            "$each": {
                "over": ["a", "b"],
                "as": "y",
                "do": {"$": {"cat": [_var("x"), _var("y")]}},
            }
        }
        outer = {"$each": {"over": ["1", "2"], "as": "x", "do": [inner]}}
        doc = _template({"start": _state("start", k=[outer])})
        assert expand_document(doc)["states"]["start"]["k"] == [
            ["1a", "1b"],
            ["2a", "2b"],
        ]

    def test_a_bound_name_is_not_visible_after_its_each(self):
        each = {"$each": {"over": ["a"], "as": "x", "do": 1}}
        doc = _template({"start": _state("start", k=[each], after={"$": _var("x")})})
        assert expand_document(doc)["states"]["start"]["after"] is None

    def test_an_object_each_do_has_exactly_key_and_value(self):
        spec = {"over": ["a"], "as": "n", "do": {"$key": _var("n")}}
        doc = _template({"start": _state("start", **{"$each": spec})})
        assert _code(lambda: expand_document(doc)) == "bad_each"

    def test_an_object_each_key_must_be_a_non_empty_string(self):
        spec = {"over": [1], "as": "n", "do": {"$key": _var("n"), "$value": 1}}
        doc = _template({"start": _state("start", **{"$each": spec})})
        assert _code(lambda: expand_document(doc)) == "bad_each"


# ---------------------------------------------------------------- reserved keys


class TestReservedKeys:
    @pytest.mark.parametrize("key", ["$ref", "$hole", "$key", "$value", "$x"])
    def test_any_other_dollar_key_is_an_error(self, key):
        doc = _template({"start": _state("start", where={key: 1})})
        assert _code(lambda: expand_document(doc)) == "reserved_key"

    def test_the_error_names_the_key_capped(self):
        doc = _template({"start": _state("start", where={"$" + "k" * 500: 1})})
        with pytest.raises(ExpansionError) as info:
            expand_document(doc)
        assert len(str(info.value)) < 200

    def test_a_non_template_document_is_never_read_for_dollar_keys(self):
        data = {"name": "Plain", "states": {}, "schema": {"$ref": "x"}}
        assert expand_document(data) is data


# ---------------------------------------------------------------- the header


class TestHeader:
    def test_the_header_is_dropped_and_options_do_not_leak(self):
        out = expand_document(_react_like())
        assert "template" not in out

    @pytest.mark.parametrize(
        "header",
        [
            "demo",
            {"options": {}},
            {"id": "demo", "extra": 1},
            {"id": "demo", "options": [1]},
        ],
    )
    def test_a_malformed_header_is_refused(self, header):
        doc = _react_like()
        doc["template"] = header
        assert _code(lambda: expand_document(doc)) == "bad_header"

    @pytest.mark.parametrize("template_id", ["", "-x", "a b", "x" * 101, 5, None])
    def test_a_bad_template_id_is_refused(self, template_id):
        doc = _react_like()
        doc["template"]["id"] = template_id
        assert _code(lambda: expand_document(doc)) == "bad_template_id"

    def test_expand_template_takes_the_effective_options_and_ignores_a_header(self):
        doc = _react_like()
        out = expand_template(doc, {"tools": ["z"]}, template_id="t1")
        assert list(out["states"]) == ["start", "done", "use_z"]
        assert {s["origin"] for s in out["states"].values()} == {"t1"}

    def test_a_plain_document_is_returned_as_the_same_object(self):
        data = {"name": "Plain", "initial_state": "a", "states": {}}
        assert expand_document(data) is data
        assert not is_template(data)
        assert is_template({"template": {}})

    def test_the_error_is_an_fsm_error_and_a_value_error(self):
        with pytest.raises(FSMError):
            expand_document(_template({}, {}) | {"template": 5})
        with pytest.raises(ValueError):
            expand_document(_template({}, {}) | {"template": 5})

    def test_the_result_must_be_an_object(self):
        doc: dict[str, Any] = {"template": {"id": "x"}, "$": [1]}
        assert _code(lambda: expand_document(doc)) == "not_object"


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

    def test_a_list_at_the_item_bound_expands(self):
        doc = _template(
            {
                "start": _state(
                    "start",
                    k=[{"$each": {"over": list(range(256)), "as": "x", "do": 1}}],
                )
            }
        )
        assert len(expand_document(doc)["states"]["start"]["k"]) == 256

    def test_the_node_bound_is_enforced_across_nested_each(self):
        # 256 x 256 iterations of one node each is 65 k; a third level passes 100 k nodes
        deepest = {"$each": {"over": list(range(256)), "as": "c", "do": 1}}
        middle = {"$each": {"over": list(range(256)), "as": "b", "do": [deepest]}}
        outer = {"$each": {"over": list(range(256)), "as": "a", "do": [middle]}}
        doc = _template({"start": _state("start", k=[outer])})
        assert _code(lambda: expand_document(doc)) == "too_many_nodes"

    def test_the_node_bound_can_be_lowered(self, monkeypatch):
        monkeypatch.setattr(expand_module, "MAX_EXPAND_NODES", 20)
        doc = _template({"start": _state("start", k=list(range(50)))})
        assert _code(lambda: expand_document(doc)) == "too_many_nodes"

    def test_the_evaluation_bound(self, monkeypatch):
        monkeypatch.setattr(expand_module, "MAX_EXPAND_EVALUATIONS", 3)
        doc = _template({"start": _state("start", k=[{"$": 1}] * 4)})
        assert _code(lambda: expand_document(doc)) == "too_many_evaluations"

    def test_the_output_bound(self, monkeypatch):
        monkeypatch.setattr(expand_module, "MAX_EXPAND_OUTPUT_BYTES", 200)
        doc = _template({"start": _state("start", text="x" * 500)})
        assert _code(lambda: expand_document(doc)) == "output_too_large"

    def test_the_options_count_against_the_node_bound(self, monkeypatch):
        monkeypatch.setattr(expand_module, "MAX_EXPAND_NODES", 10)
        doc = _template({"start": _state("start")}, {"xs": list(range(50))})
        assert _code(lambda: expand_document(doc)) == "too_many_nodes"

    @pytest.mark.parametrize("depth", [200, 5_000, 200_000])
    def test_a_deep_template_is_refused_without_recursion_error(self, depth):
        node: Any = 1
        for _ in range(depth):
            node = [node]
        doc = _template({"start": _state("start", deep=node)})
        assert _code(lambda: expand_document(doc)) == "too_deep"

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

    def test_a_nesting_just_inside_the_bound_expands(self):
        node: Any = 1
        for _ in range(100):
            node = [node]
        doc = _template({"start": _state("start", deep=node)})
        assert expand_document(doc)["states"]["start"]["deep"] == node

    def test_a_cyclic_options_value_ends_at_a_bound(self):
        cycle: dict[str, Any] = {}
        cycle["self"] = cycle
        with pytest.raises(ExpansionError) as info:
            expand_template({"states": {}}, {"c": cycle}, template_id="x")
        assert info.value.code in {"too_deep", "too_many_nodes"}


# ---------------------------------------------------------------- origin and identity


class TestOriginAndIdentity:
    def test_every_emitted_state_carries_the_template_id(self):
        out = expand_document(_react_like(["a", "b", "c"]))
        assert {s["origin"] for s in out["states"].values()} == {"demo"}
        assert len(out["states"]) == 5

    def test_a_template_state_may_not_set_origin(self):
        doc = _template({"start": _state("start", origin="mine")})
        assert _code(lambda: expand_document(doc)) == "origin_set"

    def test_the_loaded_definition_keeps_the_origin(self):
        definition = FSMDefinition(**expand_document(_react_like()))
        assert {s.origin for s in definition.states.values()} == {"demo"}

    def test_expansion_is_deterministic(self):
        doc = _react_like(["a", "b"])
        assert expand_document(doc) == expand_document(copy.deepcopy(doc))
        first = fsm_id_of(FSMDefinition(**expand_document(doc)))
        assert first == fsm_id_of(FSMDefinition(**expand_document(doc)))

    def test_the_inputs_are_never_mutated(self):
        doc = _react_like()
        options = {"tools": ["a"]}
        before = (copy.deepcopy(doc), copy.deepcopy(options))
        expand_document(doc, options)
        assert (doc, options) == before

    def test_fsm_id_is_the_digest_of_the_expanded_definition(self):
        out = expand_document(_react_like())
        assert fsm_id_of(FSMDefinition(**out)) == fsm_id_of(
            FSMDefinition(**copy.deepcopy(out))
        )
        other = expand_document(_react_like(["a", "b", "c"]))
        assert fsm_id_of(FSMDefinition(**out)) != fsm_id_of(FSMDefinition(**other))

    def test_the_template_identity_covers_the_document_and_the_effective_options(self):
        doc = _react_like(["a", "b"])
        base = template_identity(doc)
        assert len(base) == 64
        assert base == template_identity(copy.deepcopy(doc))
        assert base == template_identity(
            doc, {"tools": ["a", "b"]}
        )  # the same effective set
        assert base != template_identity(doc, {"tools": ["a"]})
        changed = copy.deepcopy(doc)
        changed["description"] = "other"
        assert base != template_identity(changed)

    def test_the_template_identity_is_not_the_fsm_id_digest(self):
        doc = _react_like()
        digest = fsm_id_of(FSMDefinition(**expand_document(doc))).rsplit("_", 1)[1]
        assert not template_identity(doc).startswith(digest)

    def test_a_plain_document_has_no_template_identity(self):
        assert _code(lambda: template_identity({"name": "x"})) == "bad_header"


# ---------------------------------------------------------------- documents with no template


#: shipped plain documents (no ``template`` header): the strategy files of ``reasoning`` hold their FSM in
#: ``body.fsm``. The static graph twins of react and reflexion that pinned this rule before plan b6b24aef
#: became templates (``tests/fixtures/graph_templates/``).
_PLAIN = ("analytical", "deductive", "critical", "classifier")


class TestPlainDocumentsAreUntouched:
    @pytest.mark.parametrize("name", _PLAIN)
    def test_a_shipped_plain_document_keeps_its_object_and_its_fsm_id(
        self, name, tmp_path
    ):
        envelope = json.loads(
            (REPO / "src/fsm_llm/reasoning/strategies" / f"{name}.json").read_text(
                encoding="utf-8"
            )
        )
        body = envelope["body"]["fsm"]
        assert not is_template(body)
        assert expand_document(body) is body
        want = fsm_id_of(FSMDefinition(**body))
        path = tmp_path / "fsm.json"
        path.write_text(json.dumps(body), encoding="utf-8")
        assert fsm_id_of(load_fsm_from_file(str(path))) == want

    def test_a_sample_of_example_definitions_loads_to_the_same_id(self):
        paths = sorted(glob.glob(str(REPO / "examples/*/*/fsm*.json")))[:25]
        assert paths
        checked = 0
        for path in paths:
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
            if "states" not in raw:
                continue
            assert expand_document(raw) is raw
            assert fsm_id_of(load_fsm_from_file(path)) == fsm_id_of(
                FSMDefinition(**raw)
            )
            checked += 1
        assert checked >= 5

    def test_check_fsm_of_a_plain_document_is_unchanged(self):
        data = {
            "name": "Plain",
            "description": "d",
            "initial_state": "a",
            "states": {
                "a": _state(
                    "a",
                    transitions=[{"target_state": "b", "description": "go"}],
                ),
                "b": _state("b"),
            },
        }
        assert check_fsm(data).as_dict() == check_fsm(copy.deepcopy(data)).as_dict()
        assert check_fsm(data).is_valid


# ---------------------------------------------------------------- the load pipeline


class TestLoadPipeline:
    def _file(self, tmp_path, doc: dict[str, Any] | None = None) -> str:
        path = tmp_path / "template.json"
        path.write_text(json.dumps(doc or _react_like()), encoding="utf-8")
        return str(path)

    def test_the_file_loader_expands(self, tmp_path):
        definition = load_fsm_from_file(self._file(tmp_path))
        assert set(definition.states) == {"start", "done", "use_a", "use_b"}

    def test_the_file_loader_takes_options(self, tmp_path):
        definition = load_fsm_from_file(
            self._file(tmp_path), options={"tools": ["only"]}
        )
        assert set(definition.states) == {"start", "done", "use_only"}
        assert (
            load_fsm_definition(
                self._file(tmp_path), options={"tools": ["only"]}
            ).states.keys()
            == definition.states.keys()
        )

    def test_the_file_loader_reports_an_expansion_failure_as_a_value_error(
        self, tmp_path
    ):
        with pytest.raises(ValueError, match=r"not declared"):
            load_fsm_from_file(self._file(tmp_path), options={"nope": 1})

    def test_the_api_dict_path_expands(self):
        api = API(fsm_definition=_react_like(["a"]), llm_interface=ScriptedLLM())
        assert set(api.fsm_manager.get_fsm_definition(api.fsm_id).states) == {
            "start",
            "done",
            "use_a",
        }

    def test_check_fsm_checks_the_expanded_definition(self):
        report = check_fsm(_react_like())
        assert report.is_valid, report.as_dict()
        assert not [f for f in report.findings if f.severity == "error"]

    def test_check_fsm_takes_options(self):
        report = check_fsm(_react_like(), options={"tools": ["x"]})
        assert report.is_valid, report.as_dict()

    def test_check_fsm_reports_a_failed_expansion_as_one_error(self):
        report = check_fsm(_template({"start": _state("start", d={"$ref": 1})}))
        errors = [f for f in report.findings if f.severity == "error"]
        assert len(errors) == 1
        assert errors[0].message.startswith("Template expansion failed")
        assert not report.is_valid

    def test_the_validator_expands_before_it_judges(self):
        result = FSMValidator(_react_like()).validate()
        assert result.is_valid, result.errors

    def test_the_validator_reports_a_failed_expansion_once(self):
        result = FSMValidator(
            _template({"start": _state("start", d={"$ref": 1})})
        ).validate()
        assert not result.is_valid
        assert len(result.errors) == 1
        assert result.errors[0].startswith("Template expansion failed")

    def test_the_validate_cli_expands_then_validates(self, tmp_path, capsys):
        assert validate_main(self._file(tmp_path)) == 0
        report = json.loads(capsys.readouterr().out)
        assert report["is_valid"] is True
        assert report["fsm_name"] == "Expanded"
        assert "Terminal states: done" in report["info"]

    def test_the_validate_cli_judges_the_expanded_states(self, tmp_path, capsys):
        # `start` points at `use_x`, which no `$each` generates: the error exists only after
        # expansion (the raw text has an `$each` where the edge would be)
        doc = _react_like(["a"])
        doc["states"].pop("$each")
        assert validate_main(self._file(tmp_path, doc)) == 1
        report = json.loads(capsys.readouterr().out)
        assert report["is_valid"] is False
        assert any("use_a" in error for error in report["errors"]), report

    def test_validate_from_file_fails_closed_on_a_bad_template(self, tmp_path):
        path = self._file(tmp_path, _template({"start": _state("start", d={"$x": 1})}))
        result = validate_fsm_from_file(path)
        assert not result.is_valid

    def test_upgrade_never_rewrites_a_template(self, tmp_path):
        path = self._file(tmp_path)
        before = Path(path).read_text(encoding="utf-8")
        result = upgrade_fsm_file(path)
        assert result.refusal is not None
        assert Path(path).read_text(encoding="utf-8") == before


class TestRunsThroughTheApi:
    def test_an_expanded_react_like_graph_runs_with_no_model_call(self):
        double = ScriptedLLM()
        api = API(fsm_definition=_react_like(["a", "b"]), llm_interface=double)
        cid, _ = api.start_conversation(initial_context={"pick": "b"})
        steps = api.run_until_terminal(cid, max_steps=10)
        assert steps
        assert api.get_data(cid)["used"] == "b"
        assert api.has_conversation_ended(cid)
        assert double.call_history == []

    def test_a_pick_matching_no_edge_takes_the_fallback(self):
        api = API(fsm_definition=_react_like(["a", "b"]), llm_interface=ScriptedLLM())
        cid, _ = api.start_conversation(initial_context={"pick": "zzz"})
        api.run_until_terminal(cid, max_steps=10)
        assert "used" not in api.get_data(cid)
        assert api.has_conversation_ended(cid)

    def test_the_same_template_with_other_options_is_another_definition(self):
        one = API(fsm_definition=_react_like(["a"]), llm_interface=ScriptedLLM())
        two = API(fsm_definition=_react_like(["a", "b"]), llm_interface=ScriptedLLM())
        assert one.fsm_id != two.fsm_id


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
                    "purpose": "p",
                    "response_instructions": "hi",
                    "transitions": [
                        {"target_state": "b", "description": "go", "priority": 10}
                    ],
                },
                "b": {
                    "id": "b",
                    "description": "b",
                    "purpose": "p",
                    "response_instructions": "bye",
                },
            },
        }

    def test_a_plain_compile_has_no_template_finding(self):
        assert "template-set" not in self._g5(self._plain())

    def test_g5_refuses_the_header(self):
        data = self._plain()
        data["template"] = {"id": "x"}
        assert "template-set" in self._g5(data)

    @pytest.mark.parametrize("key", ["$", "$each", "$key", "$value"])
    def test_g5_refuses_a_syntax_key_at_any_depth(self, key):
        data = self._plain()
        data["states"]["a"]["transitions"][0]["description"] = {key: 1}
        assert "template-set" in self._g5(data)

    def test_g5_does_not_refuse_a_json_schema_ref(self):
        data = self._plain()
        data["states"]["a"]["description"] = {"$ref": "x"}
        assert "template-set" not in self._g5(data)

    def test_the_walk_is_iterative(self):
        deep: Any = {"$each": 1}
        for _ in range(50_000):
            deep = [deep]
        assert template_syntax_found({"states": deep}) is True
        deep2: Any = 1
        for _ in range(50_000):
            deep2 = [deep2]
        assert template_syntax_found({"states": deep2}) is False

    def test_the_walk_ends_on_a_cycle(self):
        loop: dict[str, Any] = {}
        loop["x"] = [loop]
        assert template_syntax_found(loop) is False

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

    def test_v7_does_not_judge_an_operator_document(self):
        nested = self._plain()
        nested["states"]["a"]["description"] = {"$": 1}
        _, operator = load_executable(self._envelope(nested), origin="operator")
        assert not any("template syntax" in m for m in operator.errors)

    def test_v7_leaves_a_plain_model_body_alone(self):
        _, model = load_executable(
            self._envelope(self._plain()), origin="model", allow={}
        )
        assert not any("template syntax" in m for m in model.errors), model.errors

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


def test_importing_fsm_llm_does_not_load_the_expander():
    import subprocess
    import sys

    code = (
        "import sys, fsm_llm; print('fsm_llm.core.definitions.expand' in sys.modules)"
    )
    out = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "False"
