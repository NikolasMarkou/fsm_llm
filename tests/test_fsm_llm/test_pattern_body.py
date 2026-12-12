"""The ``pattern`` kind of the executable envelope: body, holes, options, variants, identity.

Plan a555dcfe step 5 (D-011). The module under test is lazy on purpose. A pattern document is a
template: options read by ``{"$": ...}`` expressions under a ``template`` header, a closed
options-schema subset, named RFC 6902 variants and a run block. These rows hold the format: what
is refused (one line each), the order of operations, the key order of the instance (the bytes of
the E0.1 fixtures depend on it), the two identities and the replay of a record.
"""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest

from fsm_llm.core.definitions import executable as ex
from fsm_llm.core.definitions import executable_instance as ei
from fsm_llm.core.definitions import executable_pattern as ep
from fsm_llm.core.definitions.executable import parse_executable
from fsm_llm.core.definitions.fsm import FSMDefinition, definition_digest
from fsm_llm.core.verify.executable import load_executable


def _opt(name: str) -> dict[str, Any]:
    """The expression that reads the option *name*."""
    return {"$": {"var": f"options.{name}"}}


_ADD_STATE = {
    "op": "add",
    "path": "/states/gate",
    "value": {
        "id": "gate",
        "description": "gate {{tone}}",
        "purpose": "hold",
        "response_instructions": "wait {{tone}}",
        "required_context_keys": _opt("keys"),
    },
}


def _fsm() -> dict[str, Any]:
    return {
        "template": {"id": "pat"},
        "name": "Pat",
        "description": "static text",
        "initial_state": "start",
        "persona": "a helper {{tone}}",
        "states": {
            "start": {
                "id": "start",
                "description": "start",
                "purpose": "begin {{tone}}",
                "response_instructions": "say hi",
                "required_context_keys": _opt("keys"),
                "transitions": [
                    {
                        "target_state": "done",
                        "description": "finish",
                        "priority": _opt("priority"),
                    }
                ],
            },
            "done": {
                "id": "done",
                "description": "done",
                "purpose": "end",
                "response_instructions": "bye",
            },
        },
    }


def _body(**over: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "fsm": _fsm(),
        "options_schema": {
            "properties": {
                "keys": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
                "priority": {"type": "integer", "minimum": 1, "maximum": 900},
            }
        },
        "options": {"keys": [], "priority": 100},
        "variants": {
            "first": [
                {
                    "op": "add",
                    "path": "/states/gate",
                    "value": {
                        "id": "gate",
                        "description": "gate",
                        "purpose": "hold",
                        "response_instructions": "wait",
                        "transitions": [
                            {
                                "target_state": "done",
                                "description": "go on",
                                "priority": 5,
                            }
                        ],
                    },
                },
                {
                    "op": "replace",
                    "path": "/states/start/transitions/0/target_state",
                    "value": "gate",
                },
            ],
            "second": [
                {
                    "op": "replace",
                    "path": "/states/gate/response_instructions",
                    "value": "waited",
                },
            ],
        },
    }
    body.update(over)
    return body


def _doc(**over: Any) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "schema": "fsm-llm/executable",
        "schema_version": "2.0",
        "id": "demo/pattern",
        "variables": ["tone"],
        "body": _body(),
    }
    doc.update(over)
    return doc


def _envelope(**over: Any) -> ex.ExecutableEnvelope:
    envelope = parse_executable(_doc(**over))
    assert ex.adapter_label(envelope) == "pattern"
    return envelope


def _refused(doc: object) -> ex.ExecutableDocumentError:
    with pytest.raises(ex.ExecutableDocumentError) as caught:
        parse_executable(doc)
    return caught.value


def _only_problem(doc: object) -> str:
    problems = _refused(doc).problems
    assert len(problems) == 1, problems
    return problems[0]


TONE = {"tone": "calm"}


class TestAPatternDocumentParses:
    def test_it_is_a_pattern_envelope_with_a_pattern_body(self):
        envelope = _envelope()

        assert ex.adapter_label(envelope) == "pattern"
        assert list(envelope.graph.variants) == ["first", "second"]
        assert envelope.graph.agent is None
        assert envelope.graph.agent_block == ep.AgentBlock()

    def test_exactly_one_of_fsm_and_extends(self):
        both = _body(extends="react")
        neither = {k: v for k, v in _body().items() if k != "fsm"}

        assert "exactly one of fsm and extends" in _only_problem(_doc(body=both))
        assert "exactly one of fsm and extends" in _only_problem(_doc(body=neither))

    def test_the_header_fields_of_a_pattern_are_the_header_of_every_kind(self):
        envelope = _envelope(
            lifecycle="draft",
            capabilities=["tools", "hitl"],
            requires={"callables": ["h"]},
        )

        assert [c.value for c in envelope.capabilities] == ["tools", "hitl"]
        assert envelope.requires.callables == ["h"]

    def test_an_unknown_key_is_refused_at_every_level(self):
        for over in (
            {"body": _body(surprise=1)},
            {"body": _body(agent={"surprise": 1})},
            {"body": _body(agent={"hooks": [{"hook": "h", "at": "after_run"}]})},
            {"body": _body(options_schema={"properties": {}, "surprise": 1})},
        ):
            _refused(_doc(**over))

    def test_a_pattern_body_with_steps_is_refused_as_a_workflow_body(self):
        # the steps choose the body shape, so a pattern template never loads beside them
        steps = {"a": {"type": "AutoStep", "step_id": "a", "next_step_id": ""}}
        both = _body(initial_step_id="a", steps=steps)
        problems = _refused(_doc(body=both)).problems

        assert problems
        assert all(line.startswith("body") for line in problems), problems


def _body_lines(doc: dict[str, Any], **kw: Any) -> list[str]:
    """The ``[body]`` error lines of a document the loader refuses (the 1.x converter has its
    own refusal lines, tested in ``test_convert_envelope``)."""
    envelope, report = load_executable(doc, variables=TONE, **kw)
    assert envelope is None and not report.is_valid, report.errors
    return [line for line in report.errors if line.startswith("[body]")]


def _refused_key(lines: list[str], key: str, option: str = "NAME") -> str:
    found = [line for line in lines if f"the key '{key}'" in line]
    assert len(found) == 1, lines
    assert f'{{"$": {{"var": "options.{option}"}}}}' in found[0]
    assert '"template": {"id": ...}' in found[0]
    return found[0]


#: The retired leaf: ``$`` plus the word, spelled apart so a grep for it finds no user
_RETIRED = "$" + "hole"


def _plain_fsm() -> dict[str, Any]:
    """The test FSM with no header and literal values."""
    fsm = _fsm()
    del fsm["template"]
    fsm["states"]["start"]["required_context_keys"] = ["k"]
    fsm["states"]["start"]["transitions"][0]["priority"] = 1
    return fsm


class TestOptionsReachTheFsmByExpressionOnly:
    @pytest.mark.parametrize("header", [True, False])
    def test_the_retired_leaf_is_refused_and_the_line_names_the_expression(
        self, header
    ):
        fsm = _fsm() if header else _plain_fsm()
        fsm["states"]["start"]["purpose"] = {_RETIRED: "keys"}

        lines = _body_lines(_doc(body=_body(fsm=fsm, variants={})))

        assert "in fsm" in _refused_key(lines, _RETIRED, "keys")

    @pytest.mark.parametrize("header", [True, False])
    def test_it_is_refused_in_a_slot_that_would_keep_it_as_data(self, header):
        # a state ignores an unknown key, so without the line this document would load
        fsm = _fsm() if header else _plain_fsm()
        fsm["states"]["start"]["metadata"] = {"v": {_RETIRED: "keys"}}

        lines = _body_lines(_doc(body=_body(fsm=fsm, variants={})))

        _refused_key(lines, _RETIRED, "keys")

    def test_it_is_refused_in_a_variant_value_and_in_a_variant_path(self):
        value = {
            "op": "add",
            "path": "/states/start/metadata",
            "value": {_RETIRED: "keys"},
        }
        path = {"op": "add", "path": f"/states/start/{_RETIRED}", "value": "keys"}
        for plant, option in ((value, "keys"), (path, "NAME")):
            for fsm in (_fsm(), _plain_fsm()):
                lines = _body_lines(_doc(body=_body(fsm=fsm, variants={"v": [plant]})))

                assert "in variant 'v'" in _refused_key(lines, _RETIRED, option)

    @pytest.mark.parametrize("key", ["$", "$each", "$key", "$value"])
    def test_expander_syntax_in_a_body_with_no_header_is_refused(self, key):
        fsm = _plain_fsm()
        fsm["states"]["start"]["metadata"] = {key: {"var": "options.keys"}}

        _refused_key(_body_lines(_doc(body=_body(fsm=fsm, variants={}))), key)

    def test_the_schema_keywords_of_a_literal_tool_schema_are_data(self):
        fsm = _plain_fsm()
        schema = {
            "$schema": "s",
            "$id": "i",
            "$anchor": "a",
            "$comment": "c",
            "$ref": "#/$defs/C",
            "$defs": {"C": {"type": "string"}},
        }
        fsm["states"]["start"]["metadata"] = schema
        doc = _doc(body=_body(fsm=fsm, variants={}))

        envelope, report = load_executable(doc, variables=TONE)

        assert envelope is not None and report.is_valid, report.errors
        built = ei.instantiate_body(envelope, variables=TONE)
        assert built["states"]["start"]["metadata"] == schema

    def test_an_expression_reads_a_declared_option_only(self):
        fsm = _fsm()
        fsm["states"]["start"]["purpose"] = _opt("missing")
        doc = _doc(body=_body(fsm=fsm))

        assert any("reads the option 'missing'" in line for line in _body_lines(doc))
        with pytest.raises(ei.InstantiationError, match="unbound_option"):
            ei.instantiate_body(_envelope(body=_body(fsm=fsm)), variables=TONE)

    def test_an_expression_of_a_variant_value_is_checked_too(self):
        bad = copy.deepcopy(_ADD_STATE)
        bad["value"]["purpose"] = _opt("ghost")
        doc = _doc(body=_body(variants={"v": [bad]}))

        assert any(
            "variant 'v' reads the option 'ghost'" in line for line in _body_lines(doc)
        )

    def test_an_expression_node_has_no_other_key(self):
        fsm = _fsm()
        fsm["states"]["start"] = {**_opt("keys"), "id": "start"}

        with pytest.raises(ei.InstantiationError, match="reserved_key"):
            ei.instantiate_body(_envelope(body=_body(fsm=fsm)), variables=TONE)

    def test_an_option_may_not_be_named_like_a_caller_input(self):
        doc = _doc(contract={"inputs": ["keys"]})

        assert "named like a contract input" in _only_problem(doc)


class TestTheOptionsSubset:
    def test_a_value_of_the_wrong_type_is_refused_with_the_option_named(self):
        envelope = _envelope()

        for given in ({"priority": "100"}, {"priority": 1.5}, {"priority": True}):
            with pytest.raises(ei.InstantiationError, match="option 'priority' is not"):
                ei.instantiate_body(envelope, given, variables=TONE)
        with pytest.raises(ei.InstantiationError, match="option 'keys' is not"):
            ei.instantiate_body(envelope, {"keys": "abc"}, variables=TONE)
        with pytest.raises(ei.InstantiationError, match="option 'keys' is not"):
            ei.instantiate_body(envelope, {"keys": [1]}, variables=TONE)

    def test_an_unknown_option_is_refused(self):
        with pytest.raises(ei.InstantiationError, match="unknown option"):
            ei.instantiate_body(_envelope(), {"approval": True}, variables=TONE)

    def test_a_value_above_or_below_its_bound_is_refused(self):
        envelope = _envelope()

        for given in (
            {"priority": 901},
            {"priority": 0},
            {"keys": ["a", "b", "c", "d", "e"]},
        ):
            with pytest.raises(ei.InstantiationError, match="is not valid"):
                ei.instantiate_body(envelope, given, variables=TONE)
        assert ei.instantiate_body(envelope, {"priority": 900}, variables=TONE)

    def test_enum_text_length_number_and_boolean(self):
        schema = {
            "properties": {
                "mode": {"type": "string", "enum": ["a", "b"]},
                "name": {"type": "string", "maxLength": 3},
                "ratio": {"type": "number", "minimum": 0, "maximum": 1},
                "flag": {"type": "boolean"},
            }
        }
        fsm = _fsm()
        fsm["states"]["start"]["purpose"] = _opt("name")
        fsm["states"]["start"]["transitions"][0]["priority"] = 1
        fsm["states"]["start"].pop("required_context_keys")
        envelope = _envelope(
            body=_body(fsm=fsm, options_schema=schema, options={}, variants={})
        )
        base = {"mode": "a", "name": "abc", "ratio": 0.5, "flag": False}

        assert (
            ei.instantiate_body(envelope, base, variables=TONE)["states"]["start"][
                "purpose"
            ]
            == "abc"
        )
        for bad in (
            {"mode": "c"},
            {"mode": 1},
            {"name": "abcd"},
            {"ratio": 1.5},
            {"ratio": True},
            {"flag": 1},
        ):
            with pytest.raises(ei.InstantiationError, match="is not valid"):
                ei.instantiate_body(envelope, {**base, **bad}, variables=TONE)
        assert ei.instantiate_body(envelope, {**base, "ratio": 1}, variables=TONE)

    def test_an_option_with_no_default_is_required(self):
        envelope = _envelope(body=_body(options={"priority": 100}))

        with pytest.raises(ei.InstantiationError, match=r"\['keys'\] have no value"):
            ei.instantiate_body(envelope, variables=TONE)
        assert ei.instantiate_body(envelope, {"keys": ["k"]}, variables=TONE)

    def test_a_default_that_breaks_its_own_schema_is_refused_at_parse(self):
        assert "option 'priority' is not valid" in _only_problem(
            _doc(body=_body(options={"keys": [], "priority": 5000}))
        )
        assert "undeclared options" in _only_problem(
            _doc(body=_body(options={"keys": [], "priority": 1, "ghost": 1}))
        )

    @pytest.mark.parametrize(
        "spec",
        [
            {"type": "object"},
            {"type": "string", "$ref": "#/x"},
            {"type": "integer", "maxLength": 3},
            {"type": "string", "minimum": 1},
            {"type": "integer", "minimum": 5, "maximum": 1},
            {"type": "boolean", "enum": [True]},
            {"type": "array"},
            {"type": "array", "items": {"type": "array"}},
            {"type": "array", "items": {"type": "string"}, "enum": ["a"]},
            {"type": "string", "items": {"type": "string"}},
            {"type": "string", "maxLength": 10**9},
            {"type": "array", "items": {"type": "string"}, "maxItems": 10**6},
            {"type": "integer", "default": 1},
        ],
    )
    def test_the_subset_is_closed(self, spec):
        body = _body(
            options_schema={
                "properties": {"keys": spec, "priority": {"type": "integer"}}
            },
            options={},
        )

        _refused(_doc(body=body))

    def test_an_option_name_is_a_plain_name(self):
        body = _body(options_schema={"properties": {"Bad Name": {"type": "integer"}}})

        _refused(_doc(body=body))

    def test_the_given_options_are_never_mutated(self):
        envelope = _envelope()
        given = {"keys": ["a", "b"], "priority": 7}
        snapshot = copy.deepcopy(given)

        built = ei.instantiate_body(envelope, given, variables=TONE)
        built["states"]["start"]["required_context_keys"].append("z")

        assert given == snapshot


class TestOptionBoundsAreHonoured:
    """Plan 0bcc06f1 step 1: maxLength 0 is a bound, option numbers are finite."""

    @staticmethod
    def _check(spec: dict[str, Any], value: Any) -> Any:
        return ep.check_option("n", ep.OptionSpec(**spec), value)

    @staticmethod
    def _with_option(spec: dict[str, Any]) -> dict[str, Any]:
        """The default body plus one more declared option ``n`` (required: no default)."""
        body = _body()
        body["options_schema"]["properties"]["n"] = spec
        return body

    def test_max_length_zero_admits_only_the_empty_text(self):
        spec = {"type": "string", "maxLength": 0}

        assert self._check(spec, "") == ""
        with pytest.raises(ep.PatternBodyError, match="is not valid"):
            self._check(spec, "abc")

    def test_an_unset_max_length_keeps_the_cap(self):
        spec = {"type": "string"}

        assert self._check(spec, "x" * ep.MAX_OPTION_TEXT_CHARS)
        with pytest.raises(ep.PatternBodyError):
            self._check(spec, "x" * (ep.MAX_OPTION_TEXT_CHARS + 1))

    @pytest.mark.parametrize(
        "spec",
        [
            {"type": "number"},
            {"type": "number", "minimum": 0},
            {"type": "number", "maximum": 1},
        ],
    )
    @pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
    def test_a_number_option_is_finite(self, spec, value):
        with pytest.raises(ep.PatternBodyError, match="is not valid"):
            self._check(spec, value)

    def test_a_finite_number_still_passes(self):
        assert self._check({"type": "number"}, 0.7) == 0.7
        assert self._check({"type": "number"}, 3) == 3
        assert self._check({"type": "number", "minimum": 0}, 1e300) == 1e300

    @pytest.mark.parametrize("entry", [float("nan"), float("inf"), float("-inf")])
    def test_an_enum_entry_is_finite_at_load(self, entry):
        _refused(_doc(body=self._with_option({"type": "number", "enum": [entry]})))

    def test_a_finite_float_enum_and_a_string_enum_still_load(self):
        for spec, good, bad in (
            ({"type": "number", "enum": [0.5, 2]}, 0.5, 0.25),
            ({"type": "string", "enum": ["a", "b"]}, "a", "c"),
        ):
            assert self._check(spec, good) == good
            with pytest.raises(ep.PatternBodyError):
                self._check(spec, bad)
        assert _envelope(body=self._with_option({"type": "number", "enum": [0.5, 2]}))

    def test_an_enum_entry_matches_by_exact_type(self):
        spec = {"type": "number", "enum": [1]}

        assert self._check(spec, 1) == 1
        with pytest.raises(ep.PatternBodyError):
            self._check(spec, 1.0)

    @pytest.mark.parametrize(
        ("spec", "entry"),
        [
            ({"type": "integer", "enum": [1.0]}, "float"),
            ({"type": "string", "enum": ["a", 1]}, "int"),
            ({"type": "number", "enum": ["x"]}, "str"),
        ],
    )
    def test_an_enum_entry_its_type_can_never_match_is_refused(self, spec, entry):
        problem = _only_problem(_doc(body=self._with_option(spec)))
        assert "properties.n" in problem
        assert f"enum entry of type {entry}" in problem
        assert f"{spec['type']} option" in problem

    def test_a_bool_enum_entry_is_refused_by_the_field_itself(self):
        # Control: the enum field's union holds no bool, so this already failed on the parent.
        problem = _refused(
            _doc(body=self._with_option({"type": "integer", "enum": [1, True]}))
        ).problems
        assert problem and all("properties.n.enum.1" in line for line in problem)

    def test_an_item_enum_follows_the_same_rule(self):
        spec = {"type": "array", "items": {"type": "integer", "enum": [1.5]}}

        problem = _only_problem(_doc(body=self._with_option(spec)))
        assert "properties.n" in problem and "enum entry of type float" in problem

    def test_enum_entries_of_the_option_type_load_and_are_accepted(self):
        for spec in (
            {"type": "integer", "enum": [1, 2]},
            {"type": "number", "enum": [1, 2.5]},
            {"type": "string", "enum": ["a", "b"]},
        ):
            assert _envelope(body=self._with_option(spec))
        assert self._check({"type": "number", "enum": [1, 2.5]}, 2.5) == 2.5
        assert self._check({"type": "integer", "enum": [1, 2]}, 2) == 2

    @pytest.mark.parametrize(
        ("spec", "entry"),
        [
            ({"type": "string", "maxLength": 0, "enum": ["a"]}, "str"),
            ({"type": "string", "maxLength": 2, "enum": ["ab", "abc"]}, "str"),
            ({"type": "integer", "minimum": 5, "enum": [1, 2]}, "int"),
            ({"type": "integer", "maximum": 5, "enum": [4, 6]}, "int"),
            ({"type": "number", "maximum": 1.5, "enum": [1, 2.5]}, "float"),
            ({"type": "number", "minimum": 0.5, "enum": [0.25]}, "float"),
        ],
    )
    def test_an_enum_entry_its_bounds_can_never_match_is_refused(self, spec, entry):
        problem = _only_problem(_doc(body=self._with_option(spec)))
        assert "properties.n" in problem
        assert f"enum entry of type {entry}" in problem
        assert f"bounds of its {spec['type']} option" in problem

    def test_an_item_enum_follows_the_bounds_rule(self):
        spec = {
            "type": "array",
            "items": {"type": "string", "maxLength": 1, "enum": ["ab"]},
        }

        problem = _only_problem(_doc(body=self._with_option(spec)))
        assert "properties.n" in problem and "outside the bounds" in problem

    def test_enum_entries_inside_the_bounds_load_and_match(self):
        # Controls: the entries meet their bounds, so they load as before the bounds rule.
        for spec, good in (
            ({"type": "string", "maxLength": 1, "enum": ["a", ""]}, "a"),
            ({"type": "string", "maxLength": 0, "enum": [""]}, ""),
            ({"type": "integer", "minimum": 1, "maximum": 5, "enum": [1, 5]}, 5),
            ({"type": "number", "minimum": 0.5, "maximum": 2, "enum": [0.5, 2]}, 2),
        ):
            assert _envelope(body=self._with_option(spec))
            assert self._check(spec, good) == good

    def test_a_property_and_an_item_follow_the_same_bounds(self):
        item = {"type": "array", "items": {"type": "number"}}
        flat = {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"t": {"type": "string", "maxLength": 0}},
            },
        }

        assert self._check(item, [0.5]) == [0.5]
        with pytest.raises(ep.PatternBodyError):
            self._check(item, [float("nan")])
        assert self._check(flat, [{"t": ""}]) == [{"t": ""}]
        with pytest.raises(ep.PatternBodyError):
            self._check(flat, [{"t": "a"}])


class TestTheOrderOfOperations:
    def test_variants_come_first_so_an_expression_and_a_variable_they_add_are_filled(
        self,
    ):
        spec = _body()
        spec["variants"] = {"gate": [_ADD_STATE]}
        envelope = _envelope(body=spec)

        built = ei.instantiate_body(
            envelope, {"keys": ["k1"]}, variants=["gate"], variables=TONE
        )

        gate = built["states"]["gate"]
        assert gate["required_context_keys"] == ["k1"]
        assert (
            gate["description"] == "gate calm"
            and gate["response_instructions"] == "wait calm"
        )

    def test_a_variant_may_replace_an_expression(self):
        replace = [
            {
                "op": "replace",
                "path": "/states/start/transitions/0/priority",
                "value": 3,
            }
        ]
        envelope = _envelope(body=_body(variants={"fixed": replace}))

        built = ei.instantiate_body(envelope, variants=["fixed"], variables=TONE)

        assert built["states"]["start"]["transitions"][0]["priority"] == 3

    def test_variants_apply_in_declaration_order_whatever_the_selection_order(self):
        envelope = _envelope()

        forward = ei.instantiate_body(
            envelope, variants=["first", "second"], variables=TONE
        )
        backward = ei.instantiate_body(
            envelope, variants=["second", "first"], variables=TONE
        )

        assert forward == backward
        assert forward["states"]["gate"]["response_instructions"] == "waited"
        with pytest.raises(ei.InstantiationError, match="variant 'second' was refused"):
            ei.instantiate_body(envelope, variants=["second"], variables=TONE)

    def test_an_undeclared_variant_is_refused_and_no_option_selects_one(self):
        envelope = _envelope()

        with pytest.raises(ei.InstantiationError, match="unknown variant"):
            ei.instantiate_body(envelope, variants=["approval"], variables=TONE)
        with pytest.raises(ei.InstantiationError, match="unknown option"):
            ei.instantiate_body(envelope, {"variants": ["first"]}, variables=TONE)
        with pytest.raises(ei.InstantiationError, match="unknown option"):
            ei.instantiate_body(envelope, {"first": True}, variables=TONE)

    def test_an_option_value_is_never_rescanned_for_text_variables(self):
        schema = {"properties": {"label": {"type": "string"}}}
        fsm = _fsm()
        fsm["states"]["start"]["purpose"] = _opt("label")
        fsm["states"]["start"]["description"] = "about {{tone}}"
        fsm["states"]["start"].pop("required_context_keys")
        fsm["states"]["start"]["transitions"][0]["priority"] = 1
        envelope = _envelope(
            body=_body(fsm=fsm, options_schema=schema, options={}, variants={})
        )

        built = ei.instantiate_body(
            envelope, {"label": "keep {{tone}} here"}, variables=TONE
        )

        assert built["states"]["start"]["purpose"] == "keep {{tone}} here"
        assert built["states"]["start"]["description"] == "about calm"

    def test_variables_are_checked_as_for_every_kind(self):
        envelope = _envelope()

        with pytest.raises(ei.InstantiationError, match="tone"):
            ei.instantiate_body(envelope)
        with pytest.raises(ei.InstantiationError, match="color"):
            ei.instantiate_body(envelope, variables={**TONE, "color": "red"})


class TestTheInstanceIsAFreshOrderedDict:
    def test_key_order_after_replace_and_add_equals_the_documents(self):
        envelope = _envelope()

        built = ei.instantiate_body(
            envelope, variants=["first", "second"], variables=TONE
        )

        assert list(built) == [
            "name",
            "description",
            "initial_state",
            "persona",
            "states",
        ]
        assert list(built["states"]) == ["start", "done", "gate"]  # add appends
        assert list(built["states"]["start"]) == [
            *_fsm()["states"]["start"],
            "origin",
        ]
        assert list(built["states"]["gate"]) == [
            "id",
            "description",
            "purpose",
            "response_instructions",
            "transitions",
            "origin",
        ]
        text = json.dumps(built)
        assert (
            text.index('"states": {"start"')
            < text.index('"done": {')
            < text.index('"gate": {')
        )

    def test_keys_that_sort_differently_keep_the_documents_order(self):
        fsm = _fsm()
        fsm["states"] = {k: fsm["states"][k] for k in ("start", "done")}
        reordered = {"zeta": 1, "alpha": 2, "mid": 3}
        fsm["states"]["start"]["metadata"] = reordered
        envelope = _envelope(body=_body(fsm=fsm, variants={}))

        built = ei.instantiate_body(envelope, variables=TONE)

        assert list(built["states"]["start"]["metadata"]) == ["zeta", "alpha", "mid"]
        assert list(built["states"]) == ["start", "done"]

    def test_two_calls_give_equal_independent_dicts(self):
        envelope = _envelope()
        template = copy.deepcopy(envelope.body.fsm)

        first = ei.instantiate_body(
            envelope, {"keys": ["a"]}, variants=["first"], variables=TONE
        )
        second = ei.instantiate_body(
            envelope, {"keys": ["a"]}, variants=["first"], variables=TONE
        )

        assert first == second and first is not second
        first["states"]["start"]["required_context_keys"].append("x")
        first["states"]["start"]["transitions"][0]["priority"] = -1
        assert second["states"]["start"]["required_context_keys"] == ["a"]
        assert envelope.body.fsm == template

    def test_an_option_read_twice_gives_two_independent_values(self):
        fsm = _fsm()
        fsm["states"]["done"]["required_context_keys"] = _opt("keys")
        envelope = _envelope(body=_body(fsm=fsm, variants={}))

        built = ei.instantiate_body(envelope, {"keys": ["a"]}, variables=TONE)
        built["states"]["start"]["required_context_keys"].append("b")

        assert built["states"]["done"]["required_context_keys"] == ["a"]

    def test_the_instance_is_an_ordinary_loadable_definition(self):
        envelope = _envelope()

        definition, _ = ei.instantiate_envelope(
            envelope,
            options={"keys": ["k"]},
            variants=["first", "second"],
            variables=TONE,
        )

        assert isinstance(definition, FSMDefinition)
        assert definition.states["gate"].response_instructions == "waited"


class TestTheTwoIdentities:
    def test_template_identity_never_moves_with_options_or_variants(self):
        envelope = _envelope()
        a, _ = ei.instantiate_envelope(
            envelope, options={"priority": 5}, variables=TONE
        )
        b, _ = ei.instantiate_envelope(
            envelope, options={"priority": 6}, variants=["first"], variables=TONE
        )

        ia, ib = ei.identity_of(envelope, a), ei.identity_of(envelope, b)

        assert ia.template_identity == ib.template_identity
        assert ia.instance_identity != ib.instance_identity

    def test_the_instance_identity_is_the_definition_digest_of_the_instance(self):
        envelope = _envelope()
        built = ei.instantiate_body(envelope, {"priority": 9}, variables=TONE)
        definition = FSMDefinition(**built)

        identity = ei.identity_of(envelope, built)

        assert identity.instance_identity == definition_digest(definition)
        assert ei.identity_of(envelope, definition).instance_identity == (
            identity.instance_identity
        )

    def test_an_option_that_changes_nothing_changes_no_identity(self):
        schema = {"properties": {"unused": {"type": "integer"}}}
        fsm = _fsm()
        fsm["states"]["start"].pop("required_context_keys")
        fsm["states"]["start"]["transitions"][0]["priority"] = 1
        envelope = _envelope(
            body=_body(
                fsm=fsm, options_schema=schema, options={"unused": 1}, variants={}
            )
        )

        a = ei.instantiate_body(envelope, {"unused": 1}, variables=TONE)
        b = ei.instantiate_body(envelope, {"unused": 2}, variables=TONE)

        assert ei.identity_of(envelope, a) == ei.identity_of(envelope, b)

    def test_the_template_identity_reads_the_template_not_the_key_order_of_the_file(
        self,
    ):
        doc = _doc()
        flipped = {k: doc[k] for k in reversed(list(doc))}
        flipped["body"] = {k: doc["body"][k] for k in reversed(list(doc["body"]))}

        assert ei.identity_of(parse_executable(doc)).template_identity == (
            ei.identity_of(parse_executable(flipped)).template_identity
        )
        assert ei.identity_of(_envelope(id="other/id")).template_identity != (
            ei.identity_of(_envelope()).template_identity
        )

    def test_a_variant_or_a_default_changes_the_template_identity(self):
        base = ei.identity_of(_envelope()).template_identity
        changed_default = ei.identity_of(
            _envelope(body=_body(options={"keys": [], "priority": 101}))
        ).template_identity
        spec = _body()
        spec["variants"]["first"][0]["value"]["purpose"] = "other"
        changed_variant = ei.identity_of(_envelope(body=spec)).template_identity

        assert len({base, changed_default, changed_variant}) == 3


class TestTheRecordReplays:
    def test_the_record_holds_the_resolved_options_and_the_variants(self):
        envelope = _envelope()

        _, record = ei.instantiate_envelope(
            envelope,
            options={"priority": 7},
            variants=["second", "first"],
            variables=TONE,
        )

        assert record == {
            "options": {"keys": [], "priority": 7},
            "variables": TONE,
            "variants": ["first", "second"],
        }

    def test_rebuild_instance_round_trips(self):
        envelope = _envelope()
        definition, record = ei.instantiate_envelope(
            envelope,
            options={"keys": ["k"], "priority": 7},
            variants=["first"],
            variables=TONE,
        )
        expected = ei.identity_of(envelope, definition).instance_identity
        assert expected is not None

        rebuilt = ei.rebuild_instance(envelope, record, expected)

        assert definition_digest(rebuilt) == expected

    def test_a_tampered_record_is_refused(self):
        envelope = _envelope()
        definition, record = ei.instantiate_envelope(
            envelope, options={"priority": 7}, variants=["first"], variables=TONE
        )
        expected = ei.identity_of(envelope, definition).instance_identity
        assert expected is not None

        for key, value in (
            ("options", {**record["options"], "priority": 8}),
            ("variants", []),
            ("variables", {"tone": "loud"}),
        ):
            with pytest.raises(ei.InstanceIdentityMismatchError):
                ei.rebuild_instance(envelope, {**record, key: value}, expected)
        with pytest.raises(ex.ExecutableError):
            ei.rebuild_instance(envelope, {**record, "variants": "first"}, expected)
        with pytest.raises(ex.ExecutableError):
            ei.rebuild_instance(envelope, {**record, "extra": 1}, expected)

    def test_a_falsy_part_of_the_wrong_type_is_refused_and_none_is_absent(self):
        envelope = _envelope()
        definition, record = ei.instantiate_envelope(
            envelope, options={"priority": 7}, variables=TONE
        )
        expected = ei.identity_of(envelope, definition).instance_identity
        assert expected is not None

        for part, bad in (
            ("options", [False, 0, "", [], ()]),
            ("variables", [False, 0, "", [], ()]),
            ("variants", [False, 0, "", {}]),
        ):
            for value in bad:
                with pytest.raises(ei.InstantiationError, match="instantiation record"):
                    ei.rebuild_instance(envelope, {**record, part: value}, expected)
        # None is absent, and a list or tuple of variants is a variant list
        none_variants = {**record, "variants": None}
        assert ei.rebuild_instance(envelope, none_variants, expected) == definition
        with_tuple, tuple_record = ei.instantiate_envelope(
            envelope, variants=["first"], variables=TONE
        )
        rebuilt = ei.rebuild_instance(
            envelope,
            {**tuple_record, "variants": ("first",)},
            ei.identity_of(envelope, with_tuple).instance_identity or "",
        )
        assert rebuilt == with_tuple

    def test_a_variant_name_that_is_not_text_is_refused_not_a_type_error(self):
        envelope = _envelope()
        _, record = ei.instantiate_envelope(envelope, variables=TONE)

        for bad in ([{}], [[]], [1], ["first", None], [b"first"]):
            with pytest.raises(ei.InstantiationError, match="variant name is text"):
                ei.instantiate_body(envelope, variants=bad, variables=TONE)
            with pytest.raises(ei.InstantiationError, match="variant name is text"):
                ei.instantiate_envelope(envelope, variants=bad, variables=TONE)
            with pytest.raises(ei.InstantiationError, match="variant name is text"):
                ei.rebuild_instance(envelope, {**record, "variants": bad}, "0" * 64)
            with pytest.raises(ep.PatternBodyError, match="variant name is text"):
                ep.apply_variants(envelope.body, bad)
        # a normal selection still works
        built = ei.instantiate_body(envelope, variants=["first"], variables=TONE)
        assert built["states"]

    def test_a_record_with_a_missing_option_cannot_be_replayed(self):
        envelope = _envelope(body=_body(options={}))

        with pytest.raises(ei.InstantiationError, match="have no value"):
            ei.rebuild_instance(
                envelope, {"options": {"priority": 7}, "variables": TONE}, "0" * 64
            )

    def test_an_fsm_record_keeps_its_shape_and_refuses_variants(self):
        doc = {
            "schema": "fsm-llm/executable",
            "schema_version": "2.0",
            "id": "plain",
            "body": {"fsm": ei.substitute_variables(_fsm(), {})},
        }
        doc["body"]["fsm"]["states"]["start"].pop("required_context_keys")
        doc["body"]["fsm"]["states"]["start"]["transitions"][0]["priority"] = 1
        envelope = parse_executable(doc)

        _, record = ei.instantiate_envelope(envelope)

        assert record == {"options": {}, "variables": {}}
        with pytest.raises(ei.InstantiationError, match="variants"):
            ei.instantiate_envelope(envelope, variants=["first"])
        with pytest.raises(ei.InstantiationError, match="options"):
            ei.instantiate_body(envelope)


class TestTheRunBlock:
    def test_an_agent_block_parses(self):
        run = {
            "answer_keys": ["final_answer"],
            "success_keys": ["final_answer"],
            "evidence_keys": ["tool_results"],
            "judged": True,
            "context_seed": {"observations": [], "mode": "x", "n": 3},
            "step_budget": 40,
        }
        envelope = _envelope(body=_body(agent=run))

        assert envelope.graph.agent_block.step_budget == 40

    def test_an_agent_block_has_no_hooks_field(self):
        problem = _only_problem(
            _doc(body=_body(agent={"hooks": [{"hook": "h", "at": "after_run"}]}))
        )

        assert "body.agent.hooks" in problem

    @pytest.mark.parametrize(
        "seed",
        [
            {"_approval_granted": True},
            {"system_note": "x"},
            {"internal_x": 1},
            {"api_key": "sk-1234567890abcdef1234567890"},
        ],
    )
    def test_a_file_can_never_seed_a_driver_key_or_a_secret(self, seed):
        line = _only_problem(_doc(body=_body(agent={"context_seed": seed})))

        assert "context_seed key" in line

    def test_a_handler_binding_or_a_zero_step_budget_is_refused(self):
        _refused(_doc(body=_body(handlers=[{"handler": "h", "on": "entry"}])))
        problem = _only_problem(_doc(body=_body(agent={"step_budget": 0})))
        assert "body.agent.step_budget" in problem


class TestTheShippedSchemaNamesThePattern:
    def test_the_schema_has_the_graph_body_with_its_template_fields(self):
        schema = ex.executable_json_schema()

        body = schema["$defs"]["GraphBody"]
        assert set(body["properties"]) == {
            "fsm",
            "extends",
            "options_schema",
            "options",
            "variants",
            "agent",
            "strategy",
        }
        assert "maxLength" in schema["$defs"]["OptionSpec"]["properties"]


_INTENTS = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "name": {"type": "string", "maxLength": 20},
            "description": {"type": "string"},
            "weight": {"type": "number", "minimum": 0, "maximum": 1},
        },
    },
    "maxItems": 3,
}
_ENTRY = {"name": "search", "description": "Find things", "weight": 0.5}


def _intents_body(default: Any = None, spec: Any = None) -> dict[str, Any]:
    """A template whose one expression reads the list of flat objects (D-016)."""
    fsm = _fsm()
    fsm["states"]["start"]["required_context_keys"] = _opt("intents")
    fsm["states"]["start"]["transitions"][0]["priority"] = 1
    return _body(
        fsm=fsm,
        options_schema={"properties": {"intents": spec or _INTENTS}},
        options={} if default is None else {"intents": default},
        variants={},
    )


def _intents_envelope(default: Any = None) -> ex.ExecutableEnvelope:
    return _envelope(body=_intents_body(default))


class TestAListOfFlatObjects:
    """Plan a555dcfe D-016: ``items.type = object`` with scalar ``properties``, a pure addition."""

    def test_an_array_of_flat_objects_is_read_with_the_callers_key_order(self):
        envelope = _intents_envelope([_ENTRY])
        reordered = {"weight": 1, "description": "d", "name": "n"}

        out = ei.instantiate_body(
            envelope, {"intents": [reordered, _ENTRY]}, variables=TONE
        )
        keys = out["states"]["start"]["required_context_keys"]

        assert [list(k) for k in keys] == [
            ["weight", "description", "name"],
            ["name", "description", "weight"],
        ]
        assert keys[1] == _ENTRY and keys[1] is not _ENTRY

    def test_the_default_may_be_a_list_of_objects_and_is_checked(self):
        out = ei.instantiate_body(_intents_envelope([_ENTRY]), variables=TONE)

        assert out["states"]["start"]["required_context_keys"] == [_ENTRY]
        for bad in ([{"name": "x"}], [{**_ENTRY, "extra": 1}], ["x"]):
            assert "option 'intents' is not valid" in _only_problem(
                _doc(body=_intents_body(bad))
            )

    @pytest.mark.parametrize(
        "entry",
        [
            {"name": "search", "description": "d"},
            {**_ENTRY, "extra": "x"},
            {**_ENTRY, "name": 3},
            {**_ENTRY, "weight": True},
            {**_ENTRY, "weight": 2},
            {**_ENTRY, "name": "n" * 21},
            "search",
            ["search"],
            None,
            {**_ENTRY, "description": {"a": 1}},
        ],
    )
    def test_an_entry_must_have_exactly_the_declared_scalar_properties(self, entry):
        envelope = _intents_envelope([_ENTRY])

        with pytest.raises(
            ei.InstantiationError, match="option 'intents' is not valid"
        ):
            ei.instantiate_body(envelope, {"intents": [entry]}, variables=TONE)

    def test_the_array_is_bounded_and_the_value_is_never_mutated(self):
        envelope = _intents_envelope([_ENTRY])
        given = {"intents": [dict(_ENTRY)]}
        before = copy.deepcopy(given)

        ei.instantiate_body(envelope, given, variables=TONE)

        assert given == before
        with pytest.raises(ei.InstantiationError, match="is not valid"):
            ei.instantiate_body(envelope, {"intents": [_ENTRY] * 4}, variables=TONE)

    @pytest.mark.parametrize(
        "items",
        [
            {"type": "object"},
            {"type": "object", "properties": {}},
            {"type": "object", "properties": {"a": {"type": "object"}}},
            {"type": "object", "properties": {"a": {"type": "array"}}},
            {"type": "object", "properties": {"Bad Name": {"type": "string"}}},
            {"type": "string", "properties": {"a": {"type": "string"}}},
            {"type": "object", "minimum": 1, "properties": {"a": {"type": "string"}}},
            {
                "type": "object",
                "properties": {f"p{i}": {"type": "string"} for i in range(17)},
            },
            {"type": "object", "properties": {"a": {"type": "string", "$ref": "#/x"}}},
        ],
    )
    def test_the_object_shape_is_closed(self, items):
        spec = {"type": "array", "items": items}

        _refused(_doc(body=_intents_body([_ENTRY], spec)))

    def test_an_option_that_is_an_object_alone_is_still_refused(self):
        spec = {"type": "object", "properties": {"a": {"type": "string"}}}

        _refused(_doc(body=_intents_body(None, spec)))

    def test_an_option_value_is_never_rescanned_and_the_template_identity_is_the_documents(
        self,
    ):
        envelope = _intents_envelope([_ENTRY])
        text = {**_ENTRY, "description": "use {{tone}} here"}

        out = ei.instantiate_body(envelope, {"intents": [text]}, variables=TONE)

        assert out["states"]["start"]["required_context_keys"][0]["description"] == (
            "use {{tone}} here"
        )
        assert (
            ei.identity_of(envelope).template_identity
            == ei.identity_of(_intents_envelope([_ENTRY])).template_identity
        )

    def test_a_record_with_a_list_of_objects_replays_to_the_same_instance(self):
        fsm = _fsm()
        fsm["states"]["start"]["required_context_keys"] = []
        fsm["states"]["start"]["transitions"][0]["priority"] = 1
        fsm["states"]["start"]["classification_extractions"] = [
            {
                "field_name": "pick",
                "intents": _opt("intents"),
                "fallback_intent": "none",
                "confidence_threshold": 0.7,
            }
        ]
        spec = {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "description": {"type": "string"},
                },
            },
        }
        default = [
            {"name": "none", "description": "no tool"},
            {"name": "a", "description": "tool a"},
        ]
        envelope = _envelope(
            body=_body(
                fsm=fsm,
                options_schema={"properties": {"intents": spec}},
                options={"intents": default},
                variants={},
            )
        )
        given = [*default, {"name": "b", "description": "tool b"}]

        definition, record = ei.instantiate_envelope(
            envelope, options={"intents": given}, variables=TONE
        )
        rebuilt = ei.rebuild_instance(envelope, record, definition_digest(definition))

        assert record["options"]["intents"] == given
        assert definition_digest(rebuilt) == definition_digest(definition)


_JSON_LIST = {"type": "array", "items": {"type": "json"}, "maxItems": 3}
_NESTED = {
    "type": "function",
    "function": {
        "name": "lookup",
        "description": "find {{tone}}",
        "parameters": {
            "type": "object",
            "properties": {"q": {"type": "array", "items": {"type": "integer"}}},
            "required": [],
            "default": None,
            "weight": 1.5,
        },
    },
}


def _json_body(default: Any = None) -> dict[str, Any]:
    body = _intents_body(default, _JSON_LIST)
    body["options_schema"] = {"properties": {"intents": _JSON_LIST}}
    return body


def _json_envelope(default: Any = None) -> ex.ExecutableEnvelope:
    return _envelope(body=_json_body(default))


def _nest(levels: int) -> Any:
    """A list nested *levels* deep (built by a loop: no recursion)."""
    value: Any = 1
    for _ in range(levels):
        value = [value]
    return value


class TestAListOfJsonValues:
    """Plan a555dcfe D-021: ``items.type = json``, a nested value bounded in depth and nodes."""

    def test_a_nested_value_fills_a_hole_whole_with_the_callers_key_order(self):
        reordered = {"function": _NESTED["function"], "type": "function"}

        out = ei.instantiate_body(
            _json_envelope([_NESTED]), {"intents": [reordered, _NESTED]}, variables=TONE
        )
        keys = out["states"]["start"]["required_context_keys"]

        assert [list(k) for k in keys] == [["function", "type"], ["type", "function"]]
        assert keys[1] == _NESTED and keys[1] is not _NESTED
        # a hole value is never rescanned for text variables
        assert keys[1]["function"]["description"] == "find {{tone}}"

    def test_the_default_may_be_nested_and_is_checked(self):
        out = ei.instantiate_body(_json_envelope([_NESTED]), variables=TONE)

        assert out["states"]["start"]["required_context_keys"] == [_NESTED]
        assert "option 'intents' is not valid" in _only_problem(
            _doc(body=_json_body([{1: 2}]))
        )

    @pytest.mark.parametrize(
        "entry",
        [
            {1: "a"},
            {"a": {2: "b"}},
            {"a": float("nan")},
            [float("inf")],
            {"a": {"b"}},
            {"a": (1, 2)},
            {"a": b"x"},
            {"a": object()},
        ],
    )
    def test_only_json_is_accepted(self, entry):
        with pytest.raises(
            ei.InstantiationError, match="option 'intents' is not valid"
        ):
            ei.instantiate_body(
                _json_envelope([_NESTED]), {"intents": [entry]}, variables=TONE
            )

    def test_the_depth_limit_is_exact_and_a_huge_depth_is_refused_without_recursion(
        self,
    ):
        envelope = _json_envelope([_NESTED])
        deepest = ep.MAX_JSON_DEPTH

        ei.instantiate_body(envelope, {"intents": [_nest(deepest)]}, variables=TONE)
        for levels in (deepest + 1, 200_000):
            with pytest.raises(ei.InstantiationError, match="is not valid"):
                ei.instantiate_body(
                    envelope, {"intents": [_nest(levels)]}, variables=TONE
                )

    def test_the_node_limit_is_exact(self):
        envelope = _json_envelope([_NESTED])
        limit = ep.MAX_JSON_NODES

        ei.instantiate_body(envelope, {"intents": [[0] * (limit - 1)]}, variables=TONE)
        with pytest.raises(ei.InstantiationError, match="is not valid"):
            ei.instantiate_body(envelope, {"intents": [[0] * limit]}, variables=TONE)

    def test_the_given_value_is_never_mutated_or_shared_with_the_instance(self):
        given = {"intents": [copy.deepcopy(_NESTED)]}
        before = copy.deepcopy(given)

        out = ei.instantiate_body(_json_envelope([_NESTED]), given, variables=TONE)
        out["states"]["start"]["required_context_keys"][0]["function"]["name"] = "x"

        assert given == before
        resolved = ep.resolve_options(_json_envelope([_NESTED]).body, given)["intents"]
        assert resolved == before["intents"] and resolved[0] is not given["intents"][0]
        assert resolved[0]["function"] is not given["intents"][0]["function"]

    @pytest.mark.parametrize(
        "items",
        [
            {"type": "json", "properties": {"a": {"type": "string"}}},
            {"type": "json", "minimum": 1},
            {"type": "json", "maxLength": 3},
            {"type": "json", "enum": ["a"]},
        ],
    )
    def test_a_json_entry_declares_nothing(self, items):
        spec = {"type": "array", "items": items}
        doc = _doc(body=_intents_body(None, spec))

        assert _refused(doc).problems

    def test_the_array_is_bounded(self):
        with pytest.raises(ei.InstantiationError, match="is not valid"):
            ei.instantiate_body(
                _json_envelope([_NESTED]), {"intents": [_NESTED] * 4}, variables=TONE
            )
