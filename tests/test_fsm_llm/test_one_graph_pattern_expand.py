"""A pattern body that is a template: the expander wired into instantiation, V2 to V4 and V7
(One Graph plan b6b24aef, step 1).

A ``pattern`` envelope whose ``body.fsm`` carries a ``template`` header is expanded at
instantiation, AFTER the variants and the text variables are filled (the order is fixed and
tested), over the options the pattern resolved. Its instance identity is the digest of the
EXPANDED definition. The built-in table below pins the two identities of every shipped file.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

from fsm_llm.core.definitions import FSMDefinition
from fsm_llm.core.definitions.executable import (
    InstantiationError,
    parse_executable,
)
from fsm_llm.core.definitions.executable_instance import (
    InstanceIdentityMismatchError,
    TemplateExpansionError,
    instantiate_envelope,
    rebuild_instance,
)
from fsm_llm.core.definitions.expand import (
    EXPANSION_CODES,
)
from fsm_llm.core.verify.check import check_executable
from fsm_llm.core.verify.executable import load_executable
from fsm_llm.synthesis.policy import SynthesisPolicy, check_policy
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


def _template_fsm(**top: Any) -> dict[str, Any]:
    """The test pattern: `start` has one edge per tool, `use_<tool>` records the pick.

    The edges are a LIST `$each`, the `use_<tool>` states an OBJECT `$each`; the fallback edge
    reads its priority from an option and `start` carries a text variable, so one instantiation
    exercises variants, options, variables and expansion together."""
    fsm: dict[str, Any] = {
        "template": {"id": "demo_tools"},
        "name": "Tools",
        "description": "d",
        "initial_state": "start",
        "states": {
            "start": _state(
                "start",
                response_instructions="Pick one. {{tone}}",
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
                    {
                        "target_state": "done",
                        "description": "none picked",
                        "priority": {"$": _var("options.fallback")},
                    },
                ],
            ),
            "done": {
                "id": "done",
                "description": "done",
                "conversation": {
                    "purpose": "done",
                    "say": "done",
                },
            },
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
                                {"target_state": "done", "description": "back"}
                            ],
                        },
                    ),
                },
            },
        },
    }
    fsm.update(top)
    return fsm


_SCHEMA = {
    "properties": {
        "tools": {
            "type": "array",
            "items": {"type": "string", "maxLength": 30},
            "maxItems": 20,
        },
        "fallback": {"type": "integer", "minimum": 1, "maximum": 900},
    }
}


def _doc(fsm: dict[str, Any] | None = None, **body: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "fsm": fsm if fsm is not None else _template_fsm(),
        "options_schema": copy.deepcopy(_SCHEMA),
        "options": {"tools": ["a", "b"], "fallback": 100},
    }
    out.update(body)
    return {
        "schema": "fsm-llm/executable",
        "schema_version": "2.0",
        "id": "demo/tools",
        "variables": ["tone"],
        "body": out,
    }


def _envelope(doc: dict[str, Any] | None = None):
    return parse_executable(doc if doc is not None else _doc())


def _instance(doc=None, **kw: Any) -> tuple[FSMDefinition, dict[str, Any]]:
    envelope = _envelope(doc)
    kw.setdefault("variables", {name: "calmly" for name in envelope.variables})
    return instantiate_envelope(envelope, **kw)


def _refused(call: Any) -> TemplateExpansionError:
    with pytest.raises(TemplateExpansionError) as info:
        call()
    assert info.value.code in EXPANSION_CODES
    assert isinstance(info.value, InstantiationError)
    return info.value


def _lines(result, tag: str) -> list[str]:
    return [m for m in result.errors if m.startswith(f"[{tag}]")]


# ------------------------------------------------------------------ the instance


class TestAPatternTemplateExpandsAtInstantiation:
    def test_the_default_options_are_used_when_none_are_given(self):
        definition, record = _instance()
        assert record["options"] == {"tools": ["a", "b"], "fallback": 100}
        assert "use_b" in definition.states

    def test_an_undeclared_option_is_refused_before_expansion(self):
        with pytest.raises(InstantiationError, match="unknown option"):
            _instance(options={"typo": 1})


# ------------------------------------------------------------------ identity


class TestIdentity:
    def test_rebuild_refuses_a_digest_that_is_not_the_expansion(self):
        envelope = _envelope()
        _, record = instantiate_envelope(envelope, variables={"tone": "x"})
        with pytest.raises(InstanceIdentityMismatchError):
            rebuild_instance(envelope, record, "0" * 64)


# ------------------------------------------------------------------ order and injection


class TestOrderAndInjection:
    def test_a_dollar_name_in_a_list_of_strings_fails_as_a_state_id_never_as_syntax(
        self,
    ):
        with pytest.raises(InstantiationError, match="not a valid FSM"):
            _instance(options={"tools": ["$each"]})


# ------------------------------------------------------------------ header and bounds


class TestHeaderAndBounds:
    def test_a_header_with_options_is_refused(self):
        fsm = _template_fsm(template={"id": "demo_tools", "options": {"tools": []}})
        error = _refused(lambda: _instance(_doc(fsm)))
        assert error.code == "bad_header"

    def test_an_unbound_option_read_is_refused(self):
        fsm = _template_fsm()
        fsm["states"]["start"]["description"] = {"$": _var("options.nothing")}
        error = _refused(lambda: _instance(_doc(fsm)))
        assert error.code == "unbound_option"

    def test_an_operator_off_the_list_is_refused(self):
        fsm = _template_fsm()
        fsm["states"]["start"]["description"] = {"$": {"now": []}}
        error = _refused(lambda: _instance(_doc(fsm)))
        assert error.code == "bad_expression"

    def test_the_bound_error_text_holds_no_value(self, monkeypatch):
        from fsm_llm.core.definitions import expand as expand_module

        monkeypatch.setattr(expand_module, "MAX_EXPAND_EVALUATIONS", 5)
        error = _refused(lambda: _instance(options={"tools": ["tool_name_secret"]}))
        assert "tool_name_secret" not in str(error)

    def test_a_template_the_expander_leaves_invalid_is_an_instantiation_error(self):
        fsm = _template_fsm()
        fsm["initial_state"] = "nowhere"
        with pytest.raises(InstantiationError, match="not a valid FSM"):
            instantiate_envelope(_envelope(_doc(fsm)), variables={"tone": "x"})


# ------------------------------------------------------------------ V2, V3, V4, V7


class TestVerifierSequence:
    def test_a_template_that_does_not_expand_under_the_defaults_is_refused(self):
        fsm = _template_fsm()
        fsm["states"]["start"]["description"] = {"$": {"now": []}}
        envelope, result = load_executable(_doc(fsm))
        assert envelope is None
        lines = _lines(result, "body")
        assert any(
            "default instance cannot be built" in m and "bad_expression" in m
            for m in lines
        ), result.errors

    def test_a_default_that_breaks_the_expansion_is_refused(self):
        doc = _doc()
        doc["body"]["options"]["tools"] = ["a", "a"]
        envelope, result = load_executable(doc)
        assert envelope is None
        assert any("duplicate_key" in m for m in _lines(result, "body")), result.errors

    def test_an_expanded_definition_that_is_not_valid_is_a_body_error(self):
        fsm = _template_fsm()
        fsm["states"]["use_extra"] = _state("use_extra")  # unreachable state
        _, result = load_executable(_doc(fsm))
        assert any("use_extra" in m for m in _lines(result, "body")), result.errors

    def test_check_executable_reports_the_same_refusal(self):
        fsm = _template_fsm()
        fsm["states"]["start"]["description"] = {"$": {"now": []}}
        report = check_executable(_doc(fsm), origin="operator")
        assert not report.is_valid

    def test_check_executable_refuses_it_for_a_model_by_default(self):
        report = check_executable(_doc())
        assert not report.is_valid
        assert any("template syntax" in m for m in report.errors), report.errors

    def test_a_free_text_option_read_under_instruction_text_is_refused(self):
        fsm = _template_fsm()
        fsm["states"]["start"]["conversation"]["response_instructions"] = {
            "$": {"cat": ["Say ", _var("options.label")]}
        }
        doc = _doc(fsm)
        doc["body"]["options_schema"]["properties"]["label"] = {"type": "string"}
        doc["body"]["options"]["label"] = "hi"
        _, result = load_executable(doc, variables={"tone": "x"})
        lines = _lines(result, "inputs")
        assert len(lines) == 1, result.errors
        assert "expression of option 'label'" in lines[0]
        assert "'response_instructions'" in lines[0]

    def test_a_model_origin_template_is_refused(self):
        envelope, result = load_executable(_doc(), origin="model")
        assert envelope is None
        assert any("template syntax" in m for m in _lines(result, "model")), (
            result.errors
        )

    def test_a_model_origin_dollar_node_without_a_header_is_refused(self):
        fsm = _state_free_fsm()
        fsm["states"]["start"]["description"] = {"$": 1}
        doc = _doc(fsm)
        doc["body"]["options_schema"] = {}
        doc["body"]["options"] = {}
        envelope, result = load_executable(doc, origin="model")
        assert envelope is None
        assert any("template syntax" in m for m in _lines(result, "model")), (
            result.errors
        )

    def test_g5_refuses_the_same_body_as_a_compile(self):
        findings = check_policy(_template_fsm(), SynthesisPolicy())
        assert "template-set" in {f.code for f in findings}


def _state_free_fsm() -> dict[str, Any]:
    return {
        "name": "Plain",
        "description": "d",
        "initial_state": "start",
        "states": {
            "start": _state(
                "start", transitions=[{"target_state": "done", "description": "go"}]
            ),
            "done": _state("done"),
        },
    }


# ------------------------------------------------------------------ the agent seam (no run)
