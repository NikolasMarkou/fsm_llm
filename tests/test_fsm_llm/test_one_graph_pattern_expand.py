"""A pattern body that is a template: the expander wired into instantiation, V2 to V4 and V7
(One Graph plan b6b24aef, step 1).

A ``pattern`` envelope whose ``body.fsm`` carries a ``template`` header is expanded at
instantiation, AFTER the variants and the text variables are filled (the order is fixed and
tested), over the options the pattern resolved. Its instance identity is the digest of the
EXPANDED definition. The built-in table below pins the two identities of every shipped file.
"""

from __future__ import annotations

import copy
import json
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


# Taken on the parent commit of this step with `identity_of` (template identity of the file as
# written, instance identity of the default instance with every variable left as `{{name}}`);
# `None` where the file is a preset (no instance to build here). A change to any
# built-in pattern file, or to the instantiation of a body with no `template` header, moves one.
# Plan 791517ca step 3 re-took the five preset digests (`auto_memory`, `code-review`, `data-extraction`,
# `summarize`, `verified_react`): `extends` moved from `react_base` to `react` (and the plain presets
# dropped their `max_iterations` schema entry), a deliberate change of the file; no other row moved.
# Step 4 re-took `maker_checker` and step 6 `evaluator_optimizer`, which became graph templates (both
# identities moved). `debate` was re-taken the same way when it became one, and again when its round
# clear moved to the `clear` field (plan 45124f77 step 1.1), and `rewoo`, `plan_execute` and `orchestrator` when they became one (plan 86494fb1), and `native_fc`
# when it became a handler-free graph (step 5 of that plan). Step 4.1 re-took it: the trace is
# no longer written into the inputs of its private tool calls.
# Plan e2f26d0e step 4 re-took the TEMPLATE identity of `react` and `reflexion`: their shared loop
# edges are written once through `$each`. Both instance identities did not move.
# Plan 8c77cf9e step 5 re-took the TEMPLATE identity of `adapt`, `orchestrator` and `self_consistency`: the files
# bind no run hook any more. Their instance identities did not move.
# Plan 8c77cf9e step 10 (D-102) re-took the TEMPLATE identity of `adapt`, `debate`, `maker_checker`,
# `orchestrator` and `rewoo` (their options are read by expressions) and BOTH identities of `native_fc`, which
# gained a `template` header (its states carry `origin`). No other instance identity moved.
# Envelope 2.0 moved every TEMPLATE identity again (the dumped document has no `kind`).
_BUILTIN_DIGESTS = {
    # plan b437dce8 step 16: the swarm is a graph template (new identities)
    "swarm": (
        "e833c0faadbd623275b350240ac5b5acbfc270d64beb3bb7ff063c6826137962",
        "1cb93e675204be985c52c157ecfea7cf09b2f59977444558d797d88e72d37777",
    ),
    # plan e2f26d0e step 7: a graph template (new identities)
    "adapt": (
        "fa847d3b13d531a42336b880bbd77a98cfd44d0e48a260e62cd26563c2329d8f",
        "a449e117668cb55f9ee5dd2275701b6b1b0f4c9b5b41d389b783a42ad3bdb488",
    ),
    # plan e2f26d0e step 10.1: the sample fan-out and the vote are a graph template (new identities)
    "self_consistency": (
        "e8777eb2445520f379d24a185d3aabaad3912a4bda5f217bec0630003c9a4e11",
        "bf79c928da0ef203e897a80eb168c7c1e61d27e2a77eb90a73e2f78d769ad68d",
    ),
    # plan e2f26d0e step 10.2: the parallel tool batch is a graph template (new identities)
    "parallel_react": (
        "dea4163e0a60229bba7220c7e2baba1541d0b31db78e85e15e298aff788db30e",
        "1285edd668e15011f62439a65ec5b098462efa8ac095b0e9965a6a357868b0f9",
    ),
    # plan 8c77cf9e step 7: the preset binds no hook and names no handler
    "auto_memory": (
        "2194b0f5d30a338a674fe7dbbf03ae3bc11a05df7cd473a8f0cf03b5cca90267",
        None,
    ),
    "code-review": (
        "d1674ee270c2d02915dea4deabd0d7505b62ed6ce29b6004929026d7df8f4b8f",
        None,
    ),
    "data-extraction": (
        "0879c6708e6366c0bbe977558b094205ec44c870847e82bac7b76a55bb32491e",
        None,
    ),
    "debate": (
        "8843d194d1d3d8ece5f38aabcce88ae39ba4da41705bc6b0bd763d6d2b8c6bee",
        "96dafaffd93790a588e9bf2bb905407fb8ae3dea5f850f9981d310c0e6240eb8",
    ),
    # plan 156336e1 step 5: the call target is the option `evaluator` (both identities moved)
    "evaluator_optimizer": (
        "ce5ba26462e2cc8f2cbfdb78bfdb447eecb59752acfd7d79edc0a8f18f10e0d7",
        "e9073321acc772a33a8443846d7ede25356755717a4a1ba81e3c8da16a527ffc",
    ),
    "maker_checker": (
        "c1789df0fcbb59ef51c2503af12d7a7ab8c47f3085f8d7ce97b578a04a2883e7",
        "76e24553f3d586034a24bf8ab00d43a3298b59a0884fa7238c3e0cacd7e04b97",
    ),
    "native_fc": (
        "e1982baa2c5b6ec802787c0e67e59638a65436e4ad281e51114b62e08be1e098",
        "f28f113b996504ed1446a26959318a3b9b74fbb1c80edafc1324041741c78446",
    ),
    "orchestrator": (
        "2ab34dca91b40e1e4731094f4323313380e21dd2b4a4c064825513443e09176b",
        "820af1466893bddf37fa9083b9ff115ebf94b8c73c7b10ad64dc0dbe8f61b351",
    ),
    "plan_execute": (
        "e0586996313a98896f9ad3a5aeb049fdf6c940ea3ab1f3b0360302ed6b00fdda",
        "10b771165691ecf98c467d933c8c8b5cf789e6551fd79dae9fd2753853c59841",
    ),
    # plan 791517ca step 7: a graph template (new identities); plan 156336e1 step 5: the steps carry `gate`
    "prompt_chain": (
        "a55ba309f5e39836324320e8b270782c813f4f4dd5a3e4f0feea6726dcd4f609",
        "5408c550d20092e5d6339f1f2973baa4df9d33efc41443f59f6514ccb4405c0b",
    ),
    # plan b6b24aef step 5: the shipped ``react`` and ``reflexion`` are graph templates (new identities);
    # plan 791517ca step 9.2 (D-017): the observation and denial sentences of `react` and `reflexion` changed;
    # plan 86494fb1 step 8 (D-012): one `call` state for every tool;
    # plan 8c77cf9e step 6 (D-060): the `reflect` variant and its option (the template identity only);
    # step 7: the `memory` variant (the template identity only);
    # step 8: the `verify` and `memory_verify` variants (the template identity only);
    # step 19.1 (D-190): `memory_verify` stores after the verdict (the template identity only)
    "react": (
        "ec06266083b86dbb0201ddfe4c4facf534a68d6e5d1d8439b0c8258bd9a33da9",
        "2f2079a77152fb18b8d07115516c26beaa5540160c72fd5b8f674d5dd2683caa",
    ),
    "reflexion": (
        "c9f4ae09ac1e011fb57e1d4f10e491f91e9d5cb71dc56d8ab934d3e988670c9c",
        "61247a2939a470ab7cc0d2eac4889fd1724f86bbd1a985701ea0697749a4309e",
    ),
    "rewoo": (
        "c5c514669f88d78bc805806311390f141c76d6736af62db967495fb868a1daa9",
        "9acf77ad7985ee8a5326a5b18c9da26316ba40ae2b0d77c0b6e0264cd676368a",
    ),
    "summarize": (
        "3d4c422f97f0b7bc12fb8abb0e57f3191f29e2b20600150a0345251c70e3f883",
        None,
    ),
    # plan 8c77cf9e step 8: the preset binds no hook and names no handler
    "verified_react": (
        "196491f51cc2496b9fb5fa429d620d4b7266184fac1a17e2404f9a0a5bf419a1",
        None,
    ),
}


# ------------------------------------------------------------------ order and injection


def _json_option_doc(value: Any):
    """A template whose one expression copies the `json` option `blob` into `purpose`."""
    fsm = {
        "template": {"id": "inj"},
        "name": "Inj",
        "description": "d",
        "initial_state": "start",
        "states": {
            "start": _state(
                "start", description="s", purpose={"$": _var("options.blob")}
            ),
        },
    }
    doc = _doc(fsm)
    doc["body"]["options_schema"] = {
        "properties": {"blob": {"type": "array", "items": {"type": "json"}}}
    }
    doc["body"]["options"] = {"blob": value}
    doc["variables"] = []
    return doc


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


def _picks_doc() -> dict[str, Any]:
    """``_doc()`` with its list option named ``picks``: ``tools`` is an option the AGENT fills (a graph
    pattern generates one call state per tool of the run, plan b6b24aef step 3), never a caller's."""
    text = json.dumps(_doc())
    text = text.replace("options.tools", "options.picks").replace('"tools"', '"picks"')
    out: dict[str, Any] = json.loads(text)
    return out
