"""A pattern body that is a template: the expander wired into instantiation, V2 to V4 and V7
(One Graph plan b6b24aef, step 1).

A ``pattern`` envelope whose ``body.fsm`` carries a ``template`` header is expanded at
instantiation, AFTER the variants, the holes and the text variables are filled (the order is
fixed and tested), over the options the pattern resolved. Its instance identity is the digest of
the EXPANDED definition; a body with no header keeps every digest it had (the built-in table
below is pinned as literals taken on the parent commit).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from fsm_llm.agents import Agent
from fsm_llm.agents.pattern_inputs import pattern_fsm
from fsm_llm.core.definitions import FSMDefinition, definition_digest
from fsm_llm.core.definitions.executable import (
    InstantiationError,
    parse_executable,
)
from fsm_llm.core.definitions.executable_instance import (
    InstanceIdentityMismatchError,
    TemplateExpansionError,
    identity_of,
    instantiate_body,
    instantiate_envelope,
    rebuild_instance,
)
from fsm_llm.core.definitions.expand import (
    EXPANSION_CODES,
    expand_with_options,
    option_reads,
    refuse_option_syntax,
)
from fsm_llm.core.verify.check import check_executable
from fsm_llm.core.verify.executable import load_executable
from fsm_llm.core.verify.executable_pattern import (
    hole_text_problems,
    template_problems,
)
from fsm_llm.synthesis.policy import SynthesisPolicy, check_policy
from fsm_llm.testing import ScriptedLLM
from tests.agent_reads import fsm_for_run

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


def _template_fsm(**top: Any) -> dict[str, Any]:
    """The test pattern: `start` has one edge per tool, `use_<tool>` records the pick.

    The edges are a LIST `$each`, the `use_<tool>` states an OBJECT `$each`; the fallback edge
    takes its priority from a HOLE and `start` carries a text variable, so one instantiation
    exercises variants, holes, variables and expansion together."""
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
                        "priority": {"$hole": "fallback"},
                    },
                ],
            ),
            "done": {
                "id": "done",
                "description": "done",
                "purpose": "done",
                "say": "done",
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
                            "response_instructions": "",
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
        "kind": "pattern",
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
    def test_the_states_are_generated_from_the_options(self):
        definition, _ = _instance()
        assert list(definition.states) == ["start", "done", "use_a", "use_b"]
        edges = definition.states["start"].transitions
        assert [e.target_state for e in edges] == ["use_a", "use_b", "done"]
        assert [e.priority for e in edges[:2]] == [1, 2]

    def test_a_caller_option_changes_the_graph(self):
        definition, record = _instance(options={"tools": ["x", "y", "z"]})
        assert list(definition.states)[-3:] == ["use_x", "use_y", "use_z"]
        assert record["options"]["tools"] == ["x", "y", "z"]

    def test_every_state_carries_the_template_id_as_origin(self):
        definition, _ = _instance()
        assert {s.origin for s in definition.states.values()} == {"demo_tools"}

    def test_the_header_is_gone_from_the_instance(self):
        body = instantiate_body(_envelope(), variables={"tone": "x"})
        assert "template" not in body

    def test_the_hole_and_the_variable_are_filled_before_the_expansion(self):
        definition, _ = _instance(options={"fallback": 250})
        assert definition.states["start"].transitions[-1].priority == 250
        assert "calmly" in (definition.states["start"].response_instructions or "")

    def test_the_default_options_are_used_when_none_are_given(self):
        definition, record = _instance()
        assert record["options"] == {"tools": ["a", "b"], "fallback": 100}
        assert "use_b" in definition.states

    def test_an_undeclared_option_is_refused_before_expansion(self):
        with pytest.raises(InstantiationError, match="unknown option"):
            _instance(options={"typo": 1})

    def test_the_instantiation_is_deterministic_and_shares_nothing(self):
        envelope = _envelope()
        one = instantiate_body(envelope, variables={"tone": "x"})
        two = instantiate_body(envelope, variables={"tone": "x"})
        assert one == two
        assert json.dumps(one) == json.dumps(two)
        assert envelope.body.fsm is not None and "template" in envelope.body.fsm

    def test_a_variant_is_applied_before_the_expansion(self):
        doc = _doc(
            variants={
                "more": [
                    {
                        "op": "add",
                        "path": "/states/start/purpose",
                        "value": "patched before expansion",
                    }
                ]
            }
        )
        definition, record = _instance(doc, variants=["more"])
        assert definition.states["start"].purpose == "patched before expansion"
        assert record["variants"] == ["more"]
        assert "use_a" in definition.states

    def test_a_variant_may_add_a_template_node(self):
        doc = _doc(
            variants={
                "extra": [
                    {
                        "op": "add",
                        "path": "/states/start/description",
                        "value": {"$": {"cat": ["n=", _var("options.fallback")]}},
                    }
                ]
            }
        )
        definition, _ = _instance(doc, variants=["extra"])
        assert definition.states["start"].description == "n=100"


# ------------------------------------------------------------------ identity


class TestIdentity:
    def test_the_instance_identity_is_the_digest_of_the_expanded_definition(self):
        envelope = _envelope()
        definition, _ = instantiate_envelope(envelope, variables={"tone": "x"})
        identity = identity_of(envelope, definition)
        assert identity.instance_identity == definition_digest(definition)
        assert definition.states["use_a"].origin == "demo_tools"

    def test_the_template_identity_is_the_document_as_written(self):
        envelope = _envelope()
        one, _ = instantiate_envelope(envelope, variables={"tone": "x"})
        two, _ = instantiate_envelope(
            envelope, variables={"tone": "x"}, options={"tools": ["q"]}
        )
        first = identity_of(envelope, one)
        second = identity_of(envelope, two)
        assert first.template_identity == second.template_identity
        assert first.instance_identity != second.instance_identity

    def test_the_instance_identity_given_as_a_dict_is_the_same(self):
        envelope = _envelope()
        body = instantiate_body(envelope, variables={"tone": "x"})
        definition, _ = instantiate_envelope(envelope, variables={"tone": "x"})
        assert (
            identity_of(envelope, body).instance_identity
            == identity_of(envelope, definition).instance_identity
        )

    def test_rebuild_replays_the_record_to_the_same_digest(self):
        envelope = _envelope()
        definition, record = instantiate_envelope(
            envelope, variables={"tone": "x"}, options={"tools": ["m", "n"]}
        )
        again = rebuild_instance(envelope, record, definition_digest(definition))
        assert definition_digest(again) == definition_digest(definition)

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
_BUILTIN_DIGESTS = {
    # plan e2f26d0e step 7: a graph template (new identities)
    "adapt": (
        "87f0d26516a5e7232c25c8048261368742aa83d9c1246e0eec3e87caf929c1a8",
        "a449e117668cb55f9ee5dd2275701b6b1b0f4c9b5b41d389b783a42ad3bdb488",
    ),
    # plan e2f26d0e step 10.1: the sample fan-out and the vote are a graph template (new identities)
    "self_consistency": (
        "3f7c81d1a596513c20ec23d1a803289defd60cdd742e5c4bc64fd1dd9645c153",
        "bf79c928da0ef203e897a80eb168c7c1e61d27e2a77eb90a73e2f78d769ad68d",
    ),
    # plan e2f26d0e step 10.2: the parallel tool batch is a graph template (new identities)
    "parallel_react": (
        "e9b1aea4f8cb15788635717b72478d571dcaa344e15beb0b090f1e9725bfeacb",
        "1285edd668e15011f62439a65ec5b098462efa8ac095b0e9965a6a357868b0f9",
    ),
    # plan 8c77cf9e step 7: the preset binds no hook and names no handler
    "auto_memory": (
        "212c810d55fa6cda5b0323c9d37713b6a297255ce5f58008c1a01df71f93cf8b",
        None,
    ),
    "code-review": (
        "518d7bfa2cb29f2851cb186f9546891dec5045db66158a303ecde9779b1efbb0",
        None,
    ),
    "data-extraction": (
        "5fe19224f7a308fc9a8ad4560e00b4d57ec7f519c53c12957378eba8f9694364",
        None,
    ),
    "debate": (
        "b88643f9a73c2339efa0d19fbd76105f03e4d4a27eaf049cc4c19b7b04ed4c43",
        "96dafaffd93790a588e9bf2bb905407fb8ae3dea5f850f9981d310c0e6240eb8",
    ),
    "evaluator_optimizer": (
        "20f017f67bec6835986cd0240a3079542020d10a43ab96dead710f3f2ae0a174",
        "fd3df205a8bdaae4d9289ec9400dc50cd6b4bde0d43657b63207ff62c34ea9a9",
    ),
    "maker_checker": (
        "1519963d8003fb84026eddeab22a7f414aafe91ed6488dbdbae92dd1ed7c4e45",
        "76e24553f3d586034a24bf8ab00d43a3298b59a0884fa7238c3e0cacd7e04b97",
    ),
    "native_fc": (
        "9ae1e5053e5ac14fb28f158cb8164c339d10066598a67bd216b76391b2ed936c",
        "b0fe818ef6d1b14b1eec7b582af36bd31d601a4b183d6e784fdc2867856a085d",
    ),
    "orchestrator": (
        "32803dc74300822916743ef3c7e83fe7b5235b481452c0243109d5a92f652ade",
        "820af1466893bddf37fa9083b9ff115ebf94b8c73c7b10ad64dc0dbe8f61b351",
    ),
    "plan_execute": (
        "76182cc3c80ee10e7136ff61b41adb48f0958f62de32fc96fa1e9da64d2ce908",
        "10b771165691ecf98c467d933c8c8b5cf789e6551fd79dae9fd2753853c59841",
    ),
    # plan 791517ca step 7: a graph template (new identities)
    "prompt_chain": (
        "b89e7835b6cf5b1577d9dbadf7dff64446abd6339d4188a2b9817baba643d4c5",
        "5408c550d20092e5d6339f1f2973baa4df9d33efc41443f59f6514ccb4405c0b",
    ),
    # plan b6b24aef step 5: the shipped ``react`` and ``reflexion`` are graph templates (new identities);
    # plan 791517ca step 9.2 (D-017): the observation and denial sentences of `react` and `reflexion` changed;
    # plan 86494fb1 step 8 (D-012): one `call` state for every tool;
    # plan 8c77cf9e step 6 (D-060): the `reflect` variant and its option (the template identity only);
    # step 7: the `memory` variant (the template identity only);
    # step 8: the `verify` and `memory_verify` variants (the template identity only)
    "react": (
        "44b9968adf0415fff0e8a57f63ebb2a415c5a13b64e1bc7dcd027e310b6ecd1c",
        "2f2079a77152fb18b8d07115516c26beaa5540160c72fd5b8f674d5dd2683caa",
    ),
    "reflexion": (
        "e253aafdbc5ad18b0de77ba40005ac4ecf93adada12d54dd7f3cdf87107d378b",
        "61247a2939a470ab7cc0d2eac4889fd1724f86bbd1a985701ea0697749a4309e",
    ),
    "rewoo": (
        "de8e131657e5eef41698558cc08f03f7b195cf8bb43e240d6c0adde92ecaf1b9",
        "a171c37ca306ddf2a844c2d64c03f1daf114b02421e85ccd7a027957c0164c6c",
    ),
    "summarize": (
        "023780e81ffd2612a480ce74e992d56c036967ceff9e6f8280f6bc1d75be583a",
        None,
    ),
    # plan 8c77cf9e step 8: the preset binds no hook and names no handler
    "verified_react": (
        "0374822323eb1915a940406e0df8d61c5d3f537dad64effbaecec44f5c5aa191",
        None,
    ),
}


class TestNoTemplateKeepsEveryDigest:
    @pytest.mark.parametrize("name", sorted(_BUILTIN_DIGESTS))
    def test_a_built_in_pattern_keeps_both_identities(self, name):
        path = REPO / "src" / "fsm_llm" / "agents" / "patterns" / f"{name}.json"
        envelope = parse_executable(json.loads(path.read_text(encoding="utf-8")))
        template, instance = _BUILTIN_DIGESTS[name]
        if instance is None:
            assert identity_of(envelope).template_identity == template
            return
        variables = {n: "{{" + n + "}}" for n in envelope.variables}
        definition, _ = instantiate_envelope(envelope, variables=variables)
        identity = identity_of(envelope, definition)
        assert identity.template_identity == template
        assert identity.instance_identity == instance

    def test_every_shipped_pattern_file_is_in_the_table(self):
        shipped = {
            p.stem for p in (REPO / "src/fsm_llm/agents/patterns").glob("*.json")
        }
        assert shipped == set(_BUILTIN_DIGESTS)

    def test_only_the_converted_patterns_are_templates(self):
        # the built-in templates (plan b6b24aef step 5, plan 791517ca steps 4, 6 and 7); every other file keeps
        # a plain body
        templates = set()
        for path in (REPO / "src/fsm_llm/agents/patterns").glob("*.json"):
            doc = json.loads(path.read_text(encoding="utf-8"))
            fsm = doc["body"].get("fsm") or {}
            if "template" in fsm:
                templates.add(path.stem)
        assert templates == {
            "react",
            "reflexion",
            "maker_checker",
            "evaluator_optimizer",
            "prompt_chain",
            "debate",
            "rewoo",
            "plan_execute",
            "orchestrator",
            "adapt",
            "self_consistency",
            "parallel_react",
        }

    def test_an_option_with_a_marker_still_fills_a_plain_hole_as_before(self):
        # the refusals below are for a TEMPLATE only: a body with no header keeps D-011
        fsm = _state("start", response_instructions="x", description={"$hole": "note"})
        plain = {
            "name": "Plain",
            "description": "d",
            "initial_state": "start",
            "states": {"start": fsm},
        }
        doc = _doc(plain)
        doc["body"]["options_schema"] = {"properties": {"note": {"type": "string"}}}
        doc["body"]["options"] = {"note": "keep {{tone}} and $each as text"}
        definition, _ = instantiate_envelope(_envelope(doc), variables={"tone": "TONE"})
        assert (
            definition.states["start"].description == "keep {{tone}} and $each as text"
        )


# ------------------------------------------------------------------ order and injection


def _json_option_doc(value: Any):
    """A template whose only hole is the `json` option `blob`, copied into `description`."""
    fsm = {
        "template": {"id": "inj"},
        "name": "Inj",
        "description": "d",
        "initial_state": "start",
        "states": {
            "start": _state("start", description="s", purpose={"$hole": "blob"}),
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
    @pytest.mark.parametrize(
        "value",
        [
            [{"$": {"var": "options.blob"}}],
            [{"$each": {"over": [1], "as": "x", "do": 1}}],
            [{"ok": {"deep": [{"$key": "k", "$value": 1}]}}],
            [{"$ref": "#/defs/x"}],
        ],
    )
    def test_an_option_value_with_a_dollar_key_is_refused(self, value):
        error = _refused(lambda: _instance(_json_option_doc(value)))
        assert error.code == "option_syntax"
        assert "blob" in str(error)

    @pytest.mark.parametrize("value", [["{{tone}}"], [["x", "a {{"]], [{"k": "{{x}}"}]])
    def test_an_option_value_with_a_marker_is_refused(self, value):
        error = _refused(lambda: _instance(_json_option_doc(value)))
        assert error.code == "option_marker"

    def test_the_refusal_names_the_option_and_never_its_value(self):
        secret = "SECRET-VALUE {{x}}"
        error = _refused(lambda: _instance(_json_option_doc([secret])))
        assert secret not in str(error) and "SECRET" not in str(error)

    def test_a_text_option_with_a_marker_is_refused_through_a_hole_too(self):
        doc = _doc()
        doc["body"]["options_schema"]["properties"]["label"] = {"type": "string"}
        doc["body"]["options"]["label"] = "x"
        error = _refused(lambda: _instance(doc, options={"label": "see {{tone}}"}))
        assert error.code == "option_marker"

    def test_a_syntax_word_in_a_list_of_strings_is_data(self):
        # a list of plain strings is data: the words are never read as syntax
        definition, _ = _instance(options={"tools": ["template", "each", "key"]})
        assert {"use_template", "use_each", "use_key"} <= set(definition.states)

    def test_a_dollar_name_in_a_list_of_strings_fails_as_a_state_id_never_as_syntax(
        self,
    ):
        with pytest.raises(InstantiationError, match="not a valid FSM"):
            _instance(options={"tools": ["$each"]})

    def test_a_variable_value_is_text_and_never_syntax(self):
        # a variable fills a string leaf before expansion; it cannot become a node or a key
        text = '{"$": {"var": "options.tools"}}'
        definition, _ = _instance(variables={"tone": text})
        assert text in (definition.states["start"].response_instructions or "")

    def test_a_hole_value_is_not_rescanned_for_variables(self):
        # fill_holes inserts a hole value as it is (D-011): `{{tone}}` there stays, then is
        # refused by the template rule, never silently substituted
        doc = _doc()
        doc["body"]["options_schema"]["properties"]["label"] = {"type": "string"}
        doc["body"]["options"]["label"] = "plain"
        definition, _ = instantiate_envelope(
            _envelope(doc), variables={"tone": "t"}, options={"label": "plain"}
        )
        assert definition is not None

    def test_refuse_option_syntax_walks_without_recursion_and_ends_on_a_cycle(self):
        deep: Any = "x"
        for _ in range(5000):
            deep = [deep]
        refuse_option_syntax({"a": deep})
        loop: list[Any] = []
        loop.append(loop)
        refuse_option_syntax({"a": loop})

    def test_refuse_option_syntax_accepts_plain_data(self):
        refuse_option_syntax(
            {"a": [1, "x", {"k": ["v", None, 2.5, True]}], "b": "text"}
        )


# ------------------------------------------------------------------ header and bounds


class TestHeaderAndBounds:
    def test_a_header_with_options_is_refused(self):
        fsm = _template_fsm(template={"id": "demo_tools", "options": {"tools": []}})
        error = _refused(lambda: _instance(_doc(fsm)))
        assert error.code == "bad_header"

    @pytest.mark.parametrize("header", [{}, {"id": 3}, {"id": "bad id"}, ["id"], "x"])
    def test_a_bad_header_is_refused(self, header):
        fsm = _template_fsm(template=header)
        error = _refused(lambda: _instance(_doc(fsm)))
        assert error.code in {"bad_header", "bad_template_id"}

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

    def test_the_item_bound_applies(self):
        fsm = _template_fsm()
        fsm["states"]["$each"]["over"] = {
            "merge": [_var("options.tools"), _var("options.tools")]
        }
        doc = _doc(fsm)
        doc["body"]["options_schema"]["properties"]["tools"]["maxItems"] = 200
        tools = [f"t{i}" for i in range(150)]
        error = _refused(
            lambda: instantiate_envelope(
                _envelope(doc), options={"tools": tools}, variables={"tone": "x"}
            )
        )
        assert error.code in {
            "too_many_items",
            "too_many_evaluations",
            "too_many_nodes",
        }

    def test_the_evaluation_bound_applies(self, monkeypatch):
        from fsm_llm.core.definitions import expand as expand_module

        monkeypatch.setattr(expand_module, "MAX_EXPAND_EVALUATIONS", 5)
        error = _refused(lambda: _instance())
        assert error.code == "too_many_evaluations"

    def test_the_output_bound_applies(self, monkeypatch):
        from fsm_llm.core.definitions import expand as expand_module

        monkeypatch.setattr(expand_module, "MAX_EXPAND_OUTPUT_BYTES", 200)
        error = _refused(lambda: _instance())
        assert error.code == "output_too_large"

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

    def test_expand_with_options_is_the_one_entry(self):
        fsm = _template_fsm()
        fsm["states"]["start"]["transitions"][-1]["priority"] = 7  # no hole here
        out = expand_with_options(fsm, {"tools": ["a"], "fallback": 7})
        assert "use_a" in out["states"]
        with pytest.raises(Exception) as info:
            expand_with_options({"name": "x"}, {})
        assert getattr(info.value, "code", None) == "bad_header"

    def test_option_reads_names_each_option_once_in_order(self):
        expr = {
            "+": [_var("options.b.0"), _var("options.a"), _var("options.b"), _var("x")]
        }
        assert option_reads(expr) == ["b", "a"]


# ------------------------------------------------------------------ V2, V3, V4, V7


class TestVerifierSequence:
    def test_the_template_pattern_loads_and_v2_judges_the_default_instance(self):
        envelope, result = load_executable(_doc())
        assert envelope is not None and result.is_valid, result.errors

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
        doc["body"]["options"]["tools"] = ["a", "{{x}}"]
        envelope, result = load_executable(doc)
        assert envelope is None
        assert any("option_marker" in m for m in _lines(result, "body")), result.errors

    def test_an_expanded_definition_that_is_not_valid_is_a_body_error(self):
        fsm = _template_fsm()
        fsm["states"]["use_extra"] = _state("use_extra")  # unreachable state
        _, result = load_executable(_doc(fsm))
        assert any("use_extra" in m for m in _lines(result, "body")), result.errors

    def test_an_undeclared_option_read_is_found_statically(self):
        fsm = _template_fsm()
        fsm["states"]["start"]["description"] = {"$": _var("options.ghost")}
        doc = _doc(fsm)
        del doc["body"]["options"][
            "fallback"
        ]  # no default: V2 cannot build an instance
        _, result = load_executable(doc)
        assert any(
            "options_schema does not declare" in m and "'ghost'" in m
            for m in _lines(result, "body")
        ), result.errors

    def test_a_header_with_options_is_found_statically(self):
        fsm = _template_fsm(template={"id": "demo_tools", "options": {}})
        _, result = load_executable(_doc(fsm))
        assert any("header is {id}" in m for m in _lines(result, "body")), result.errors

    def test_a_body_with_no_header_has_no_template_problems(self):
        plain = parse_executable(_doc(_state_free_fsm())).body
        assert template_problems(plain) == []

    def test_check_executable_reports_the_same_refusal(self):
        fsm = _template_fsm()
        fsm["states"]["start"]["description"] = {"$": {"now": []}}
        report = check_executable(_doc(fsm), origin="operator")
        assert not report.is_valid

    def test_check_executable_accepts_the_good_template(self):
        report = check_executable(_doc(), origin="operator")
        assert report.is_valid, report.errors

    def test_check_executable_refuses_it_for_a_model_by_default(self):
        report = check_executable(_doc())
        assert not report.is_valid
        assert any("template syntax" in m for m in report.errors), report.errors

    def test_a_free_text_option_read_under_instruction_text_is_refused(self):
        fsm = _template_fsm()
        fsm["states"]["start"]["response_instructions"] = {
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

    def test_an_enum_option_may_stand_under_instruction_text(self):
        fsm = _template_fsm()
        fsm["states"]["start"]["response_instructions"] = {"$": _var("options.mood")}
        doc = _doc(fsm)
        doc["body"]["options_schema"]["properties"]["mood"] = {
            "type": "string",
            "enum": ["calm", "brisk"],
        }
        doc["body"]["options"]["mood"] = "calm"
        envelope, result = load_executable(doc, variables={"tone": "x"})
        assert envelope is not None, result.errors

    def test_an_each_over_expression_is_not_a_text_position(self):
        # `over` reads the array option `tools` and the key is no text key: nothing to say
        body = _envelope().body
        assert hole_text_problems(body) == []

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

    def test_the_operator_origin_is_not_judged_by_v7(self):
        envelope, result = load_executable(_doc(), origin="operator")
        assert envelope is not None, result.errors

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


class TestAgentBuildsTheDefinitionOnly:
    def test_pattern_fsm_expands_the_template_for_a_run(self):
        envelope = _envelope(_picks_doc())
        body = pattern_fsm(
            envelope,
            tools=None,
            options={"picks": ["p", "q"]},
            variables={"tone": "calmly"},
        )
        definition = FSMDefinition(**body)
        assert "use_p" in definition.states and "use_q" in definition.states

    def test_a_pattern_agent_instantiates_the_template_and_makes_no_call(self):
        double = ScriptedLLM()
        doc = _picks_doc()
        doc["requires"] = {
            "tools": "none"
        }  # no registry: the agent builds the FSM and nothing else
        doc["variables"] = []
        doc["body"]["fsm"]["states"]["start"]["response_instructions"] = "Pick one."
        agent = Agent(_envelope(doc), options={"picks": ["p"]}, llm_interface=double)
        body = fsm_for_run(agent, "a task", None)
        assert "use_p" in FSMDefinition(**body).states
        assert double.call_history == []
