"""The load sequence of a ``pattern`` executable: V2 on instances, V3, V4 and V7 (plan a555dcfe D-012).

A pattern is a template, so V2 judges the FSM it would run with every default and with every
variant applied; V3 resolves the names it requires, refuses a handler name and holds the ``hitl``
capability and a ``call`` state that sets ``approval_required`` equal; V4 keeps free text out of instruction text
except through a declared ``{{variable}}``; V7 refuses, for a document a model wrote, every field
that binds code or reaches the driver, whatever the document claims. These rows guard the HITL
census rule and the fail-closed rule of V7 (D6).
"""

from __future__ import annotations

import ast
import copy
import json
from pathlib import Path
from typing import Any

import pytest

from fsm_llm.core.definitions.executable import adapter_label
from fsm_llm.core.verify.executable import load_executable
from fsm_llm.core.verify.executable_pattern import TEXT_KEYS
from fsm_llm.core.verify.validator import FSMValidator
from tests.test_fsm_llm import kind_corpus as kc

_ROOT = Path(__file__).resolve().parents[2]
_ALL = lambda category, name: True  # noqa: E731  every name resolves


def _fsm() -> dict[str, Any]:
    start = kc._state(
        "start",
        response_instructions="Say hello {{tone}}.",
        transitions=[
            kc._go(
                "done",
                priority=_opt("priority"),
                conditions=kc._when(
                    "n", {"==": [{"var": "n"}, _opt("limit")]}, "n reached"
                ),
            )
        ],
    )
    fsm = kc._fsm("Pat", "start", start, kc._state("done"))
    return {"template": {"id": "pat"}, **fsm}


def _opt(name: str) -> dict[str, Any]:
    """The expression that reads the option *name*."""
    return {"$": {"var": f"options.{name}"}}


_GATE = "pay"


def _gate_state() -> dict[str, Any]:
    """A ``call`` state that asks for approval of what it applies."""
    return kc._state(
        _GATE,
        call={"target": "pay_tool", "on_failure": "done"},
        set={"approval_required": True},
        transitions=[
            kc._go(
                "done",
                conditions=kc._when(
                    "call_result",
                    {
                        "in": [
                            {"var": "call_result.status"},
                            ["ok", "failed", "aborted"],
                        ]
                    },
                    "the call ended",
                ),
            )
        ],
    )


_GATE_VARIANT = [
    {"op": "add", "path": f"/states/{_GATE}", "value": _gate_state()},
    {
        "op": "replace",
        "path": "/states/start/transitions/0/target_state",
        "value": _GATE,
    },
]


def _body(**over: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "fsm": _fsm(),
        "options_schema": {
            "properties": {
                "limit": {"type": "integer", "minimum": 1, "maximum": 50},
                "priority": {"type": "integer", "minimum": 1, "maximum": 900},
            }
        },
        "options": {"limit": 3, "priority": 100},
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


def _lines(result, tag: str, severity: str = "errors") -> list[str]:
    return [m for m in getattr(result, severity) if m.startswith(f"[{tag}]")]


def _loads(doc: object, **kw: Any):
    envelope, result = load_executable(doc, **kw)
    assert envelope is not None and result.is_valid, result.errors
    return envelope


def _refused(doc: object, tag: str, needle: str, **kw: Any) -> str:
    """The document is refused with exactly one line of *tag* holding *needle*."""
    envelope, result = load_executable(doc, **kw)
    assert envelope is None and not result.is_valid
    lines = _lines(result, tag)
    assert len(lines) == 1, result.errors
    assert needle in lines[0], lines[0]
    return lines[0]


class TestV2LoadsTheDefaultInstance:
    def test_an_expression_in_json_logic_loads_on_its_default_instance(self):
        template = _fsm()
        assert not FSMValidator(template).validate().is_valid  # no option is bound

        envelope = _loads(_doc())

        assert adapter_label(envelope) == "pattern"

    def test_the_default_instance_is_what_the_body_check_reads(self):
        doc = _doc()
        doc["body"]["options"]["limit"] = 3
        doc["body"]["fsm"]["states"]["start"]["required_context_keys"] = _opt(
            "limit"
        )  # an integer where a list belongs

        _, result = load_executable(doc)

        assert not result.is_valid
        assert _lines(result, "body"), result.errors

    def test_a_declared_variable_is_left_as_written_without_values_and_filled_with_them(
        self,
    ):
        _, bare = load_executable(_doc())
        _, filled = load_executable(_doc(), variables={"tone": "calmly"})

        assert bare.is_valid and filled.is_valid
        assert any("not filled" in m for m in bare.info)
        assert not any("not filled" in m for m in filled.info)

    def test_a_bad_value_set_refuses_once_and_builds_nothing(self):
        envelope, result = load_executable(_doc(), variables={"other": "x"})

        assert envelope is None
        assert _lines(result, "variables")
        assert not _lines(result, "body")

    def test_an_option_with_no_default_is_one_body_line(self):
        doc = _doc()
        del doc["body"]["options"]["limit"]

        line = _refused(doc, "body", "have no value and no default")

        assert "'limit'" in line and "default instance" in line

    def test_an_instance_with_every_variant_applied_is_checked_too(self):
        doc = _doc()
        doc["body"]["variants"] = {
            "broken": [
                {
                    "op": "replace",
                    "path": "/states/start/transitions/0/target_state",
                    "value": "nowhere",
                }
            ]
        }

        _, result = load_executable(doc)

        assert not result.is_valid
        assert any(
            m.startswith("[body] with every variant applied:") for m in result.errors
        ), result.errors

    def test_a_default_instance_error_is_not_said_twice(self):
        doc = _doc()
        doc["body"]["fsm"]["states"]["orphan"] = kc._state("orphan")
        doc["body"]["variants"] = {
            "noop": [{"op": "test", "path": "/name", "value": "Pat"}]
        }

        _, result = load_executable(doc)

        assert not any("with every variant applied" in m for m in result.errors)
        assert any("orphan" in m for m in _lines(result, "body"))

    def test_a_variant_patch_that_is_refused_is_one_body_line(self):
        doc = _doc()
        doc["body"]["variants"] = {"bad": [{"op": "remove", "path": "/states/missing"}]}

        line = _refused(doc, "body", "cannot be built")

        assert "'bad'" in line and "/states/missing" not in line

    def test_a_good_variant_is_valid_and_the_variants_are_never_checked_alone(self):
        doc = _doc()
        doc["body"]["variants"] = {"approval": copy.deepcopy(_GATE_VARIANT)}
        doc["capabilities"] = ["hitl"]

        _loads(doc, resolver=_ALL)

    def test_the_validators_result_for_a_template_is_the_loaders(
        self, tmp_path, capsys
    ):
        from fsm_llm.core.verify.cli import main

        good = tmp_path / "good.json"
        good.write_text(json.dumps(_doc()), encoding="utf-8")

        assert main(str(good)) == 0
        assert json.loads(capsys.readouterr().out)["is_valid"] is True


class TestV3Names:
    def _named(self) -> dict[str, Any]:
        doc = _doc()
        doc["requires"] = {"tools": ["a"], "callables": ["b"], "executables": ["c"]}
        return doc

    def test_a_template_with_no_name_loads_with_no_resolver(self):
        _loads(_doc())

    def test_names_with_no_resolver_are_not_refused_and_nothing_is_said(self):
        _, result = load_executable(self._named())

        assert result.is_valid, result.errors
        assert not [m for m in result.info if m.startswith("[names]")]

    def test_each_name_goes_through_the_resolver_once_by_category(self):
        calls: list[tuple[str, str]] = []

        def resolver(category: str, name: str) -> bool:
            calls.append((category, name))
            return True

        envelope, result = load_executable(self._named(), resolver=resolver)

        assert envelope is not None and result.is_valid, result.errors
        assert sorted(calls) == [
            ("callables", "b"),
            ("executables", "c"),
            ("tools", "a"),
        ]

    def test_a_name_the_resolver_does_not_know_is_refused_by_category(self):
        known = {("tools", "a"), ("executables", "c")}

        line = _refused(
            self._named(),
            "names",
            "callables name 'b' does not resolve",
            resolver=lambda c, n: (c, n) in known,
        )

        assert line.startswith("[names]")

    def test_a_handler_name_is_refused_with_or_without_a_resolver(self):
        doc = _doc()
        doc["requires"] = {"handlers": ["agents.after", "agents.before"]}

        for kw in ({}, {"resolver": _ALL}):
            _, result = load_executable(doc, **kw)

            assert not result.is_valid
            assert _lines(result, "schema") == [
                "[schema] requires.handlers: Extra inputs are not permitted"
            ]

    @pytest.mark.parametrize("origin", ["operator", "model"])
    def test_a_handler_binding_is_a_schema_error_in_every_origin(self, origin):
        """Handler bindings left with the handler library: a file that has them does not load."""
        doc = _doc()
        doc["body"]["handlers"] = [
            {"handler": "agents.limiter", "on": "state", "states": ["start"]}
        ]

        envelope, result = load_executable(doc, origin=origin, resolver=_ALL)

        assert envelope is None
        assert any("body.handlers: Extra" in m for m in _lines(result, "schema")), (
            result.errors
        )

    @pytest.mark.parametrize("origin", ["operator", "model"])
    def test_a_generator_is_a_schema_error_in_every_origin(self, origin):
        """No document names code that writes its FSM: the body refuses an unknown field, so a
        model (V7) or an operator who writes ``generator`` is refused before anything runs."""
        doc = _doc()
        del doc["body"]["fsm"]
        doc["body"]["generator"] = "g.evil"

        envelope, result = load_executable(doc, origin=origin, resolver=_ALL)

        assert envelope is None
        assert any("body.generator: Extra" in m for m in _lines(result, "schema")), (
            result.errors
        )

    def test_the_tools_of_an_instance_are_checked_against_requires_tools(self):
        doc = _doc(
            body={"fsm": kc._tool_fsm(), "agent": {}},
            requires={"tools": ["add"]},
            variables=[],
        )

        line = _refused(doc, "names", "llm tools")

        assert "'lookup'" in line


def _gate_doc(*, claim: bool, state: str) -> dict[str, Any]:
    """state: 'base' (in the template), 'variant' (added by a variant) or 'none'."""
    doc = _doc()
    body = doc["body"]
    if state == "base":
        body["fsm"]["states"][_GATE] = _gate_state()
        body["fsm"]["states"]["start"]["transitions"][0]["target_state"] = _GATE
    elif state == "variant":
        body["variants"] = {"approval": copy.deepcopy(_GATE_VARIANT)}
    if claim:
        doc["capabilities"] = ["hitl"]
    return doc


class TestTheHitlRule:
    @pytest.mark.parametrize("state", ["base", "variant"])
    def test_a_claim_and_a_gate_call_state_agree(self, state):
        _loads(_gate_doc(claim=True, state=state), resolver=_ALL)

    def test_no_claim_and_no_gate_call_state_agree(self):
        _loads(_gate_doc(claim=False, state="none"))

    def test_a_hitl_claim_with_no_gate_call_state_is_refused(self):
        _refused(_gate_doc(claim=True, state="none"), "names", "claims hitl")

    @pytest.mark.parametrize("state", ["base", "variant"])
    def test_a_gate_call_state_with_no_claim_is_refused(self, state):
        _refused(
            _gate_doc(claim=False, state=state),
            "names",
            "does not claim hitl",
            resolver=_ALL,
        )

    def test_a_variant_that_adds_no_call_state_leaves_the_claim_unbacked(self):
        doc = _gate_doc(claim=True, state="variant")
        doc["body"]["variants"]["approval"] = [
            {"op": "test", "path": "/name", "value": "Pat"}
        ]

        _refused(doc, "names", "claims hitl", resolver=_ALL)

    def test_a_flag_on_a_state_that_is_no_call_backs_no_claim(self):
        doc = _gate_doc(claim=True, state="none")
        doc["body"]["fsm"]["states"]["start"]["set"] = {"approval_required": True}

        _refused(doc, "names", "claims hitl", resolver=_ALL)

    def test_an_operator_and_a_model_document_meet_the_same_rule(self):
        doc = _gate_doc(claim=True, state="none")

        for origin in ("operator", "model"):
            _, result = load_executable(doc, origin=origin, resolver=_ALL)
            assert any("claims hitl" in m for m in result.errors)


class TestV4TextChannel:
    def test_an_undeclared_variable_in_a_template_is_an_error(self):
        doc = _doc()
        doc["body"]["fsm"]["states"]["start"]["purpose"] = "Begin {{mood}}."

        line = _refused(doc, "variables", "{{mood}} is not a declared variable")

        assert "only a declared variable" in line

    def test_the_same_text_in_an_fsm_executable_stays_a_warning(self):
        fsm = kc._fsm("F", "a", kc._state("a", purpose="Begin {{mood}}."))
        _, result = load_executable(
            {
                "schema": "fsm-llm/executable",
                "schema_version": "2.0",
                "id": "plain",
                "body": {"fsm": fsm},
            }
        )

        assert result.is_valid
        assert any("{{mood}} is not a declared variable" in m for m in result.warnings)

    def test_a_caller_input_in_a_variant_is_refused(self):
        doc = _doc(contract={"inputs": ["task"]})
        doc["body"]["variants"] = {
            "x": [
                {
                    "op": "replace",
                    "path": "/states/start/purpose",
                    "value": "Work on {{task}}.",
                }
            ]
        }

        _refused(doc, "inputs", "{{task}}, a caller input")

    @pytest.mark.parametrize("key", TEXT_KEYS)
    def test_a_free_text_option_under_a_text_key_is_refused(self, key):
        doc = _doc()
        doc["body"]["options_schema"]["properties"]["text"] = {"type": "string"}
        doc["body"]["options"]["text"] = "hello"
        state = doc["body"]["fsm"]["states"]["done"]
        if key == "persona":
            doc["body"]["fsm"]["persona"] = _opt("text")
        elif (
            key == "instructions"
        ):  # a field extraction carries `extraction_instructions`
            state["field_extractions"] = [
                {
                    "field_name": "f",
                    "field_type": "str",
                    "instructions": _opt("text"),
                }
            ]
        else:
            state[key] = _opt("text")

        line = _refused(doc, "inputs", f"sits under {key!r} in fsm")

        assert "'text'" in line and "declared {{variable}}" in line

    def test_an_expression_in_a_variant_op_value_is_judged_by_the_path(self):
        doc = _doc()
        doc["body"]["options_schema"]["properties"]["text"] = {"type": "string"}
        doc["body"]["options"]["text"] = "hello"
        doc["body"]["variants"] = {
            "swap": [
                {
                    "op": "replace",
                    "path": "/states/start/response_instructions",
                    "value": _opt("text"),
                }
            ]
        }

        _refused(doc, "inputs", "variant 'swap'")

    def test_other_options_and_listed_strings_may_sit_there_or_anywhere(self):
        doc = _doc()
        props = doc["body"]["options_schema"]["properties"]
        props["mode"] = {"type": "string", "enum": ["calm", "brisk"]}
        props["target"] = {"type": "string"}
        props["names"] = {"type": "array", "items": {"type": "string"}}
        doc["body"]["options"].update(mode="calm", target="done", names=["n"])
        states = doc["body"]["fsm"]["states"]
        states["done"]["purpose"] = _opt("mode")  # a listed vocabulary
        states["start"]["transitions"][0]["target_state"] = _opt("target")
        states["start"]["required_context_keys"] = _opt("names")

        _loads(doc)


_REFUSED_FIELDS: dict[str, tuple[Any, str]] = {
    "variants": (
        lambda b: b.update(
            variants={"v": [{"op": "replace", "path": "/description", "value": "x"}]}
        ),
        "body.variants is set",
    ),
    "options_schema": (
        lambda b: b.update(
            options_schema={"properties": {"knob": {"type": "integer"}}},
            options={"knob": 1},
        ),
        "body.options_schema declares options",
    ),
    "context_seed": (
        lambda b: b.update(agent={"context_seed": {"k": 1}}),
        "body.agent.context_seed is set",
    ),
}


def _plain_doc() -> dict[str, Any]:
    """A pattern with no option and no template: the control a model could write."""
    fsm = kc._fsm(
        "Plain",
        "start",
        kc._state("start", transitions=[kc._go("done")]),
        kc._state("done"),
    )
    return _doc(variables=[], body={"fsm": fsm, "agent": {}})


def _with_field(field: str, **header: Any) -> dict[str, Any]:
    doc = _plain_doc()
    _REFUSED_FIELDS[field][0](doc["body"])
    doc.update(header)
    return doc


class TestV7RefusesWhatBindsCode:
    def test_a_plain_pattern_a_model_wrote_loads(self):
        envelope, result = load_executable(_plain_doc(), origin="model")

        assert envelope is not None and result.is_valid, result.errors

    @pytest.mark.parametrize("field", sorted(_REFUSED_FIELDS))
    def test_a_model_document_with_the_field_is_refused_and_an_operator_one_loads(
        self, field
    ):
        doc = _with_field(field)

        envelope, result = load_executable(doc, origin="model", resolver=_ALL)
        lines = _lines(result, "model")

        assert envelope is None and not result.is_valid
        assert len(lines) == 1 and _REFUSED_FIELDS[field][1] in lines[0], lines
        operator, report = load_executable(doc, origin="operator", resolver=_ALL)
        assert operator is not None and report.is_valid, report.errors

    @pytest.mark.parametrize("field", sorted(_REFUSED_FIELDS))
    @pytest.mark.parametrize(
        "claims",
        [
            {"requires": {"tools": "none"}},
            {"requires": {"tools": []}},
            {"requires": {"tools": "none"}, "lifecycle": "draft", "capabilities": []},
            {"contract": {"inputs": ["k"], "outputs": ["k"]}},
            {"requires": {"tools": "none"}, "capabilities": ["tools"]},
        ],
        ids=["none", "empty", "all-quiet", "contract", "tools-claim"],
    )
    def test_no_claim_of_the_document_lifts_the_refusal(self, field, claims):
        doc = _with_field(field, **claims)

        _, result = load_executable(doc, origin="model", resolver=_ALL)

        assert any(_REFUSED_FIELDS[field][1] in m for m in _lines(result, "model")), (
            result.errors
        )

    def test_roles_in_a_template_and_in_its_instances_are_refused_for_a_model(self):
        """Roles per phase (plan 32019baf step 5): the FSM template of a pattern goes through
        the same V7 body check as an `fsm` body, so a roles table or a state role is refused
        once per place that is read (the template and each built instance, deduplicated)."""
        doc = _plain_doc()
        fsm = doc["body"]["fsm"]
        fsm["roles"] = {"r": {"persona": "x"}}
        fsm["states"]["start"]["role"] = "r"

        _, result = load_executable(doc, origin="model", resolver=_ALL)
        operator, report = load_executable(doc, origin="operator", resolver=_ALL)

        assert _lines(result, "model") == [
            "[model] body.fsm sets a roles table: a model may not",
            "[model] state 'start' names a role: a model may not set one",
        ]
        assert operator is not None and report.is_valid, report.errors

    def test_a_roles_key_beside_the_template_is_no_way_in(self):
        """The pattern body is closed (`extra="forbid"`): `roles` outside `fsm` is a schema error
        in every origin, so it cannot ride around the V7 check."""
        doc = _plain_doc()
        doc["body"]["roles"] = {"r": {"persona": "x"}}

        for origin in ("model", "operator"):
            envelope, result = load_executable(doc, origin=origin, resolver=_ALL)

            assert envelope is None
            assert any("body.roles: Extra" in m for m in _lines(result, "schema")), (
                result.errors
            )

    def test_a_handler_listed_in_requires_is_refused_without_a_binding(self):
        doc = _plain_doc()
        doc["requires"] = {"handlers": ["evil.exec"]}

        _refused(
            doc,
            "schema",
            "requires.handlers: Extra inputs",
            origin="model",
            resolver=_ALL,
        )

    def test_a_model_document_with_a_non_draft_lifecycle_is_refused_as_before(self):
        doc = _plain_doc()
        doc["lifecycle"] = "verified"

        _refused(doc, "model", "lifecycle", origin="model")

    def test_a_name_in_a_refusal_is_capped_and_stripped(self):
        doc = _plain_doc()
        doc["requires"] = {"evil\x1b[31m" + "x" * 500: []}

        _, result = load_executable(doc, origin="model", resolver=_ALL)

        line = _lines(result, "schema")[0]
        assert "evil" in line and "\x1b" not in line and len(line) < 400

    @pytest.mark.parametrize("origin", ["operator", "model"])
    @pytest.mark.parametrize(
        ("agent", "needle"),
        [
            ({"agent_type": "react"}, "body.agent.agent_type: Extra inputs"),
            (
                {"run_output_keys": ["final_answer"]},
                "body.agent.run_output_keys: Extra inputs",
            ),
            ({"seconds_exempt": ["start"]}, "body.agent.seconds_exempt: Extra inputs"),
        ],
    )
    def test_a_run_field_that_no_longer_exists_is_refused_at_every_origin(
        self, agent, needle, origin
    ):
        doc = _plain_doc()
        doc["body"]["agent"] = agent

        _refused(doc, "schema", needle, origin=origin, resolver=_ALL)


class TestTheValidatorIsNeverStricterThanTheLoader:
    @pytest.fixture(autouse=True)
    def _keep_logging_state(self, monkeypatch):
        import fsm_llm.core.verify.cli as cli_module
        from fsm_llm.logging import logger

        monkeypatch.setattr(cli_module, "setup_cli_logging", lambda level: 0)
        yield
        logger.disable("fsm_llm")

    def _cases(self) -> dict[str, dict[str, Any]]:
        bound = _doc()
        bound["requires"] = {"handlers": ["agents.after"]}
        missing_default = _doc()
        del missing_default["body"]["options"]["limit"]
        return {
            "template": _doc(),
            "plain": _plain_doc(),
            "bound": bound,
            "gate": _gate_doc(claim=True, state="base"),
            "claim only": _gate_doc(claim=True, state="none"),
            "no default": missing_default,
        }

    def test_the_cli_agrees_with_the_loader_on_every_document(self, tmp_path, capsys):
        from fsm_llm.core.verify.cli import main

        for name, doc in self._cases().items():
            path = tmp_path / f"{name.replace(' ', '_')}.json"
            path.write_text(json.dumps(doc), encoding="utf-8")
            loader = load_executable(doc)[1]

            code = main(str(path))
            report = json.loads(capsys.readouterr().out)

            assert (code == 0) == loader.is_valid, name
            assert report["is_valid"] is loader.is_valid, name

    def test_nothing_the_cli_refuses_for_a_name_loads_through_the_loader_by_default(
        self,
    ):
        # the loader and the CLI call one function: a handler name is refused by both
        envelope, _ = load_executable(self._cases()["bound"])
        assert envelope is None


class TestNoRouteBuildsAnExecutableFromAPatternWithoutAnAdapter:
    """Step 6 pinned "no registry serves a pattern yet"; since plan a555dcfe step 9 the agents
    package registers the ``pattern`` kind, so the fail-closed row asks a registry with none."""

    def test_a_registry_with_no_adapter_for_the_kind_refuses_the_document(self):
        from fsm_llm.core.names import NameRegistry
        from fsm_llm.engine.executables.protocol import ExecutableKindError
        from fsm_llm.engine.executables.registry import ExecutableRegistry

        registry = ExecutableRegistry(kinds=NameRegistry("executable_kinds"))

        with pytest.raises(ExecutableKindError):
            registry.add_document(_doc(), variables={"tone": "x"})
        assert registry.resolve_target("demo/pattern") is None


def test_the_pattern_checks_import_no_engine_and_call_no_model():
    path = _ROOT / "src" / "fsm_llm" / "core" / "verify" / "executable_pattern.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    imported = {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module
    }

    forbidden = ("fsm_llm.engine", "fsm_llm.llm", "fsm_llm.agents", "fsm_llm.synthesis")
    assert [m for m in imported if m.startswith((*forbidden, "litellm"))] == []
