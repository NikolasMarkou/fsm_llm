"""The safety core of a model-written role (plan 32019baf step 28, D-018, D-019).

``agents/meta_builder/roles.py`` is the one place where model-proposed role text becomes a role of
the document. Every refusal is an error line and never a silent repair; the operator gate (the
facts) and the unchanged G5 and V7 are proven here, the compile of a build reply is step 29's.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest

from fsm_llm.agents.constants import MetaDefaults
from fsm_llm.agents.exceptions import BuilderError
from fsm_llm.agents.meta_builder.roles import (
    ROLE_SPEC_FIELDS,
    check_role_name,
    compile_role,
    compile_roles,
)
from fsm_llm.core.definitions import FSMDefinition, Role
from fsm_llm.core.verify.check import check_fsm
from fsm_llm.core.verify.executable import load_executable
from fsm_llm.core.verify.roles import RoleFacts
from fsm_llm.synthesis.policy import SynthesisPolicy, check_policy
from tests.test_fsm_llm_synthesis.conftest import good_fsm

FACTS = RoleFacts(connections=("fast", "strong"), tools={}, approvals={})
NO_CONNECTIONS = RoleFacts(connections=(), tools={}, approvals={})

MAXIMAL: dict[str, Any] = {
    "name": "reviewer",
    "persona": "A careful reviewer.",
    "instructions": "Check the draft line by line.\nName every defect.",
    "model": "strong",
    "context_scope": {"read_keys": ["draft", "topic"]},
}


def _errors(spec: object, facts: RoleFacts | None = FACTS) -> list[str]:
    role, errors = compile_role(spec, facts)
    assert role is None, role
    assert errors
    return errors


class TestRoleName:
    @pytest.mark.parametrize("name", ["writer", "R2", "_x", " padded ", "a" * 100])
    def test_an_identifier_is_accepted_and_stripped(self, name):
        assert check_role_name(name) == name.strip()

    @pytest.mark.parametrize(
        "name",
        [
            "",
            "   ",
            "two words",
            "a-b",
            "a.b",
            "1st",
            "naïve",
            "a" * 101,
            "x\x1b[31m",
            "x\ny",
            None,
            7,
            ["r"],
        ],
    )
    def test_anything_else_is_refused(self, name):
        with pytest.raises(BuilderError, match="Role name"):
            check_role_name(name)

    def test_the_message_never_carries_a_raw_control_character(self):
        with pytest.raises(BuilderError) as info:
            check_role_name("bad\x1b[31m\nname")
        assert "\x1b" not in str(info.value) and "\n" not in str(info.value)


class TestAccepted:
    def test_a_name_alone_is_a_role(self):
        assert compile_role({"name": "plain"}, FACTS) == ({}, [])

    def test_the_maximal_role_compiles_to_the_documents_own_field_names(self):
        role, errors = compile_role(MAXIMAL, FACTS)

        assert errors == []
        assert role == {
            "persona": "A careful reviewer.",
            "instructions": "Check the draft line by line.\nName every defect.",
            "model": "strong",
            "context_scope": {"read_keys": ["draft", "topic"]},
        }

    def test_the_compiled_dict_is_a_role_the_loader_accepts(self):
        role, _ = compile_role(MAXIMAL, FACTS)

        assert Role.model_validate(role).model == "strong"

    def test_unset_fields_are_left_out(self):
        spec = {
            "name": "r",
            "persona": "  ",
            "instructions": "",
            "model": None,
            "context_scope": {"read_keys": []},
        }

        assert compile_role(spec, FACTS) == ({}, [])

    def test_persona_and_instructions_are_stripped(self):
        role, _ = compile_role({"name": "r", "persona": "  hi \n"}, FACTS)

        assert role == {"persona": "hi"}

    def test_a_persona_only_role_needs_no_connection(self):
        assert compile_role({"name": "r", "persona": "x"}, NO_CONNECTIONS) == (
            {"persona": "x"},
            [],
        )

    def test_read_keys_are_deduplicated_in_order(self):
        role, _ = compile_role(
            {"name": "r", "context_scope": {"read_keys": ["b", "a", "b"]}}, FACTS
        )

        assert role == {"context_scope": {"read_keys": ["b", "a"]}}

    def test_the_longest_texts_the_loader_takes_are_accepted(self):
        role, errors = compile_role(
            {
                "name": "r",
                "persona": "p" * MetaDefaults.MAX_ROLE_PERSONA_CHARS,
                "instructions": "i" * MetaDefaults.MAX_ROLE_INSTRUCTIONS_CHARS,
            },
            FACTS,
        )

        assert errors == [] and role is not None

    def test_a_compiled_table_loads_in_a_document(self):
        roles, errors = compile_roles([MAXIMAL, {"name": "writer"}], FACTS)
        doc = good_fsm()
        doc["roles"] = roles
        doc["states"]["ask"]["role"] = "reviewer"
        doc["states"]["done"]["role"] = "writer"

        assert errors == []
        assert FSMDefinition.model_validate(doc).roles["reviewer"].model == "strong"
        assert check_fsm(doc, catalog=FACTS).is_valid


class TestRefused:
    def test_a_name_that_is_not_an_identifier(self):
        assert any("Role name" in e for e in _errors({"name": "bad name"}))

    def test_a_missing_name(self):
        assert any("Role name" in e for e in _errors({"persona": "x"}))

    @pytest.mark.parametrize("spec", [None, "reviewer", ["reviewer"], 3])
    def test_a_role_that_is_not_an_object_never_raises(self, spec):
        assert _errors(spec) == ["A role must be an object with a name"]

    def test_a_model_that_is_not_a_connection_of_the_facts(self):
        errors = _errors({"name": "r", "model": "openai/gpt-4o"})

        assert len(errors) == 1
        assert "not a connection the operator allows" in errors[0]
        assert "fast, strong" in errors[0]

    def test_a_model_with_no_connection_in_the_facts(self):
        errors = _errors({"name": "r", "model": "fast"}, NO_CONNECTIONS)

        assert "none are given" in errors[0]

    def test_a_model_with_no_facts_at_all_roles_are_off(self):
        errors = _errors({"name": "r", "model": "fast"}, None)

        assert errors == ["Roles are not enabled for this builder; no role is written"]

    def test_a_persona_only_role_with_no_facts_is_refused_too(self):
        _errors({"name": "r", "persona": "x"}, None)

    def test_a_model_of_the_wrong_type(self):
        assert _errors({"name": "r", "model": 5}) == ["Role 'r' model must be text"]

    @pytest.mark.parametrize("field", ["persona", "instructions"])
    @pytest.mark.parametrize(
        "text",
        [
            "ok\x1b[31mred",
            "bell\x07",
            "nul\x00",
            "carriage\rreturn",
            "zero​width",
            "bidi‮flip",
            "bom﻿x",
        ],
    )
    def test_control_characters_are_refused_not_stripped(self, field, text):
        errors = _errors({"name": "r", field: text})

        assert errors == [
            f"Role 'r' {field} holds control characters; write plain text "
            "(they are refused, not removed)"
        ]

    def test_a_newline_and_a_tab_are_plain_text(self):
        role, errors = compile_role({"name": "r", "instructions": "a\n\tb"}, FACTS)

        assert errors == [] and role == {"instructions": "a\n\tb"}

    @pytest.mark.parametrize(
        ("field", "cap"),
        [
            ("persona", MetaDefaults.MAX_ROLE_PERSONA_CHARS),
            ("instructions", MetaDefaults.MAX_ROLE_INSTRUCTIONS_CHARS),
        ],
    )
    def test_a_text_over_the_cap_is_refused_not_cut(self, field, cap):
        assert _errors({"name": "r", field: "x" * (cap + 1)}) == [
            f"Role 'r' {field} is over {cap} characters"
        ]

    def test_the_caps_are_the_loaders_own(self):
        from fsm_llm.constants import MAX_PERSONA_LENGTH
        from fsm_llm.core.definitions.role import ROLE_INSTRUCTIONS_MAX_LENGTH

        assert MetaDefaults.MAX_ROLE_PERSONA_CHARS == MAX_PERSONA_LENGTH
        assert MetaDefaults.MAX_ROLE_INSTRUCTIONS_CHARS == ROLE_INSTRUCTIONS_MAX_LENGTH

    @pytest.mark.parametrize("field", ["persona", "instructions"])
    def test_a_text_of_the_wrong_type(self, field):
        assert _errors({"name": "r", field: ["x"]}) == [
            f"Role 'r' {field} must be text"
        ]

    @pytest.mark.parametrize(
        "key",
        ["_hidden", "api_key", "has space", "1abc", "x" * 65, "", 5],
    )
    def test_a_read_key_that_check_context_key_refuses(self, key):
        errors = _errors({"name": "r", "context_scope": {"read_keys": [key]}})

        assert len(errors) == 1 and errors[0].startswith("Role 'r' read_keys: ")

    def test_every_bad_read_key_is_named_once(self):
        errors = _errors(
            {"name": "r", "context_scope": {"read_keys": ["ok", "_a", "b c"]}}
        )

        assert len(errors) == 2

    def test_more_read_keys_than_the_cap(self):
        keys = [f"k{i}" for i in range(MetaDefaults.MAX_ROLE_READ_KEYS + 1)]

        assert (
            "at most" in _errors({"name": "r", "context_scope": {"read_keys": keys}})[0]
        )

    def test_exactly_the_cap_of_read_keys_is_accepted(self):
        keys = [f"k{i}" for i in range(MetaDefaults.MAX_ROLE_READ_KEYS)]

        role, errors = compile_role(
            {"name": "r", "context_scope": {"read_keys": keys}}, FACTS
        )

        assert errors == [] and role == {"context_scope": {"read_keys": keys}}

    @pytest.mark.parametrize("scope", ["draft", ["draft"], 5, {"read_keys": "draft"}])
    def test_a_scope_of_the_wrong_shape(self, scope):
        assert len(_errors({"name": "r", "context_scope": scope})) == 1

    def test_write_keys_of_the_scope_are_not_offered(self):
        errors = _errors(
            {"name": "r", "context_scope": {"read_keys": ["a"], "write_keys": ["b"]}}
        )

        assert "read_keys only" in errors[0] and "'write_keys'" in errors[0]

    @pytest.mark.parametrize(
        ("key", "value"),
        [
            ("tools", ["send_mail"]),
            ("approval", "boss"),
            ("max_seconds", 5),
            ("extra", "x"),
        ],
    )
    def test_a_call_only_field_is_never_accepted(self, key, value):
        errors = _errors({"name": "r", "persona": "x", key: value})

        assert len(errors) == 1
        assert f"(refused: {key!r})" in errors[0]

    def test_the_spec_fields_are_exactly_the_five_the_builder_offers(self):
        assert ROLE_SPEC_FIELDS == (
            "name",
            "persona",
            "instructions",
            "model",
            "context_scope",
        )

    def test_a_malformed_facts_object_is_an_operator_bug_and_raises(self):
        bad = RoleFacts(connections=("x",), tools={"t": {"nope": 1}}, approvals={})  # type: ignore[arg-type]

        with pytest.raises(ValueError):
            compile_role({"name": "r"}, bad)

    def test_a_refused_role_is_never_half_written(self):
        role, errors = compile_role(
            {"name": "r", "persona": "fine", "model": "nope"}, FACTS
        )

        assert role is None and len(errors) == 1


class TestTheTable:
    def test_roles_keep_the_reply_order(self):
        roles, errors = compile_roles(
            [{"name": "b", "persona": "x"}, {"name": "a"}], FACTS
        )

        assert errors == [] and list(roles) == ["b", "a"]

    def test_a_name_defined_twice_reads_the_first_and_refuses_the_second(self):
        roles, errors = compile_roles(
            [{"name": "r", "persona": "first"}, {"name": "r", "persona": "second"}],
            FACTS,
        )

        assert roles == {"r": {"persona": "first"}}
        assert errors == ["Role 'r' is defined twice; only the first is read"]

    def test_a_refused_first_role_still_makes_the_name_taken(self):
        roles, errors = compile_roles(
            [{"name": "r", "model": "nope"}, {"name": "r", "persona": "ok"}], FACTS
        )

        assert roles == {}
        assert len(errors) == 2

    def test_a_good_role_survives_a_bad_neighbour(self):
        roles, errors = compile_roles(
            [{"name": "bad name"}, {"name": "ok", "persona": "x"}], FACTS
        )

        assert roles == {"ok": {"persona": "x"}} and len(errors) == 1

    def test_exactly_eight_roles_are_accepted(self):
        specs = [{"name": f"r{i}"} for i in range(MetaDefaults.MAX_ROLES)]

        roles, errors = compile_roles(specs, FACTS)

        assert MetaDefaults.MAX_ROLES == 8
        assert errors == [] and len(roles) == 8

    def test_the_ninth_role_is_refused_and_not_read(self):
        specs = [{"name": f"r{i}"} for i in range(MetaDefaults.MAX_ROLES + 1)]

        roles, errors = compile_roles(specs, FACTS)

        assert list(roles) == [f"r{i}" for i in range(8)]
        assert errors == [
            "The reply defines 9 roles; at most 8 are allowed and the rest are refused"
        ]

    def test_no_facts_refuses_the_whole_table_with_one_line(self):
        roles, errors = compile_roles([{"name": "a"}, {"name": "b"}], None)

        assert roles == {}
        assert errors == ["Roles are not enabled for this builder; no role is written"]

    def test_no_facts_and_no_roles_is_silent(self):
        assert compile_roles([], None) == ({}, [])

    def test_a_list_item_that_is_not_an_object_is_one_refusal(self):
        roles, errors = compile_roles(["writer", 5, None], FACTS)

        assert roles == {} and len(errors) == 3


def _role_document() -> dict[str, Any]:
    """A document the builder could write: a compiled table, worn by its two states."""
    roles, errors = compile_roles(
        [
            {"name": "asker", "persona": "Brisk and polite.", "model": "fast"},
            {
                "name": "closer",
                "instructions": "Say goodbye.",
                "context_scope": {"read_keys": ["answer"]},
            },
        ],
        FACTS,
    )
    assert errors == []
    doc = good_fsm()
    doc["roles"] = copy.deepcopy(roles)
    doc["states"]["ask"]["role"] = "asker"
    doc["states"]["done"]["role"] = "closer"
    return doc


class TestTheBuilderIsOperatorOriginAndG5AndV7StayShut:
    """D-018: the operator gate lives in the constructor and the facts. A document the builder
    writes is still a document with ``roles``: a MODEL that wrote the same bytes (synthesis, a
    model-origin executable) is refused by G5 and V7, which are untouched."""

    def test_the_builder_document_is_valid_for_the_operator(self):
        doc = _role_document()

        assert FSMDefinition.model_validate(doc).states["ask"].role == "asker"
        assert check_fsm(doc, catalog=FACTS).is_valid

    def test_g5_still_refuses_the_table_and_every_state_role(self):
        findings = check_policy(_role_document(), SynthesisPolicy())

        assert [(f.code, f.state) for f in findings] == [
            ("roles-set", ""),
            ("role-set", "ask"),
            ("role-set", "done"),
        ]

    def test_g5_refuses_a_persona_only_role_of_the_builder_too(self):
        doc = good_fsm()
        doc["roles"] = {"r": compile_role({"name": "r", "persona": "x"}, FACTS)[0]}

        assert [f.code for f in check_policy(doc, SynthesisPolicy())] == ["roles-set"]

    def test_v7_refuses_the_same_document_at_origin_model(self):
        envelope, result = load_executable(
            {
                "schema": "fsm-llm/executable",
                "schema_version": "2.0",
                "id": "built",
                "body": {"fsm": _role_document()},
            },
            origin="model",
            allow={},
        )

        assert envelope is None
        assert [m for m in result.errors if m.startswith("[model]")] == [
            "[model] body.fsm sets a roles table: a model may not",
            "[model] state 'ask' names a role: a model may not set one",
            "[model] state 'done' names a role: a model may not set one",
        ]

    def test_the_operator_origin_loads_the_same_document(self):
        envelope, result = load_executable(
            {
                "schema": "fsm-llm/executable",
                "schema_version": "2.0",
                "id": "built",
                "body": {"fsm": _role_document()},
            },
            origin="operator",
            allow={},
        )

        assert envelope is not None and result.is_valid, result.errors
