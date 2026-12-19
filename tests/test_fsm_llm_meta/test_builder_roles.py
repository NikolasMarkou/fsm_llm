"""The safety core of a model-written role (plan 32019baf step 28, D-018, D-019).

``meta/builder/roles.py`` is the one place where model-proposed role text becomes a role of
the document. Every refusal is an error line and never a silent repair; the operator gate (the
facts) and the unchanged G5 and V7 are proven here, the compile of a build reply is step 29's.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest

from fsm_llm.core.verify.executable import load_executable
from fsm_llm.core.verify.roles import RoleFacts
from fsm_llm.meta.builder.roles import (
    compile_role,
    compile_roles,
)
from fsm_llm.meta.constants import MetaDefaults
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


class TestRefused:
    def test_a_missing_name(self):
        assert any("Role name" in e for e in _errors({"persona": "x"}))

    def test_a_persona_only_role_with_no_facts_is_refused_too(self):
        _errors({"name": "r", "persona": "x"}, None)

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
