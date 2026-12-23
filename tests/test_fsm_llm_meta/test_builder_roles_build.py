"""Roles in a build, ON (plan 32019baf, step 29, D-018, D-019).

With the operator's names-only facts the FSM build may define roles and state roles: the schema
and the prompt offer them, the assembly compiles them through ``meta/builder/roles.py``, the SAME
facts go to every ``check_fsm(catalog=)`` and the repair loop sees every refusal. With ``roles=None``
nothing changes (the byte differential is ``test_builder_prompt_bytes.py``).
"""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest

from fsm_llm.core.verify.check import check_fsm
from fsm_llm.core.verify.executable import load_executable
from fsm_llm.core.verify.roles import RoleFacts
from fsm_llm.meta.builder import MetaBuilderAgent
from fsm_llm.meta.builders.fsm import _FsmDocument
from fsm_llm.meta.definitions import ArtifactType, MetaBuilderConfig
from fsm_llm.meta.exceptions import BuilderError
from fsm_llm.meta.prompts import (
    build_artifact_prompt,
)
from fsm_llm.synthesis.policy import SynthesisPolicy, check_policy

from .conftest import ScriptedMetaLLM, assemble_reply

FACTS = RoleFacts(connections=("fast", "strong"), tools={}, approvals={})
NO_MODELS = RoleFacts(connections=(), tools={}, approvals={})

REPLY: dict[str, Any] = {
    "name": "Bot",
    "description": "A bot with two voices",
    "roles": [
        {
            "name": "greeter",
            "persona": "Warm and brief.",
            "model": "fast",
            "context_scope": {"read_keys": ["topic"]},
        },
        {"name": "closer", "instructions": "Say goodbye in one line."},
    ],
    "states": [
        {
            "state_id": "start",
            "description": "Greet",
            "purpose": "Greet the user",
            "response_instructions": "Greet and ask what they need",
            "role": "greeter",
        },
        {
            "state_id": "end",
            "description": "Bye",
            "purpose": "Close",
            "response_instructions": "Say goodbye",
            "role": "closer",
        },
    ],
    "transitions": [
        {"from_state": "start", "target_state": "end", "description": "Done"}
    ],
}


def _reply(**changes: Any) -> dict[str, Any]:
    return {**copy.deepcopy(REPLY), **changes}


def _agent(
    llm: ScriptedMetaLLM, roles: RoleFacts | None = FACTS, rounds: int = 0
) -> MetaBuilderAgent:
    return MetaBuilderAgent(
        MetaBuilderConfig(model="m", max_repair_rounds=rounds),
        llm_interface=llm,
        roles=roles,
    )


def _run(reply: Any, roles: RoleFacts | None = FACTS):
    llm = ScriptedMetaLLM(builds=[json.dumps(reply)])
    return _agent(llm, roles).run("a bot with two voices"), llm


def _assemble(reply: Any, roles: RoleFacts | None = FACTS):
    """``(document, outcome, errors)`` of one reply through the real assembly."""
    outcome, errors, draft = assemble_reply(ArtifactType.FSM, json.dumps(reply), roles)
    return draft.document, outcome, errors


def _walk(node: Any):
    """Every key of a JSON structure, depth first."""
    if isinstance(node, dict):
        for key, value in node.items():
            yield key
            yield from _walk(value)
    elif isinstance(node, list):
        for item in node:
            yield from _walk(item)


class TestSchemaAndPrompt:
    def test_with_no_connection_the_prompt_says_to_leave_model_out(self):
        prompt = build_artifact_prompt(ArtifactType.FSM, "a bot", roles=NO_MODELS)

        assert "<allowed model>" not in prompt
        assert "No model list is given, so leave model out." in prompt


class TestTheBuilder:
    def _builder(self) -> _FsmDocument:
        builder = _FsmDocument()
        builder.set_overview("B", "d")
        builder.set_role("voice", {"persona": "Calm."})
        builder.add_state("a", "A", "A", role="voice")
        builder.add_state("b", "B", "B")
        builder.add_transition("a", "b", "go")
        return builder

    def test_a_bad_role_name_is_refused(self):
        with pytest.raises(BuilderError, match="Role name"):
            _FsmDocument().set_role("bad name", {})

    def test_a_role_the_loader_would_refuse_is_refused(self):
        with pytest.raises(BuilderError, match="not a role"):
            _FsmDocument().set_role("r", {"model": "openai/gpt-4o"})


class TestAssemblyRolesOn:
    def test_a_model_that_is_not_a_connection_is_one_error_line(self):
        reply = _reply(roles=[{"name": "greeter", "model": "openai/gpt-4o"}])
        reply["states"] = [REPLY["states"][0], {**REPLY["states"][1], "role": None}]

        doc, outcome, errors = _assemble(reply)

        assert outcome == "invalid"
        assert any("not a connection the operator allows" in e for e in errors)
        assert "roles" not in doc

    def test_a_state_naming_a_refused_role_says_it_is_not_defined(self):
        reply = _reply(roles=[{"name": "greeter", "model": "nope"}])

        _, outcome, errors = _assemble(reply)

        assert outcome == "invalid"
        assert any("State 'start' role 'greeter' is not one of" in e for e in errors)

    def test_a_state_role_that_is_not_defined_is_an_error_and_the_state_is_kept(self):
        reply = _reply(roles=[])
        doc, outcome, errors = _assemble(reply)

        assert outcome == "invalid"
        assert sum("is not one of the roles defined" in e for e in errors) == 2
        assert set(doc["states"]) == {"start", "end"}
        assert "role" not in doc["states"]["start"]

    def test_a_call_only_field_in_a_role_is_refused(self):
        reply = _reply(roles=[{"name": "greeter", "tools": ["send_mail"]}])

        _, outcome, errors = _assemble(reply)

        assert outcome == "invalid"
        assert any("(refused: 'tools')" in e for e in errors)

    def test_more_than_eight_roles_are_refused(self):
        reply = _reply(roles=[{"name": f"r{i}"} for i in range(9)])

        doc, _, errors = _assemble(reply)

        assert len(doc["roles"]) == 8
        assert any("defines 9 roles" in e for e in errors)

    def test_a_control_character_in_a_role_text_is_refused(self):
        reply = _reply(roles=[{"name": "greeter", "persona": "hi\x1b[31m"}])

        _, outcome, errors = _assemble(reply)

        assert outcome == "invalid"
        assert any("holds control characters" in e for e in errors)

    def test_an_unused_role_is_a_warning_and_never_invalidates(self):
        reply = _reply()
        reply["roles"].append({"name": "spare", "persona": "Never used."})

        doc, outcome, _ = _assemble(reply)
        report = check_fsm(doc, catalog=FACTS)

        assert outcome == "valid" and report.is_valid
        assert [f.code for f in report.findings if f.code == "unused-role"] == [
            "unused-role"
        ]


class TestEndToEnd:
    def test_a_model_outside_the_facts_is_an_error_the_result_carries(self):
        reply = _reply(roles=[{"name": "greeter", "model": "gpt-4o"}])
        reply["states"][1]["role"] = None

        result, _ = _run(reply)

        assert not result.is_valid
        assert any(
            "not a connection the operator allows" in e
            for e in result.validation_errors
        )

    def test_the_repair_round_is_told_what_was_refused(self):
        bad = _reply(roles=[{"name": "greeter", "model": "gpt-4o"}])
        bad["states"][1]["role"] = None
        llm = ScriptedMetaLLM(builds=[json.dumps(bad), json.dumps(REPLY)])

        result = _agent(llm, rounds=2).run("a bot with two voices")
        first, second = llm.build_requests()
        repair = second.messages[-1]["content"]

        assert result.is_valid
        assert "not a connection the operator allows" in repair
        assert "fast, strong" in repair
        assert result.artifact["roles"]["greeter"]["model"] == "fast"
        assert second.response_format == first.response_format

    def test_malformed_facts_fail_at_construction(self):
        bad = RoleFacts(connections=("x",), tools={"t": {"nope": 1}}, approvals={})  # type: ignore[arg-type]

        with pytest.raises(ValueError):
            MetaBuilderAgent(roles=bad)


class TestGatesAreUntouchedAndTheBuilderIsOperatorOrigin:
    def _document(self) -> dict[str, Any]:
        result, _ = _run(REPLY)
        return result.artifact

    def test_g5_still_refuses_a_document_the_builder_wrote(self):
        findings = check_policy(self._document(), SynthesisPolicy())

        assert [(f.code, f.state) for f in findings if f.code.startswith("role")] == [
            ("roles-set", ""),
            ("role-set", "start"),
            ("role-set", "end"),
        ]

    def test_v7_still_refuses_it_at_origin_model_and_the_operator_loads_it(self):
        doc = {
            "schema": "fsm-llm/executable",
            "schema_version": "2.0",
            "id": "built",
            "body": {"fsm": self._document()},
        }

        envelope, result = load_executable(doc, origin="model", allow={})
        _, operator = load_executable(doc, origin="operator", allow={})

        assert envelope is None
        assert [m for m in result.errors if m.startswith("[model]")][:1] == [
            "[model] body.fsm sets a roles table: a model may not"
        ]
        assert operator.is_valid, operator.errors


def _ghost() -> dict[str, Any]:
    """A document whose role names a connection the facts do not hold: what the assembly can
    never write, so only the checker can judge it."""
    return {
        "name": "G",
        "description": "d",
        "initial_state": "a",
        "roles": {"r": {"model": "ghost"}},
        "states": {
            "a": {
                "id": "a",
                "description": "a",
                "conversation": {
                    "purpose": "a",
                    "response_instructions": "x",
                },
                "role": "r",
                "transitions": [{"target_state": "b", "description": "go"}],
            },
            "b": {
                "id": "b",
                "description": "b",
                "conversation": {
                    "purpose": "b",
                },
            },
        },
    }


class _Spy:
    def __init__(self, real: Any) -> None:
        self.real, self.catalogs = real, []

    def __call__(self, data: Any, *args: Any, **kwargs: Any) -> Any:
        self.catalogs.append(kwargs.get("catalog"))
        return self.real(data, *args, **kwargs)


class TestTheFiveCheckSitesTakeTheSameFacts:
    """One site that misses the facts makes the judge and the repair text disagree."""

    def _spy(self, monkeypatch, module: str) -> _Spy:
        spy = _Spy(check_fsm)
        monkeypatch.setattr(f"fsm_llm.meta.{module}.check_fsm", spy)
        return spy
