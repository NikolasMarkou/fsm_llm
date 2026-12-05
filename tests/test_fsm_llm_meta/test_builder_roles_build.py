"""Roles in a build, ON (plan 32019baf, step 29, D-018, D-019).

With the operator's names-only facts the FSM build may define roles and state roles: the schema
and the prompt offer them, the assembly compiles them through ``meta_builder/roles.py``, the SAME
facts go to every ``check_fsm(catalog=)`` and the repair loop sees every refusal. With ``roles=None``
nothing changes (the byte differential is ``test_builder_prompt_bytes.py``).
"""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest

from fsm_llm.agents.constants import MetaContextKeys as K
from fsm_llm.agents.constants import MetaDefaults
from fsm_llm.agents.definitions import ArtifactType, MetaBuilderConfig
from fsm_llm.agents.exceptions import BuilderError
from fsm_llm.agents.meta_builder import MetaBuilderAgent
from fsm_llm.agents.meta_builder.runs import RunMixin
from fsm_llm.agents.meta_builders import FSMArtifactBuilder
from fsm_llm.agents.meta_design import check_draft
from fsm_llm.agents.meta_design.editlane import EditLane
from fsm_llm.agents.meta_prompts import (
    ROLE_RULES,
    artifact_schema,
    build_artifact_prompt,
    build_response_format,
)
from fsm_llm.core.definitions import FSMDefinition
from fsm_llm.core.definitions.limits import ASCII_IDENTIFIER_PATTERN
from fsm_llm.core.verify.check import check_fsm
from fsm_llm.core.verify.executable import load_executable
from fsm_llm.core.verify.roles import RoleFacts
from fsm_llm.synthesis.policy import SynthesisPolicy, check_policy

from .conftest import ScriptedMetaLLM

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
    llm = ScriptedMetaLLM(intents=["fsm"], builds=[json.dumps(reply)])
    return _agent(llm, roles).run("a bot with two voices"), llm


def _assemble(reply: Any, roles: RoleFacts | None = FACTS):
    builder = FSMArtifactBuilder()
    outcome, errors = MetaBuilderAgent._assemble_reply(
        builder, ArtifactType.FSM, json.dumps(reply), roles
    )
    return builder, outcome, errors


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
    def test_the_schema_gains_roles_and_a_state_role(self):
        schema = artifact_schema(ArtifactType.FSM, FACTS)
        roles = schema["properties"]["roles"]
        role = roles["items"]["properties"]

        assert roles["type"] == "array" and roles["maxItems"] == MetaDefaults.MAX_ROLES
        assert roles["items"]["required"] == ["name"]
        assert set(role) == {
            "name",
            "persona",
            "instructions",
            "model",
            "context_scope",
        }
        assert role["name"]["pattern"] == ASCII_IDENTIFIER_PATTERN
        assert role["model"] == {"type": "string", "enum": ["fast", "strong"]}
        assert set(role["context_scope"]["properties"]) == {"read_keys"}
        state = schema["properties"]["states"]["items"]
        assert state["properties"]["role"]["pattern"] == ASCII_IDENTIFIER_PATTERN
        assert "role" not in state["required"]
        assert "roles" not in schema["required"]

    def test_a_call_only_field_is_never_offered(self):
        keys = set(_walk(artifact_schema(ArtifactType.FSM, FACTS)))

        assert {"tools", "approval", "max_seconds", "write_keys"}.isdisjoint(keys)

    def test_with_no_connection_the_schema_has_no_model(self):
        role = artifact_schema(ArtifactType.FSM, NO_MODELS)["properties"]["roles"][
            "items"
        ]["properties"]

        assert "model" not in role

    def test_the_response_format_carries_the_enum(self):
        schema = build_response_format(ArtifactType.FSM, roles=FACTS)["json_schema"][
            "schema"
        ]

        assert schema["properties"]["roles"]["items"]["properties"]["model"][
            "enum"
        ] == ["fast", "strong"]

    def test_the_schema_is_a_fresh_copy(self):
        artifact_schema(ArtifactType.FSM, FACTS)["properties"]["roles"].clear()

        assert "roles" in artifact_schema(ArtifactType.FSM, FACTS)["properties"]
        assert "roles" not in artifact_schema(ArtifactType.FSM)["properties"]

    @pytest.mark.parametrize("kind", [ArtifactType.WORKFLOW, ArtifactType.AGENT])
    def test_a_workflow_or_agent_is_never_given_roles(self, kind):
        assert artifact_schema(kind, FACTS) == artifact_schema(kind)
        assert build_response_format(kind, roles=FACTS) == build_response_format(kind)
        assert build_artifact_prompt(kind, "x", roles=FACTS) == build_artifact_prompt(
            kind, "x"
        )

    def test_the_prompt_gains_the_rules_and_the_allowed_models(self):
        prompt = build_artifact_prompt(ArtifactType.FSM, "a bot", roles=FACTS)

        assert ROLE_RULES in prompt
        assert "<allowed model>\n- fast\n- strong\n</allowed model>" in prompt
        assert "ONE name from the allowed model list" in prompt
        assert prompt.index("<allowed model>") < prompt.index("<instructions>")
        assert prompt.index(ROLE_RULES) < prompt.index("Output ONLY a JSON object")

    def test_with_no_connection_the_prompt_says_to_leave_model_out(self):
        prompt = build_artifact_prompt(ArtifactType.FSM, "a bot", roles=NO_MODELS)

        assert "<allowed model>" not in prompt
        assert "No model list is given, so leave model out." in prompt

    def test_the_default_prompt_and_format_have_no_role_text(self):
        prompt = build_artifact_prompt(ArtifactType.FSM, "a bot")

        assert ROLE_RULES not in prompt and "allowed model" not in prompt
        assert "role" not in json.dumps(build_response_format(ArtifactType.FSM))

    def test_the_rules_name_the_cap_and_no_call_only_field(self):
        assert str(MetaDefaults.MAX_ROLES) in ROLE_RULES
        for word in ("tools", "approval", "max_seconds"):
            assert word not in ROLE_RULES


class TestTheBuilder:
    def _builder(self) -> FSMArtifactBuilder:
        builder = FSMArtifactBuilder().set_overview("B", "d")
        builder.set_role("voice", {"persona": "Calm."})
        builder.add_state("a", "A", "A", role="voice")
        builder.add_state("b", "B", "B")
        builder.add_transition("a", "b", "go")
        return builder

    def test_to_dict_carries_roles_and_the_state_role(self):
        doc = self._builder().to_dict()

        assert doc["roles"] == {"voice": {"persona": "Calm."}}
        assert doc["states"]["a"]["role"] == "voice"
        assert "role" not in doc["states"]["b"]
        assert FSMDefinition.model_validate(doc).states["a"].role == "voice"

    def test_a_builder_with_no_role_emits_no_key(self):
        builder = FSMArtifactBuilder().set_overview("B", "d")
        builder.add_state("a", "A", "A")

        assert "roles" not in builder.to_dict()
        assert "role" not in builder.to_dict()["states"]["a"]

    def test_the_version_is_the_default(self):
        assert self._builder().to_dict()["version"] == (
            FSMDefinition.model_fields["version"].default
        )

    def test_remove_role_takes_it_off_every_state(self):
        builder = self._builder().remove_role("voice")

        assert builder.roles == {} and "roles" not in builder.to_dict()
        assert "role" not in builder.states["a"]

    def test_removing_a_missing_role_is_a_no_op(self):
        builder = self._builder()

        assert builder.remove_role("ghost").roles == {"voice": {"persona": "Calm."}}

    def test_a_state_may_not_wear_an_undefined_role(self):
        with pytest.raises(BuilderError, match="not defined in roles"):
            FSMArtifactBuilder().add_state("a", "A", "A", role="ghost")

    def test_a_bad_role_name_is_refused(self):
        with pytest.raises(BuilderError, match="Role name"):
            FSMArtifactBuilder().set_role("bad name", {})

    def test_a_role_the_loader_would_refuse_is_refused(self):
        with pytest.raises(BuilderError, match="not a role"):
            FSMArtifactBuilder().set_role("r", {"model": "openai/gpt-4o"})

    def test_the_builder_holds_at_most_the_cap(self):
        builder = FSMArtifactBuilder()
        for i in range(MetaDefaults.MAX_ROLES):
            builder.set_role(f"r{i}", {})
        builder.set_role("r0", {"persona": "replaced"})  # a replacement is no new role

        with pytest.raises(BuilderError, match="At most 8"):
            builder.set_role("extra", {})

    def test_the_summary_names_roles_only_when_there_are_some(self):
        with_roles = self._builder().get_summary(detail_level="full")
        plain = FSMArtifactBuilder().set_overview("B", "d")
        plain.add_state("a", "A", "A")

        assert "Roles (1): voice" in with_roles and "role: voice" in with_roles
        assert "Roles" not in plain.get_summary(detail_level="full")

    def test_the_stored_role_is_a_copy(self):
        role = {"persona": "Calm."}
        builder = FSMArtifactBuilder().set_role("voice", role)
        role["persona"] = "changed"

        assert builder.roles["voice"] == {"persona": "Calm."}


class TestAssemblyRolesOn:
    def test_a_reply_with_roles_assembles_them(self):
        builder, outcome, errors = _assemble(REPLY)
        doc = builder.to_dict()

        assert (outcome, errors) == ("valid", [])
        assert doc["roles"] == {
            "greeter": {
                "persona": "Warm and brief.",
                "model": "fast",
                "context_scope": {"read_keys": ["topic"]},
            },
            "closer": {"instructions": "Say goodbye in one line."},
        }
        assert doc["states"]["start"]["role"] == "greeter"

    def test_the_document_passes_the_check_with_the_same_facts(self):
        builder, _, _ = _assemble(REPLY)

        assert check_fsm(builder.to_dict(), catalog=FACTS).is_valid

    def test_a_reply_with_no_roles_builds_as_before(self):
        plain = {k: v for k, v in REPLY.items() if k != "roles"}
        plain["states"] = [
            {k: v for k, v in s.items() if k != "role"} for s in REPLY["states"]
        ]

        builder, outcome, errors = _assemble(plain)

        assert (outcome, errors) == ("valid", [])
        assert "roles" not in builder.to_dict()

    def test_a_model_that_is_not_a_connection_is_one_error_line(self):
        reply = _reply(roles=[{"name": "greeter", "model": "openai/gpt-4o"}])
        reply["states"] = [REPLY["states"][0], {**REPLY["states"][1], "role": None}]

        builder, outcome, errors = _assemble(reply)

        assert outcome == "invalid"
        assert any("not a connection the operator allows" in e for e in errors)
        assert "roles" not in builder.to_dict()

    def test_a_state_naming_a_refused_role_says_it_is_not_defined(self):
        reply = _reply(roles=[{"name": "greeter", "model": "nope"}])

        _, outcome, errors = _assemble(reply)

        assert outcome == "invalid"
        assert any("State 'start' role 'greeter' is not one of" in e for e in errors)

    def test_a_state_role_that_is_not_defined_is_an_error_and_the_state_is_kept(self):
        reply = _reply(roles=[])
        builder, outcome, errors = _assemble(reply)

        assert outcome == "invalid"
        assert sum("is not one of the roles defined" in e for e in errors) == 2
        assert set(builder.states) == {"start", "end"}
        assert "role" not in builder.states["start"]

    @pytest.mark.parametrize("value", [5, ["a"], {"n": 1}, "bad name"])
    def test_a_state_role_of_the_wrong_shape_is_an_error(self, value):
        reply = _reply()
        reply["states"][0]["role"] = value

        _, _, errors = _assemble(reply)

        assert any(e.startswith("State 'start' role: Role name") for e in errors)

    @pytest.mark.parametrize("blank", ["", "   ", None])
    def test_an_empty_state_role_is_no_role(self, blank):
        reply = _reply()
        reply["states"][0]["role"] = blank

        builder, _, errors = _assemble(reply)

        assert "role" not in builder.states["start"]
        assert not any("State 'start'" in e for e in errors)

    @pytest.mark.parametrize("roles", ["greeter", {"name": "x"}, 5])
    def test_roles_that_are_not_a_list_is_one_error(self, roles):
        _, outcome, errors = _assemble(_reply(roles=roles))

        assert outcome == "invalid"
        assert "Reply field 'roles' must be a list of role objects" in errors

    def test_a_call_only_field_in_a_role_is_refused(self):
        reply = _reply(roles=[{"name": "greeter", "tools": ["send_mail"]}])

        _, outcome, errors = _assemble(reply)

        assert outcome == "invalid"
        assert any("(refused: 'tools')" in e for e in errors)

    def test_more_than_eight_roles_are_refused(self):
        reply = _reply(roles=[{"name": f"r{i}"} for i in range(9)])

        builder, _, errors = _assemble(reply)

        assert len(builder.roles) == 8
        assert any("defines 9 roles" in e for e in errors)

    def test_a_control_character_in_a_role_text_is_refused(self):
        reply = _reply(roles=[{"name": "greeter", "persona": "hi\x1b[31m"}])

        _, outcome, errors = _assemble(reply)

        assert outcome == "invalid"
        assert any("holds control characters" in e for e in errors)

    def test_an_unused_role_is_a_warning_and_never_invalidates(self):
        reply = _reply()
        reply["roles"].append({"name": "spare", "persona": "Never used."})

        builder, outcome, _ = _assemble(reply)
        report = check_fsm(builder.to_dict(), catalog=FACTS)

        assert outcome == "valid" and report.is_valid
        assert [f.code for f in report.findings if f.code == "unused-role"] == [
            "unused-role"
        ]

    def test_roles_off_ignores_the_reply_roles_and_state_roles(self):
        builder, outcome, errors = _assemble(REPLY, None)

        assert (outcome, errors) == ("valid", [])
        assert "roles" not in builder.to_dict()
        assert all("role" not in s for s in builder.states.values())

    @pytest.mark.parametrize("roles", ["greeter", 5, [1, 2], {"x": 1}])
    def test_roles_off_ignores_even_a_wrong_typed_roles(self, roles):
        reply = _reply(roles=roles)
        reply["states"][0]["role"] = 5

        _, outcome, errors = _assemble(reply, None)

        assert (outcome, errors) == ("valid", [])

    def test_the_roles_are_read_for_an_fsm_only(self):
        spec = {
            "name": "W",
            "description": "d",
            "roles": [{"name": "x"}],
            "steps": [],
        }
        builder = MetaBuilderAgent._create_builder(ArtifactType.WORKFLOW)

        _, errors = MetaBuilderAgent._assemble_reply(
            builder, ArtifactType.WORKFLOW, json.dumps(spec), FACTS
        )

        assert not any("role" in e.lower() for e in errors)


class TestEndToEnd:
    def test_a_scripted_build_writes_roles_and_state_roles(self):
        result, llm = _run(REPLY)
        (build,) = llm.build_requests()

        assert result.is_valid and result.validation_errors == []
        assert set(result.artifact["roles"]) == {"greeter", "closer"}
        assert result.artifact["states"]["start"]["role"] == "greeter"
        assert check_fsm(result.artifact, catalog=FACTS).is_valid
        assert FSMDefinition.model_validate(result.artifact).roles["greeter"].model == (
            "fast"
        )
        assert build.response_format == build_response_format(
            ArtifactType.FSM, roles=FACTS
        )
        assert build.messages[0]["content"] == build_artifact_prompt(
            ArtifactType.FSM, "a bot with two voices", roles=FACTS
        )

    def test_the_version_of_the_built_document_is_the_default(self):
        result, _ = _run(REPLY)

        assert result.artifact["version"] == (
            FSMDefinition.model_fields["version"].default
        )

    def test_with_roles_off_the_same_reply_builds_a_plain_fsm(self):
        result, llm = _run(REPLY, None)
        (build,) = llm.build_requests()

        assert result.is_valid and "roles" not in result.artifact
        assert all("role" not in s for s in result.artifact["states"].values())
        assert build.response_format == build_response_format(ArtifactType.FSM)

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
        llm = ScriptedMetaLLM(
            intents=["fsm"], builds=[json.dumps(bad), json.dumps(REPLY)]
        )

        result = _agent(llm, rounds=2).run("a bot with two voices")
        first, second = llm.build_requests()
        repair = second.messages[-1]["content"]

        assert result.is_valid
        assert "not a connection the operator allows" in repair
        assert "fast, strong" in repair
        assert result.artifact["roles"]["greeter"]["model"] == "fast"
        assert second.response_format == first.response_format

    def test_an_unused_role_warning_drives_a_repair_round(self):
        spare = _reply()
        spare["roles"].append({"name": "spare", "persona": "Never used."})
        llm = ScriptedMetaLLM(
            intents=["fsm"], builds=[json.dumps(spare), json.dumps(REPLY)]
        )

        result = _agent(llm, rounds=2).run("a bot with two voices")
        _, second = llm.build_requests()

        assert result.is_valid and "spare" not in result.artifact["roles"]
        assert "unused-role" in second.messages[-1]["content"]

    def test_roles_off_never_reads_the_reply_roles_in_a_run(self):
        result, _ = _run(_reply(roles="nonsense"), None)

        assert result.is_valid and "roles" not in result.artifact

    def test_a_session_build_uses_the_facts_too(self):
        llm = ScriptedMetaLLM(intents=["fsm"], builds=[json.dumps(REPLY)])
        agent = _agent(llm)
        agent.start("a bot with two voices")

        assert agent.send("build it").startswith("Build complete!")
        assert agent.get_result().artifact["roles"]["greeter"]["model"] == "fast"

    def test_malformed_facts_fail_at_construction(self):
        bad = RoleFacts(connections=("x",), tools={"t": {"nope": 1}}, approvals={})  # type: ignore[arg-type]

        with pytest.raises(ValueError):
            MetaBuilderAgent(roles=bad)

    def test_roles_is_not_a_request_field(self):
        """The one switch is the constructor: a reply or the task text cannot turn roles on."""
        result, llm = _run(
            _reply(allow_roles=True, role_facts={"connections": ["x"]}), None
        )
        (build,) = llm.build_requests()

        assert "roles" not in result.artifact
        assert "role" not in json.dumps(build.response_format)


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
            "kind": "fsm",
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
                "purpose": "a",
                "role": "r",
                "response_instructions": "x",
                "transitions": [{"target_state": "b", "description": "go"}],
            },
            "b": {"id": "b", "description": "b", "purpose": "b"},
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
        monkeypatch.setattr(f"fsm_llm.agents.{module}.check_fsm", spy)
        return spy

    def test_the_build_judge(self, monkeypatch):
        spy = self._spy(monkeypatch, "meta_builder.handlers")
        context = {
            K.BUILD_REPLY: {"kind": "final", "text": json.dumps(REPLY), "calls": []},
            K.ARTIFACT_TYPE: "fsm",
        }

        MetaBuilderAgent._judge_build_reply(context, roles=FACTS)

        assert spy.catalogs == [FACTS]

    def test_the_repair_text(self, monkeypatch):
        spy = self._spy(monkeypatch, "meta_builder.runs")
        data = {
            K.ARTIFACT: _ghost(),
            K.ARTIFACT_TYPE: "fsm",
            K.BUILD_OUTCOME: "invalid",
        }

        text = RunMixin._repair_text(data, FACTS)

        assert spy.catalogs == [FACTS]
        assert "role-connection-unknown" in text
        assert "role-connection-unknown" not in RunMixin._repair_text(data)

    def test_the_edit_lane_baseline_and_introduced(self, monkeypatch):
        spy = self._spy(monkeypatch, "meta_design.editlane")
        spec = {
            "name": "Bot",
            "description": "d",
            "roles": [{"name": "greeter", "model": "fast"}],
            "states": [
                {
                    "state_id": "a",
                    "description": "a",
                    "purpose": "a",
                    "role": "greeter",
                },
                {"state_id": "b", "description": "b", "purpose": "b"},
            ],
            "transitions": [
                {"from_state": "a", "target_state": "b", "description": "go"}
            ],
        }

        baseline = EditLane._baseline(spec, FACTS)
        introduced = EditLane._introduced(_ghost(), baseline.keys, FACTS)

        assert spy.catalogs == [FACTS, FACTS]
        assert introduced is not None
        assert any(f.code == "role-connection-unknown" for f in introduced.findings)
        assert EditLane._introduced(_ghost(), baseline.keys) is None or not any(
            f.code == "role-connection-unknown"
            for f in EditLane._introduced(_ghost(), baseline.keys).findings
        )

    def test_the_edit_lane_judge_reads_the_roles_of_a_spec_only_with_facts(self):
        spec = {
            "name": "Bot",
            "description": "d",
            "roles": [{"name": "greeter", "persona": "Warm."}],
            "states": [
                {
                    "state_id": "a",
                    "description": "a",
                    "purpose": "a",
                    "role": "greeter",
                },
                {"state_id": "b", "description": "b", "purpose": "b"},
            ],
            "transitions": [
                {"from_state": "a", "target_state": "b", "description": "go"}
            ],
        }

        on = EditLane._judge(spec, False, FACTS)
        off = EditLane._judge(spec, False)

        assert on[K.ARTIFACT]["roles"] == {"greeter": {"persona": "Warm."}}
        assert "roles" not in off[K.ARTIFACT]

    def test_the_lane_holds_the_facts_it_was_given(self):
        assert EditLane(object(), roles=FACTS)._roles is FACTS  # type: ignore[arg-type]
        assert EditLane(object())._roles is None  # type: ignore[arg-type]

    def test_the_draft_check(self, monkeypatch):
        spy = self._spy(monkeypatch, "meta_design.checks")

        with_facts = check_draft("fsm", _ghost(), roles=FACTS)
        without = check_draft("fsm", _ghost())

        assert spy.catalogs == [FACTS, None]
        assert any(
            f.code == "role-connection-unknown" for f in with_facts.report.findings
        )
        assert not any(
            f.code == "role-connection-unknown" for f in without.report.findings
        )

    def test_the_agent_hands_one_object_to_the_judge_and_the_repair(self, monkeypatch):
        judge = self._spy(monkeypatch, "meta_builder.handlers")
        repair = self._spy(monkeypatch, "meta_builder.runs")
        warned = _reply()
        warned["roles"].append({"name": "spare", "persona": "Never used."})
        llm = ScriptedMetaLLM(
            intents=["fsm"], builds=[json.dumps(warned), json.dumps(REPLY)]
        )
        agent = _agent(llm, rounds=2)

        agent.run("a bot with two voices")

        assert judge.catalogs and repair.catalogs
        assert all(c is agent._roles for c in [*judge.catalogs, *repair.catalogs])
