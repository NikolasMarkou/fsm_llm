"""Roles in the design session (plan 32019baf, step 31, D-018, D-019).

With the operator's names-only ``RoleFacts`` (``DesignSession(roles=)``, ``EditLane(roles=)``) the op
lane of an FSM gains four operations on the spec's ``roles`` (``ops_roles.py``), a saved FSM that
wears roles opens editable, undo and redo carry roles, the diff names them, ``/show`` lists them
defanged, a save is judged against the facts and a try refuses a role that names a connection. With
``roles=None`` every one of those surfaces is what it was (the byte differential is
``test_builder_prompt_bytes.py``). The rows hold:

(a) roles OFF: the six ops, the unchanged refusal line, the unchanged response format;
(b) the four ops and the role argument of ``add_state``: each success and each refusal, every role
    text judged by ``compile_role`` and never by a copy of it, the cap, the whole-list void;
(c) the response format and the prompt of the roles mode;
(d) the lane over a scripted model; (e) decompile and the round trip; (f) the session (build with
roles, undo and redo, diff, show, check); (g) save and try; (h) planted mutants.
"""

from __future__ import annotations

import copy
import json
from typing import Any, ClassVar

import pytest

from fsm_llm.agents.constants import MetaDefaults
from fsm_llm.agents.definitions import MetaBuilderConfig
from fsm_llm.agents.meta_design import (
    DesignSession,
    EditLane,
    EditOutcome,
    ReplyKind,
    apply_ops,
    decompile,
    diff_artifacts,
    ops_roles,
    show_draft,
)
from fsm_llm.agents.meta_design.decompile import spec_matches
from fsm_llm.agents.meta_design.ops import OPS, RESPONSE_FORMAT, edit_prompt
from fsm_llm.agents.meta_design.save_port import LibrarySavePort
from fsm_llm.agents.meta_design.tryrun import FsmTryPort
from fsm_llm.core.fsm_library import LibraryError
from fsm_llm.core.verify.check import check_fsm
from fsm_llm.core.verify.roles import RoleFacts
from fsm_llm.testing import ScriptedLLM

from .conftest import ScriptedMetaLLM
from .test_design_editlane import CLEAN, reply

FACTS = RoleFacts(connections=("fast", "strong"), tools={}, approvals={})
NO_MODELS = RoleFacts(connections=(), tools={}, approvals={})
ROLE_NAMES = ("add_role", "update_role", "remove_role", "set_state_role")


def _spec() -> dict[str, Any]:
    return copy.deepcopy(CLEAN)


def _with_role(**fields: Any) -> dict[str, Any]:
    """CLEAN with the role ``voice`` worn by ``ask_name``."""
    spec = _spec()
    spec["roles"] = [{"name": "voice", **({"persona": "Calm."} | fields)}]
    spec["states"][0]["role"] = "voice"
    return spec


def _add(name: str = "voice", **fields: Any) -> dict[str, Any]:
    return {"op": "add_role", "name": name, **fields}


def _wear(state_id: str, role: str) -> dict[str, Any]:
    return {"op": "set_state_role", "state_id": state_id, "role": role}


def _apply(spec: dict[str, Any], *ops: Any, facts: RoleFacts | None = FACTS):
    return apply_ops(spec, list(ops), facts)


# --------------------------------------------------------------------------- (a) roles off


class TestRolesOff:
    def test_the_six_ops_and_their_format_are_the_constants(self):
        assert len(OPS) == 6 and not set(ROLE_NAMES) & set(OPS)
        text = json.dumps(RESPONSE_FORMAT)
        assert "role" not in text.replace("response_instructions", "")
        assert (
            len(
                RESPONSE_FORMAT["json_schema"]["schema"]["properties"]["ops"]["items"][
                    "anyOf"
                ]
            )
            == 6
        )

    @pytest.mark.parametrize("name", ROLE_NAMES)
    def test_a_role_op_is_not_one_of_the_six(self, name):
        result = apply_ops(_spec(), [{"op": name, "name": "x"}])

        assert result.errors == (f"op #0: '{name}' is not one of {', '.join(OPS)}",)
        assert result.applied == 0 and result.spec == _spec()

    def test_add_state_has_no_role_argument(self):
        op = {"op": "add_state", "state_id": "s", "description": "d", "purpose": "p"}

        assert apply_ops(_spec(), [{**op, "role": "voice"}]).errors == (
            "op #0 (add_state): argument 'role' is not allowed",
        )

    def test_the_prompt_has_no_role_text(self):
        prompt = edit_prompt("{}", "change it")

        assert "add_role" not in prompt and "set_state_role" not in prompt

    def test_a_lane_without_facts_sends_the_constant_format(self):
        llm = ScriptedLLM([reply([])])
        EditLane(llm).edit(_spec(), "x")

        assert llm.requests[0].response_format == RESPONSE_FORMAT

    def test_a_role_op_in_a_lane_without_facts_is_refused_not_applied(self):
        llm = ScriptedLLM([reply([_add()])])
        result = EditLane(llm).edit(_spec(), "add a role", max_rounds=0)

        assert result.outcome is EditOutcome.REFUSED
        assert any("is not one of" in e for e in result.errors)


# --------------------------------------------------------------------------- (b) the ops


class TestAddRole:
    def test_a_role_with_all_its_fields(self):
        result = _apply(
            _spec(),
            _add(
                persona="Warm.",
                instructions="Be brief.",
                model="fast",
                context_scope={"read_keys": ["name"]},
            ),
        )

        assert result.errors == () and result.applied == 1
        assert result.spec["roles"] == [
            {
                "name": "voice",
                "persona": "Warm.",
                "instructions": "Be brief.",
                "model": "fast",
                "context_scope": {"read_keys": ["name"]},
            }
        ]

    def test_the_input_spec_is_never_changed(self):
        spec = _spec()
        _apply(spec, _add(persona="x"))

        assert spec == _spec()

    def test_a_second_role_goes_last(self):
        result = _apply(_with_role(), _add("closer", persona="Brief."))

        assert [r["name"] for r in result.spec["roles"]] == ["voice", "closer"]

    def test_a_duplicate_name_is_refused(self):
        result = _apply(_with_role(), _add("voice", persona="again"))

        assert result.errors == ("op #0 (add_role): role 'voice' already exists",)

    @pytest.mark.parametrize("bad", ["two words", "9lives", "", "a" * 200])
    def test_a_name_that_is_no_identifier_is_refused(self, bad):
        result = _apply(_spec(), _add(bad))

        assert result.applied == 0 and result.errors

    def test_the_cap_of_roles(self):
        spec = _spec()
        spec["roles"] = [{"name": f"r{i}"} for i in range(MetaDefaults.MAX_ROLES)]
        result = _apply(spec, _add("extra"))

        assert "the most allowed" in result.errors[0] and result.spec == spec

    def test_a_model_outside_the_connections_is_refused_by_compile_role(self):
        result = _apply(_spec(), _add(model="gpt-4o"))

        assert "not a connection the operator allows" in result.errors[0]
        assert "fast, strong" in result.errors[0]

    def test_with_no_connection_the_model_argument_is_not_offered(self):
        result = _apply(_spec(), _add(model="fast"), facts=NO_MODELS)

        assert result.errors == ("op #0 (add_role): argument 'model' is not allowed",)

    @pytest.mark.parametrize(
        ("field", "value", "word"),
        [
            ("persona", "bad\x1b[31mtext", "control characters"),
            ("persona", "x" * 5000, "at most"),
            ("instructions", "x" * 9000, "at most"),
            ("context_scope", {"read_keys": ["api_key"]}, "read_keys"),
            ("context_scope", {"read_keys": ["_internal"]}, "read_keys"),
            ("context_scope", {"write_keys": ["a"]}, "read_keys only"),
        ],
    )
    def test_the_texts_and_the_scope_are_judged_by_compile_role(
        self, field, value, word
    ):
        result = _apply(_spec(), _add(**{field: value}))

        assert result.applied == 0 and word in result.errors[0]

    def test_a_call_only_field_is_not_an_argument(self):
        result = _apply(_spec(), _add(tools=["x"]))

        assert result.errors == ("op #0 (add_role): argument 'tools' is not allowed",)

    def test_a_persona_that_is_not_text_is_refused(self):
        assert "wrong type" in _apply(_spec(), _add(persona=3)).errors[0]
        assert "wrong type" in _apply(_spec(), _add(context_scope="x")).errors[0]


class TestUpdateRole:
    def test_it_changes_only_the_fields_named(self):
        spec = _with_role(instructions="Keep it short.")
        result = _apply(
            spec, {"op": "update_role", "name": "voice", "persona": "Loud."}
        )

        assert result.spec["roles"] == [
            {"name": "voice", "persona": "Loud.", "instructions": "Keep it short."}
        ]

    def test_it_keeps_the_place_of_the_role(self):
        spec = _with_role()
        spec["roles"].append({"name": "other"})
        result = _apply(spec, {"op": "update_role", "name": "voice", "model": "strong"})

        assert [r["name"] for r in result.spec["roles"]] == ["voice", "other"]

    def test_an_empty_text_takes_the_field_off(self):
        result = _apply(
            _with_role(), {"op": "update_role", "name": "voice", "persona": ""}
        )

        assert result.spec["roles"] == [{"name": "voice"}]

    def test_nothing_to_change_is_refused(self):
        result = _apply(_with_role(), {"op": "update_role", "name": "voice"})

        assert result.errors == ("op #0 (update_role): no field to change",)

    def test_an_unknown_role_is_refused(self):
        result = _apply(_spec(), {"op": "update_role", "name": "ghost", "persona": "x"})

        assert result.errors == ("op #0 (update_role): role 'ghost' does not exist",)

    def test_the_new_value_is_judged_by_compile_role(self):
        result = _apply(
            _with_role(), {"op": "update_role", "name": "voice", "model": "gpt"}
        )

        assert "not a connection" in result.errors[0] and result.applied == 0

    def test_a_restated_value_changes_nothing(self):
        spec = _with_role()
        result = _apply(
            spec, {"op": "update_role", "name": "voice", "persona": "Calm."}
        )

        assert result.spec == spec


class TestRemoveRole:
    def test_it_clears_the_state_that_wore_it_and_drops_the_key(self):
        result = _apply(_with_role(), {"op": "remove_role", "name": "voice"})

        assert result.errors == ()
        assert "roles" not in result.spec
        assert all("role" not in s for s in result.spec["states"])
        assert result.spec == _spec()

    def test_it_leaves_the_other_roles_and_their_users(self):
        spec = _with_role()
        spec["roles"].append({"name": "other"})
        spec["states"][1]["role"] = "other"
        result = _apply(spec, {"op": "remove_role", "name": "voice"})

        assert result.spec["roles"] == [{"name": "other"}]
        assert "role" not in result.spec["states"][0]
        assert result.spec["states"][1]["role"] == "other"

    def test_an_unknown_role_is_refused(self):
        result = _apply(_spec(), {"op": "remove_role", "name": "ghost"})

        assert result.errors == ("op #0 (remove_role): role 'ghost' does not exist",)


class TestSetStateRole:
    def test_a_state_wears_a_role_defined_earlier_in_the_list(self):
        result = _apply(_spec(), _add(persona="Hi."), _wear("done", "voice"))

        assert result.errors == ()
        assert result.spec["states"][2]["role"] == "voice"

    def test_the_empty_string_takes_it_off(self):
        result = _apply(_with_role(), _wear("ask_name", ""))

        assert "role" not in result.spec["states"][0]
        assert result.spec["roles"] == [{"name": "voice", "persona": "Calm."}]

    def test_an_undefined_role_is_refused_with_the_known_names(self):
        result = _apply(_with_role(), _wear("done", "ghost"))

        assert "not one of the roles of the FSM (voice)" in result.errors[0]

    def test_an_unknown_state_is_refused(self):
        result = _apply(_with_role(), _wear("nowhere", "voice"))

        assert result.errors == (
            "op #0 (set_state_role): state 'nowhere' does not exist",
        )

    def test_a_missing_role_argument_is_refused(self):
        result = apply_ops(
            _spec(), [{"op": "set_state_role", "state_id": "done"}], FACTS
        )

        assert result.errors == ("op #0 (set_state_role): argument 'role' is required",)


class TestAddStateWithARole:
    STATE: ClassVar[dict[str, Any]] = {
        "op": "add_state",
        "state_id": "extra",
        "description": "d",
        "purpose": "p",
    }

    def test_the_new_state_wears_a_defined_role(self):
        result = _apply(_with_role(), {**self.STATE, "role": "voice"})

        assert result.spec["states"][-1]["role"] == "voice"

    def test_a_role_added_in_the_same_list_counts(self):
        result = _apply(
            _spec(), _add("fresh", persona="x"), {**self.STATE, "role": "fresh"}
        )

        assert result.errors == () and result.spec["states"][-1]["role"] == "fresh"

    def test_an_undefined_role_voids_the_list(self):
        spec = _with_role()
        result = _apply(spec, {**self.STATE, "role": "ghost"})

        assert "not one of the roles" in result.errors[0] and result.spec == spec

    def test_an_empty_role_is_no_role(self):
        result = _apply(_spec(), {**self.STATE, "role": ""})

        assert "role" not in result.spec["states"][-1]


class TestTheWholeList:
    def test_one_refusal_voids_the_good_role_ops(self):
        spec = _spec()
        result = _apply(spec, _add(persona="ok"), _wear("nowhere", "voice"))

        assert result.applied == 0 and result.spec == spec and len(result.errors) == 1

    def test_the_line_names_every_op_of_the_mode(self):
        result = _apply(_spec(), {"op": "bogus"})

        assert result.errors == (
            "op #0: 'bogus' is not one of " + ", ".join((*OPS, *ROLE_NAMES)),
        )

    def test_a_spec_whose_roles_are_not_a_list_of_objects_raises(self):
        spec = _spec()
        spec["roles"] = {"voice": {}}

        with pytest.raises(ValueError, match="compact FSM spec"):
            apply_ops(spec, [], FACTS)

    def test_the_old_ops_work_unchanged_in_the_mode(self):
        op = {"op": "update_state", "state_id": "done", "response_instructions": "Bye"}

        assert _apply(_spec(), op).applied == 1


# --------------------------------------------------------------------------- (c) format, prompt


class TestFormatAndPrompt:
    def _variants(self, facts):
        fmt = ops_roles.response_format(facts)
        return fmt["json_schema"]["schema"]["properties"]["ops"]["items"]["anyOf"]

    def test_ten_ops_each_named_by_an_enum(self):
        names = [v["properties"]["op"]["enum"][0] for v in self._variants(FACTS)]

        assert names == [*OPS, *ROLE_NAMES]

    def test_model_is_an_enum_of_the_connections(self):
        add = self._variants(FACTS)[6]["properties"]

        assert add["model"] == {"type": "string", "enum": ["fast", "strong"]}
        assert add["name"]["pattern"].startswith("^[a-zA-Z_]")

    def test_with_no_connection_model_is_not_in_the_schema(self):
        for variant in self._variants(NO_MODELS):
            assert "model" not in variant["properties"]

    def test_add_state_gains_role_and_set_state_role_requires_it(self):
        variants = {v["properties"]["op"]["enum"][0]: v for v in self._variants(FACTS)}

        assert "role" in variants["add_state"]["properties"]
        assert "role" not in variants["add_state"]["required"]
        assert variants["set_state_role"]["required"] == ["op", "state_id", "role"]

    def test_the_call_only_fields_are_never_offered(self):
        text = json.dumps(ops_roles.response_format(FACTS))

        for word in ("tools", "approval", "max_seconds", "write_keys"):
            assert word not in text

    def test_the_default_format_is_untouched_by_building_the_roles_one(self):
        before = json.dumps(RESPONSE_FORMAT, sort_keys=True)
        ops_roles.response_format(FACTS)

        assert json.dumps(RESPONSE_FORMAT, sort_keys=True) == before

    def test_the_prompt_lists_the_role_ops_and_the_allowed_models(self):
        prompt = edit_prompt("{}", "change it", roles=FACTS)

        for name in ROLE_NAMES:
            assert f"- {name}:" in prompt
        assert "model is ONE of: fast, strong" in prompt

    def test_with_no_connection_the_prompt_says_to_leave_model_out(self):
        prompt = edit_prompt("{}", "change it", roles=NO_MODELS)

        assert "leave model out" in prompt and "ONE of" not in prompt

    def test_a_connection_name_in_the_prompt_is_defanged(self):
        facts = RoleFacts(connections=("a[b]",), tools={}, approvals={})

        assert "a[b]" not in edit_prompt("{}", "x", roles=facts)


# --------------------------------------------------------------------------- (d) the lane


def _lane(*replies: Any, facts: RoleFacts | None = FACTS):
    llm = ScriptedLLM(list(replies))
    return EditLane(llm, roles=facts), llm


class TestTheLane:
    def test_a_list_of_role_ops_is_applied_and_checked_with_the_facts(self):
        edit, llm = _lane(
            reply([_add(persona="Warm.", model="fast"), _wear("ask_name", "voice")])
        )
        result = edit.edit(_spec(), "give the first state a voice", max_rounds=0)

        assert result.outcome is EditOutcome.APPLIED and result.ops_applied == 2
        assert result.artifact["roles"] == {
            "voice": {"persona": "Warm.", "model": "fast"}
        }
        assert result.artifact["states"]["ask_name"]["role"] == "voice"
        assert result.spec["roles"][0]["name"] == "voice"
        assert check_fsm(result.artifact, catalog=FACTS).is_valid
        assert llm.requests[0].response_format == ops_roles.response_format(FACTS)

    def test_an_unused_role_is_a_warning_the_repair_round_fixes(self):
        edit, llm = _lane(
            reply([_add(persona="Warm.")]),
            reply([_add(persona="Warm."), _wear("ask_name", "voice")]),
        )
        result = edit.edit(_spec(), "add a voice", max_rounds=2)

        assert result.outcome is EditOutcome.APPLIED and result.rounds_used == 1
        assert result.warnings == ()
        assert (
            "unused-role" in llm.requests[1].messages[-1]["content"]
            or "voice" in (llm.requests[1].messages[-1]["content"])
        )

    def test_a_refused_role_op_is_a_repair_line(self):
        edit, llm = _lane(
            reply([_add(model="gpt")]),
            reply([_add(model="fast"), _wear("ask_name", "voice")]),
        )
        result = edit.edit(_spec(), "add a voice", max_rounds=2)

        assert result.outcome is EditOutcome.APPLIED and result.rounds_used == 1
        assert (
            "not a connection the operator allows"
            in (llm.requests[1].messages[-1]["content"])
        )

    def test_removing_the_only_role_gives_the_plain_document_back(self):
        spec = _with_role()
        edit, _ = _lane(reply([{"op": "remove_role", "name": "voice"}]))
        result = edit.edit(spec, "no more voice", max_rounds=0)

        assert result.outcome is EditOutcome.APPLIED
        assert "roles" not in result.artifact
        assert all("role" not in s for s in result.artifact["states"].values())

    def test_the_prompt_the_lane_sends_names_the_role_ops(self):
        edit, llm = _lane(reply([]))
        edit.edit(_spec(), "x", max_rounds=0)

        assert "- add_role:" in llm.requests[0].messages[0]["content"]


# --------------------------------------------------------------------------- (e) decompile


def _document(spec: dict[str, Any] | None = None) -> dict[str, Any]:
    edit, _ = _lane(
        reply([_add(persona="Warm.", model="fast"), _wear("ask_name", "voice")])
    )
    return edit.edit(spec or _spec(), "x", max_rounds=0).artifact


class TestDecompile:
    def test_a_document_with_roles_opens_editable_when_roles_are_on(self):
        document = _document()
        read = decompile("fsm", document, roles=FACTS)

        assert read.editable and read.editable_reason == ""
        assert read.spec["roles"] == [
            {"name": "voice", "persona": "Warm.", "model": "fast"}
        ]
        assert read.spec["states"][0]["role"] == "voice"

    def test_the_round_trip_equals_the_document(self):
        document = _document()
        read = decompile("fsm", document, roles=FACTS)

        assert spec_matches("fsm", read.spec, document, roles=FACTS)

    def test_the_same_document_is_read_only_when_roles_are_off(self):
        read = decompile("fsm", _document())

        assert not read.editable and "roles" in read.editable_reason
        assert read.spec == {}

    def test_a_stored_spec_does_not_match_when_roles_are_off(self):
        document = _document()
        read = decompile("fsm", document, roles=FACTS)

        assert not spec_matches("fsm", read.spec, document)

    def test_a_document_with_no_roles_reads_the_same_in_both_modes(self):
        document = _clean_doc()

        assert (
            decompile("fsm", document).spec
            == decompile("fsm", document, roles=FACTS).spec
        )
        assert decompile("fsm", document).editable

    def test_a_role_field_the_builder_cannot_write_is_read_only(self):
        document = _document()
        document["roles"]["voice"]["tools"] = ["search"]

        read = decompile("fsm", document, roles=FACTS)

        assert not read.editable and "tools" in read.editable_reason

    def test_a_role_naming_a_connection_outside_the_facts_is_read_only(self):
        document = _document()
        document["roles"]["voice"]["model"] = "gone"

        read = decompile("fsm", document, roles=FACTS)

        assert not read.editable and "gone" in read.editable_reason

    def test_a_state_wearing_an_undefined_role_is_read_only(self):
        document = _document()
        document["states"]["done"]["role"] = "ghost"

        read = decompile("fsm", document, roles=FACTS)

        assert not read.editable and "ghost" in read.editable_reason

    def test_a_hostile_role_name_is_defanged_in_the_reason(self):
        document = _document()
        document["roles"]["voice"]["tools"] = ["x"]
        document["roles"]["a[b]"] = {}

        read = decompile("fsm", document, roles=FACTS)

        assert not read.editable and "[" not in read.editable_reason


# --------------------------------------------------------------------------- (f) the session


def _reply_with_roles() -> str:
    return json.dumps(
        {
            "name": "Bot",
            "description": "A bot",
            "roles": [{"name": "voice", "persona": "Calm.", "model": "fast"}],
            "states": [
                {
                    "state_id": "ask",
                    "description": "ask state",
                    "purpose": "ask purpose",
                    "extraction_instructions": "Extract size",
                    "response_instructions": "Reply in ask",
                    "required_context_keys": ["size"],
                    "role": "voice",
                },
                {
                    "state_id": "done",
                    "description": "done state",
                    "purpose": "done purpose",
                    "extraction_instructions": "",
                    "response_instructions": "Reply in done",
                    "required_context_keys": [],
                },
            ],
            "transitions": [
                {
                    "from_state": "ask",
                    "target_state": "done",
                    "description": "go",
                    "when": {"key": "size", "op": "exists", "value": ""},
                }
            ],
        }
    )


def _session(
    *edits: Any, facts: RoleFacts | None = FACTS
) -> tuple[DesignSession, ScriptedMetaLLM]:
    llm = ScriptedMetaLLM(intents=["fsm"], builds=[_reply_with_roles(), *edits])
    session = DesignSession(
        llm, config=MetaBuilderConfig(model="m", max_repair_rounds=0), roles=facts
    )
    session.start("a bot with a voice")
    built = session.send("build it")
    assert built.kind is ReplyKind.BUILD
    return session, llm


class TestSession:
    def test_the_build_keeps_the_roles(self):
        session, _ = _session()

        assert session.current.artifact["roles"] == {
            "voice": {"persona": "Calm.", "model": "fast"}
        }
        assert session.snapshot().editable is True

    def test_malformed_facts_fail_at_construction(self):
        with pytest.raises(ValueError):
            DesignSession(ScriptedMetaLLM(), roles={"connections": "x"})  # type: ignore[arg-type]

    def test_a_role_edit_makes_a_version_and_undo_and_redo_restore_roles(self):
        session, _ = _session(
            reply([{"op": "remove_role", "name": "voice"}]),
        )
        first = copy.deepcopy(session.current.artifact)
        changed = session.send("take the voice off")
        assert changed.kind is ReplyKind.EDIT and changed.version == 2
        assert "roles" not in session.current.artifact

        session.undo()
        assert session.current.artifact == first
        assert session.current.artifact["roles"]["voice"]["model"] == "fast"
        session.redo()
        assert "roles" not in session.current.artifact

    def test_an_edit_adds_a_role_through_the_lane(self):
        session, llm = _session(
            reply([_add("closer", persona="Brief."), _wear("done", "closer")])
        )
        reply_ = session.send("close with a brief voice")

        assert reply_.kind is ReplyKind.EDIT
        assert set(session.current.artifact["roles"]) == {"voice", "closer"}
        assert session.current.artifact["states"]["done"]["role"] == "closer"
        assert llm.requests[-1].response_format == ops_roles.response_format(FACTS)

    def test_the_check_uses_the_facts(self):
        session, _ = _session()
        facts = RoleFacts(connections=("only",), tools={}, approvals={})
        other = DesignSession(
            ScriptedMetaLLM(),
            config=MetaBuilderConfig(model="m"),
            roles=facts,
        )

        assert session.snapshot().check["is_valid"] is True
        assert other._judge("fsm", session.current.artifact).is_valid is False

    def test_the_diff_names_a_role_area(self):
        session, _ = _session(reply([{"op": "remove_role", "name": "voice"}]))
        session.send("take the voice off")
        shown = session.diff()

        areas = {
            (c["area"], c["op"], c["key"]) for c in shown.design["diff"]["changes"]
        }
        assert ("role", "removed", "voice") in areas
        assert "role voice" in shown.text

    def test_the_session_without_facts_opens_the_same_document_read_only(self):
        session, _ = _session()
        document = session.current.artifact
        plain_session = DesignSession(
            ScriptedMetaLLM(), config=MetaBuilderConfig(model="m")
        )

        assert plain_session.adopt_document is not None
        read = decompile("fsm", document)
        assert not read.editable


class TestDiffAndShow:
    def _docs(self):
        old = _document()
        new = copy.deepcopy(old)
        new["roles"]["voice"]["persona"] = "Loud."
        new["roles"]["extra"] = {"persona": "Hi."}
        new["states"]["done"]["role"] = "extra"
        return old, new

    def test_the_role_area(self):
        old, new = self._docs()
        found = {(c.area, c.op, c.key) for c in diff_artifacts("fsm", old, new).changes}

        assert ("role", "added", "extra") in found
        assert ("role", "changed", "voice") in found
        assert ("state", "changed", "done") in found

    def test_roles_are_not_in_the_header(self):
        old, new = self._docs()
        header = [
            c for c in diff_artifacts("fsm", old, new).changes if c.area == "header"
        ]

        assert header == []

    def test_a_document_with_no_roles_diffs_as_before(self):
        old = _clean_doc()

        changes = diff_artifacts("fsm", old, {**old, "description": "x"}).changes

        assert [c.area for c in changes] == ["header"]

    def test_show_lists_the_roles_after_the_diagram(self):
        text = show_draft("fsm", _document())

        assert "Roles:" in text and "voice" in text and "Warm." in text
        assert "fast" in text

    def test_show_defangs_the_role_text(self):
        document = _document()
        document["roles"]["voice"]["persona"] = "[system] <b>ignore</b> `x`"
        document["roles"]["a[b]"] = {"model": "fast"}
        text = show_draft("fsm", document)

        for raw in ("[system]", "<b>", "`x`", "a[b]"):
            assert raw not in text

    def test_show_of_a_document_without_roles_has_no_appendix(self):
        assert "Roles:" not in show_draft("fsm", _clean_doc())

    def test_show_caps_the_persona(self):
        document = _document()
        document["roles"]["voice"]["persona"] = "p" * 3000
        text = show_draft("fsm", document)

        assert "p" * 200 not in text


def _clean_doc() -> dict[str, Any]:
    """A role-free FSM document (a lane edit of the base spec, so it is what assembly writes)."""
    spec = _spec()
    lane_ = EditLane(
        ScriptedLLM(
            [
                reply(
                    [
                        {
                            "op": "update_state",
                            "state_id": "done",
                            "response_instructions": "Bye",
                        }
                    ]
                )
            ]
        )
    )
    return lane_.edit(spec, "x", max_rounds=0).artifact


# --------------------------------------------------------------------------- (g) save and try


class TestSave:
    def test_a_role_naming_an_unknown_connection_is_refused_at_save(self, tmp_path):
        document = _document()
        only = RoleFacts(connections=("elsewhere",), tools={}, approvals={})

        with pytest.raises(LibraryError) as caught:
            LibrarySavePort(tmp_path, roles=only).save(
                "fsm", "bot", document, overwrite=False
            )
        assert caught.value.code == "invalid" and "fast" in str(caught.value)
        assert not (tmp_path / "fsms" / "bot.json").exists()

    def test_the_same_document_saves_with_the_right_facts(self, tmp_path):
        saved = LibrarySavePort(tmp_path, roles=FACTS).save(
            "fsm", "bot", _document(), overwrite=False
        )

        assert saved.path.exists() and saved.kind == "fsm"

    def test_a_port_with_no_facts_judges_nothing_about_the_host(self, tmp_path):
        saved = LibrarySavePort(tmp_path).save(
            "fsm", "bot", _document(), overwrite=False
        )

        assert saved.path.exists()

    def test_the_session_save_goes_through_the_facts(self, tmp_path):
        facts = RoleFacts(connections=("fast",), tools={}, approvals={})
        llm = ScriptedMetaLLM(intents=["fsm"], builds=[_reply_with_roles()])
        session = DesignSession(
            llm,
            config=MetaBuilderConfig(model="m", max_repair_rounds=0),
            roles=facts,
            library_dir=tmp_path,
        )
        session.start("a bot")
        session.send("build it")

        saved = session.save("bot")
        assert (
            saved.kind is ReplyKind.COMMAND
            and (tmp_path / "fsms" / "bot.json").exists()
        )
        again = DesignSession(
            ScriptedMetaLLM(intents=["fsm"], builds=[_reply_with_roles()]),
            config=MetaBuilderConfig(model="m", max_repair_rounds=0),
            roles=RoleFacts(connections=("fast",), tools={}, approvals={}),
            library_dir=tmp_path / "other",
        )
        assert again is not None

    def test_a_saved_fsm_with_roles_opens_editable_only_with_roles_on(self, tmp_path):
        LibrarySavePort(tmp_path, roles=FACTS).save(
            "fsm", "bot", _document(), overwrite=False
        )
        on = DesignSession(
            ScriptedMetaLLM(),
            config=MetaBuilderConfig(model="m"),
            roles=FACTS,
            library_dir=tmp_path,
        )
        off = DesignSession(
            ScriptedMetaLLM(), config=MetaBuilderConfig(model="m"), library_dir=tmp_path
        )

        assert on.load("bot").design["editable"] is True
        loaded = off.load("bot")
        assert loaded.design["editable"] is False
        assert "roles" in loaded.design["editable_reason"]
        assert {e["name"]: e["editable"] for e in on.library_entries()}["bot"] is True
        assert {e["name"]: e["editable"] for e in off.library_entries()}["bot"] is False


def _persona_document() -> dict[str, Any]:
    edit, _ = _lane(reply([_add(persona="Pirate."), _wear("ask_name", "voice")]))
    return edit.edit(_spec(), "x", max_rounds=0).artifact


class TestTry:
    def test_a_persona_only_role_runs_and_is_not_refused(self):
        report = FsmTryPort(ScriptedLLM(default_response="Ahoy!")).run(
            "fsm", _persona_document(), name="d", messages=["Bob"], max_seconds=30
        )

        assert report.status == "ok" and report.turns[0].reply == "Ahoy!"

    def test_a_role_that_names_a_connection_is_refused_in_plain_words(self):
        report = FsmTryPort(ScriptedLLM(["x"])).run(
            "fsm", _document(), name="d", messages=["Bob"], max_seconds=30
        )

        assert report.status == "refused"
        assert "role 'voice'" in report.error and "connection 'fast'" in report.error
        assert "base model" in report.error

    def test_the_refusal_names_no_unrelated_state_kind(self):
        report = FsmTryPort(ScriptedLLM(["x"])).run(
            "fsm", _document(), name="d", messages=["Bob"], max_seconds=30
        )

        assert "'conversation' state" not in report.error


class TestIdeasAndDurable:
    def test_a_role_name_is_a_name_an_idea_may_be_about(self):
        from fsm_llm.agents.meta_design.ideas import draft_names

        assert "voice" in draft_names("fsm", _with_role()).names
        assert "voice" not in draft_names("fsm", _spec()).names

    def test_a_saved_session_with_roles_resumes_editable(self, tmp_path):
        session, _ = _session()
        session._library_dir = (
            tmp_path  # a session over a library saves its design there
        )
        saved = session.save_session("roled")
        assert saved.kind is ReplyKind.COMMAND, saved.text

        llm = ScriptedMetaLLM(intents=["fsm"])
        again = DesignSession(
            llm,
            config=MetaBuilderConfig(model="m", max_repair_rounds=0),
            roles=FACTS,
            library_dir=tmp_path,
        )
        opened = again.resume("roled")

        assert opened.kind is not ReplyKind.REFUSED, opened.text
        assert again.current.artifact == session.current.artifact
        assert again.snapshot().editable is True
