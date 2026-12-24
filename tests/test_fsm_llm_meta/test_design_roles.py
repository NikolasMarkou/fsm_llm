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

from fsm_llm.core.fsm_library import LibraryError
from fsm_llm.core.verify.roles import RoleFacts
from fsm_llm.meta.definitions import MetaBuilderConfig
from fsm_llm.testing import ScriptedLLM
from fsm_llm_design import (
    DesignSession,
    EditLane,
    EditOutcome,
    ReplyKind,
    apply_ops,
    decompile,
    ops_roles,
)
from fsm_llm_design.ops import dialect_for, prompt_for
from fsm_llm_design.save_port import LibrarySavePort
from fsm_llm_design.tryrun import FsmTryPort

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
    def test_a_role_op_in_a_lane_without_facts_is_refused_not_applied(self):
        llm = ScriptedLLM([reply([_add()])])
        result = EditLane(llm).edit(_spec(), "add a role", max_rounds=0)

        assert result.outcome is EditOutcome.REFUSED
        assert any("is not one of" in e for e in result.errors)


# --------------------------------------------------------------------------- (b) the ops


class TestAddRole:
    def test_the_input_spec_is_never_changed(self):
        spec = _spec()
        _apply(spec, _add(persona="x"))

        assert spec == _spec()

    def test_a_duplicate_name_is_refused(self):
        result = _apply(_with_role(), _add("voice", persona="again"))

        assert result.errors == ("op #0 (add_role): role 'voice' already exists",)

    def test_a_model_outside_the_connections_is_refused_by_compile_role(self):
        result = _apply(_spec(), _add(model="gpt-4o"))

        assert "not a connection the operator allows" in result.errors[0]
        assert "fast, strong" in result.errors[0]

    def test_a_persona_that_is_not_text_is_refused(self):
        assert "wrong type" in _apply(_spec(), _add(persona=3)).errors[0]
        assert "wrong type" in _apply(_spec(), _add(context_scope="x")).errors[0]


class TestUpdateRole:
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


class TestRemoveRole:
    def test_an_unknown_role_is_refused(self):
        result = _apply(_spec(), {"op": "remove_role", "name": "ghost"})

        assert result.errors == ("op #0 (remove_role): role 'ghost' does not exist",)


class TestSetStateRole:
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

    def test_an_empty_role_is_no_role(self):
        result = _apply(_spec(), {**self.STATE, "role": ""})

        assert "role" not in result.spec["states"][-1]


class TestTheWholeList:
    def test_one_refusal_voids_the_good_role_ops(self):
        spec = _spec()
        result = _apply(spec, _add(persona="ok"), _wear("nowhere", "voice"))

        assert result.applied == 0 and result.spec == spec and len(result.errors) == 1

    def test_a_spec_whose_roles_are_not_a_list_of_objects_raises(self):
        spec = _spec()
        spec["roles"] = {"voice": {}}

        with pytest.raises(ValueError, match="compact FSM spec"):
            apply_ops(spec, [], FACTS)


# --------------------------------------------------------------------------- (c) format, prompt


class TestFormatAndPrompt:
    def _variants(self, facts):
        fmt = ops_roles.response_format(facts)
        return fmt["json_schema"]["schema"]["properties"]["ops"]["items"]["anyOf"]

    def test_with_no_connection_the_prompt_says_to_leave_model_out(self):
        prompt = prompt_for(dialect_for("fsm", NO_MODELS), "{}", "change it")

        assert "leave model out" in prompt and "ONE of" not in prompt


# --------------------------------------------------------------------------- (d) the lane


def _lane(*replies: Any, facts: RoleFacts | None = FACTS):
    llm = ScriptedLLM(list(replies))
    return EditLane(llm, roles=facts), llm


class TestTheLane:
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


# --------------------------------------------------------------------------- (e) decompile


def _document(spec: dict[str, Any] | None = None) -> dict[str, Any]:
    edit, _ = _lane(
        reply([_add(persona="Warm.", model="fast"), _wear("ask_name", "voice")])
    )
    return edit.edit(spec or _spec(), "x", max_rounds=0).artifact


class TestDecompile:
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
    llm = ScriptedMetaLLM(builds=[_reply_with_roles(), *edits])
    session = DesignSession(
        llm, config=MetaBuilderConfig(model="m", max_repair_rounds=0), roles=facts
    )
    session.start("a bot with a voice")
    built = session.send("build it")
    assert built.kind is ReplyKind.BUILD
    return session, llm


class TestSession:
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


class TestDiffAndShow:
    def _docs(self):
        old = _document()
        new = copy.deepcopy(old)
        new["roles"]["voice"]["persona"] = "Loud."
        new["roles"]["extra"] = {"persona": "Hi."}
        new["states"]["done"]["role"] = "extra"
        return old, new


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


class TestDurable:
    def test_a_saved_session_with_roles_resumes_editable(self, tmp_path):
        session, _ = _session()
        session._library_dir = (
            tmp_path  # a session over a library saves its design there
        )
        saved = session.save_session("roled")
        assert saved.kind is ReplyKind.COMMAND, saved.text

        llm = ScriptedMetaLLM()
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
