"""The ``llm`` form (One Graph plan 31d45e86, step 9, D-021): ``completion`` is ``llm``.

Four things, each of which fails on the parent commit (where the field is still ``completion``):

- an ``llm`` state loads and runs on a bare ``API`` over the public doubles, with the tools
  variant and the ``response_format_key`` variant;
- the old field name: refused under 5.0 and under an omitted ``version`` with a message that
  names the new field, read as ``llm`` by the reader of a definition that declares 4.x, and
  rewritten by ``fsm-llm-validate --upgrade`` (stamp 5.0, the result loads, the file is atomic);
- the uniform form record beside ``{kind, text, calls}``: ``status`` and ``state`` always,
  ``reason`` and ``value`` only when set (absent means null), ``malformed`` is ``failed`` with
  ``malformed_output``;
- the identity of a definition with no ``llm`` state does not move with the rename.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, ClassVar

import pytest
from pydantic import ValidationError

from fsm_llm import API, LLMStateConfig, State
from fsm_llm.core.definitions import FSMDefinition
from fsm_llm.core.definitions.legacy import (
    read_older_definition,
    rename_removed_state_fields,
)
from fsm_llm.core.definitions.schema import FIELD_VERSIONS, newer_fields
from fsm_llm.core.state_kinds import StateKindName, kind_of
from fsm_llm.core.verify import FSMValidator, upgrade_fsm_file
from fsm_llm.testing import final_reply, malformed_reply, tool_call_reply
from tests.test_fsm_llm.test_llm_state import (
    _FORMAT,
    _RESULT,
    _api,
    _context,
    _ScriptedLLM,
    _start,
    _structured_fsm,
    _to_call_model,
    _tool_fsm,
)

_REFUSAL = "renamed 'llm'"


def _legacy(version: str | None) -> dict[str, Any]:
    """The tool FSM written the way a 4.x file wrote it: ``completion`` for ``llm``."""
    fsm = copy.deepcopy(_tool_fsm())
    state = fsm["states"]["call_model"]
    state["completion"] = state.pop("llm")
    if version is not None:
        fsm["version"] = version
    return fsm


def _run_once(fsm: dict[str, Any], reply: Any, **context: Any) -> tuple[API, str]:
    api = _api(fsm, _ScriptedLLM(reply))
    conv_id = _start(api, **context)
    _to_call_model(api, conv_id)
    api.advance(conv_id)
    return api, conv_id


class TestTheKindIsLlm:
    def test_the_field_the_kind_and_the_config_class(self):
        state = FSMDefinition(**_tool_fsm()).states["call_model"]
        assert isinstance(state.llm, LLMStateConfig)
        assert kind_of(state).name == StateKindName.LLM.value == "llm"
        assert state.kind == "llm"
        assert "completion" not in State.model_fields
        assert "llm" in State.model_fields

    def test_the_old_names_are_gone(self):
        import fsm_llm
        import fsm_llm.core.state_kinds as kinds
        import fsm_llm.engine.kinds as engine_kinds

        assert not hasattr(fsm_llm, "CompletionStateConfig")
        assert not hasattr(kinds, "COMPLETION")
        assert not hasattr(kinds, "CompletionStateKind")
        assert not hasattr(engine_kinds, "CompletionExecutor")
        assert engine_kinds.LLMExecutor.kind == "llm"
        with pytest.raises(ImportError):
            __import__("fsm_llm.engine.kinds.completion")
        with pytest.raises(ImportError):
            __import__("fsm_llm.core.kind_completion")

    def test_the_field_is_a_5_0_field_of_the_registry(self):
        assert FIELD_VERSIONS["State.llm"] == "5.0"
        assert "State.completion" not in FIELD_VERSIONS


class TestAnLlmStateRuns:
    """Bare ``API`` over ``ScriptedLLM``: no handler but the consumer's tool runner."""

    def test_the_tools_variant(self):
        llm = _ScriptedLLM(tool_call_reply(("add", {"a": 2, "b": 3})), final_reply("5"))
        log: list[str] = []
        api = _api(_tool_fsm(), llm, tool_log=log)
        conv_id = _start(api)
        _to_call_model(api, conv_id)
        assert api.advance(conv_id).state_after == "run_tools"
        assert log == ["add"]
        api.advance(conv_id)
        step = api.advance(conv_id)
        assert step.state_after == "done" and step.ended
        assert [r.tools is not None for r in llm.requests] == [True, True]
        assert llm.other_calls == []

    def test_the_response_format_variant(self):
        llm = _ScriptedLLM(final_reply('{"answer": "5"}'))
        api = _api(_structured_fsm(), llm)
        conv_id = _start(api, _answer_format=_FORMAT)
        _to_call_model(api, conv_id)
        step = api.advance(conv_id)
        (request,) = llm.requests
        assert request.response_format == _FORMAT and request.tools is None
        assert step.state_after == "done"
        assert api.get_data(conv_id)[_RESULT]["text"] == '{"answer": "5"}'


class TestTheOldFieldName:
    def test_refused_under_the_default_version(self):
        with pytest.raises(ValidationError) as caught:
            FSMDefinition(**_legacy(None))
        text = str(caught.value)
        assert "'completion'" in text and _REFUSAL in text
        assert "fsm-llm-validate --upgrade" in text

    def test_refused_under_5_0_and_above(self, subtests):
        for version in ["5.0", "5.1", "6.0"]:
            with subtests.test(version=version):
                with pytest.raises(ValidationError, match=_REFUSAL):
                    FSMDefinition(**_legacy(version))

    def test_refused_under_a_version_that_does_not_parse(self, subtests):
        """An unknown version is not 'below 5.0': nothing is read as an old file."""
        for version in ["1.3.0", "x", ""]:
            with subtests.test(version=version):
                with pytest.raises(ValidationError):
                    FSMDefinition(**_legacy(version))

    def test_a_state_built_directly_is_refused_too(self):
        """Pydantic would drop the unknown key and build a state with no work to do."""
        with pytest.raises(ValidationError, match=_REFUSAL):
            State(
                id="s",
                description="d",
                purpose="p",
                completion={"response_format_key": "_f"},
                transitions=[{"target_state": "t", "description": "go"}],
            )

    def test_the_api_refuses_it_where_the_definition_enters(self):
        with pytest.raises(Exception, match=_REFUSAL):
            API.from_definition(_legacy(None), llm_interface=_ScriptedLLM())

    def test_the_reader_loads_a_4_x_definition_as_llm(self, subtests):
        for version in ["4.0", "4.1", "4.3", "4.4"]:
            with subtests.test(version=version):
                definition = FSMDefinition(**_legacy(version))
                state = definition.states["call_model"]
                assert isinstance(state.llm, LLMStateConfig) and state.kind == "llm"
                assert definition.version == version  # the reader changes no version
                assert (
                    "completion" not in definition.model_dump()["states"]["call_model"]
                )

    def test_the_reader_copies_and_keeps_the_key_order(self):
        raw = _legacy("4.4")
        before = copy.deepcopy(raw)
        read = read_older_definition(raw)
        assert raw == before and read is not raw
        keys = list(read["states"]["call_model"])
        assert keys.index("llm") == list(before["states"]["call_model"]).index(
            "completion"
        )

    def test_a_definition_with_no_old_field_is_returned_as_is(self):
        raw = _tool_fsm()
        assert read_older_definition(raw) is raw
        assert rename_removed_state_fields(raw) is raw

    def test_a_state_holding_both_spellings_is_refused(self):
        raw = _legacy("4.4")
        raw["states"]["call_model"]["llm"] = {"response_format_key": "_f"}
        with pytest.raises(ValidationError, match="both 'completion' and 'llm'"):
            FSMDefinition(**raw)

    def test_the_reader_upgrade_runs_the_same_engine(self):
        """One evaluator, one code path: a 4.4 file reads as llm and runs as llm."""
        api = _api(_legacy("4.4"), _ScriptedLLM(final_reply("5")))
        conv_id = _start(api)
        _to_call_model(api, conv_id)
        assert api.advance(conv_id).state_after == "done"
        assert api.get_data(conv_id)[_RESULT]["status"] == "ok"

    def test_the_validator_warns_that_a_read_file_needs_5_0(self):
        result = FSMValidator(_legacy("4.4")).validate()
        assert result.is_valid
        assert any("State.llm" in w and "5.0" in w for w in result.warnings)
        assert not any("Unknown key 'completion'" in w for w in result.warnings)

    def test_the_validator_reports_the_refusal_under_5_0(self):
        result = FSMValidator(_legacy("5.0")).validate()
        assert not result.is_valid
        assert any(_REFUSAL in e for e in result.errors)

    def test_the_schema_finding_names_the_state(self):
        (finding,) = newer_fields(FSMDefinition(**_legacy("4.4")))
        assert (finding.model, finding.field, finding.state_id) == (
            "State",
            "llm",
            "call_model",
        )
        assert (finding.introduced, finding.declared) == ("5.0", "4.4")


class TestUpgrade:
    def _write(self, tmp_path: Path, data: dict[str, Any]) -> Path:
        path = tmp_path / "fsm.json"
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return path

    @pytest.mark.parametrize("version", ["4.1", "4.4"])
    def test_a_file_holding_completion_is_rewritten_with_llm(
        self, tmp_path: Path, version: str
    ):
        path = self._write(tmp_path, _legacy(version))
        result = upgrade_fsm_file(str(path))
        assert result.rewritten and result.refusal is None
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["version"] == "5.0"
        state = data["states"]["call_model"]
        assert "completion" not in state and state["llm"]["tools"]
        assert list(data["states"]) == list(_tool_fsm()["states"])
        loaded = FSMDefinition(**data)
        assert loaded.states["call_model"].kind == "llm"
        assert not newer_fields(loaded)

    def test_the_result_is_the_definition_the_reader_gave(self, tmp_path: Path):
        raw = _legacy("4.4")
        path = self._write(tmp_path, raw)
        upgrade_fsm_file(str(path))
        upgraded = FSMDefinition(**json.loads(path.read_text(encoding="utf-8")))
        read = FSMDefinition(**raw)
        assert upgraded.states == read.states
        assert upgraded.version == "5.0" and read.version == "4.4"

    def test_a_file_with_both_spellings_is_refused_and_left_alone(self, tmp_path: Path):
        raw = _legacy("4.4")
        raw["states"]["call_model"]["llm"] = {"response_format_key": "_f"}
        path = self._write(tmp_path, raw)
        before = path.read_bytes()
        result = upgrade_fsm_file(str(path))
        assert not result.rewritten and result.refusal
        assert path.read_bytes() == before

    def test_a_current_file_is_not_touched(self, tmp_path: Path):
        fsm = _tool_fsm()
        fsm["version"] = "5.0"
        path = self._write(tmp_path, fsm)
        before = path.read_bytes()
        result = upgrade_fsm_file(str(path))
        assert not result.rewritten and result.refusal is None
        assert path.read_bytes() == before


class TestTheUniformRecord:
    def test_a_final_reply_is_ok_with_the_text_as_value(self):
        api, conv_id = _run_once(_tool_fsm(), final_reply("5"))
        assert api.get_data(conv_id)[_RESULT] == {
            "kind": "final",
            "text": "5",
            "calls": [],
            "status": "ok",
            "state": "call_model",
            "value": "5",
        }

    def test_a_calls_reply_is_ok_with_a_copy_of_the_calls_as_value(self):
        fsm = _tool_fsm()
        fsm["states"]["run_tools"]["transitions"] = [
            {"target_state": "done", "description": "stop"}
        ]
        llm = _ScriptedLLM(tool_call_reply(("add", {"a": 2, "b": 3})))
        api = API.from_definition(fsm, llm_interface=llm)
        conv_id, _ = api.start_conversation(
            initial_context={
                "_completion_messages": [{"role": "user", "content": "2 + 3"}]
            }
        )
        _to_call_model(api, conv_id)
        api.advance(conv_id)
        record = _context(api, conv_id)[_RESULT]
        assert record["kind"] == "calls"
        assert (record["status"], record["state"]) == ("ok", "call_model")
        assert (
            record["value"] == record["calls"]
            and record["value"] is not record["calls"]
        )
        assert record["value"] == [
            {"id": "call_1", "name": "add", "arguments": {"a": 2, "b": 3}}
        ]
        assert "reason" not in record

    def test_a_malformed_reply_is_failed_with_the_reason_and_no_value(self):
        api, conv_id = _run_once(_tool_fsm(), malformed_reply("garbled"))
        assert api.get_data(conv_id)[_RESULT] == {
            "kind": "malformed",
            "text": "garbled",
            "calls": [],
            "status": "failed",
            "state": "call_model",
            "reason": "malformed_output",
        }

    def test_a_final_reply_with_no_text_has_no_value_key(self):
        api, conv_id = _run_once(_tool_fsm(), final_reply(None))
        record = api.get_data(conv_id)[_RESULT]
        assert record["status"] == "ok" and "value" not in record
        assert "reason" not in record and record["text"] is None

    def test_a_silent_value_that_is_falsy_but_not_none_is_kept(self):
        api, conv_id = _run_once(_tool_fsm(), final_reply(""))
        assert api.get_data(conv_id)[_RESULT]["value"] == ""

    def test_the_state_is_the_one_that_ran_the_call(self):
        fsm = _tool_fsm()
        fsm["states"]["second"] = copy.deepcopy(fsm["states"]["call_model"])
        fsm["states"]["second"]["id"] = "second"
        fsm["states"]["second"]["llm"]["result_key"] = "second_result"
        for edge in fsm["states"]["second"]["transitions"]:
            for cond in edge["conditions"]:
                cond["requires_context_keys"] = ["second_result"]
                cond["logic"] = {
                    "==": [
                        {"var": "second_result.kind"},
                        cond["logic"]["=="][1],
                    ]
                }
        fsm["states"]["call_model"]["transitions"][1]["target_state"] = "second"
        api = _api(fsm, _ScriptedLLM(final_reply("a"), final_reply("b")))
        conv_id = _start(api)
        _to_call_model(api, conv_id)
        api.advance(conv_id)
        api.advance(conv_id)
        data = api.get_data(conv_id)
        assert data[_RESULT]["state"] == "call_model"
        assert data["second_result"]["state"] == "second"

    def test_the_shared_keys_are_the_ones_of_form_record(self):
        from fsm_llm.core.codes import Reason, Status
        from fsm_llm.core.definitions.results import form_record

        shared = form_record("s", Status.FAILED, Reason.MALFORMED_OUTPUT)
        assert shared == {
            "status": "failed",
            "state": "s",
            "reason": "malformed_output",
        }


class TestIdentity:
    _PLAIN: ClassVar[dict[str, Any]] = {
        "name": "Plain",
        "description": "plain",
        "initial_state": "a",
        "states": {
            "a": {
                "id": "a",
                "description": "d",
                "purpose": "p",
                "response_instructions": "hi",
                "transitions": [{"target_state": "b", "description": "go"}],
            },
            "b": {
                "id": "b",
                "description": "d",
                "purpose": "p",
                "response_instructions": "bye",
            },
        },
    }

    def test_the_id_of_a_definition_with_no_llm_state_did_not_move(self):
        """Recorded on the parent commit (40baa8b9), where the field was ``completion``."""
        assert API.process_fsm_definition(copy.deepcopy(self._PLAIN))[1] == (
            "fsm_Plain_4775faf4"
        )
        explicit = {**copy.deepcopy(self._PLAIN), "version": "4.4"}
        assert API.process_fsm_definition(explicit)[1] == "fsm_Plain_276a1700"

    def test_the_id_of_a_definition_with_an_llm_state_follows_the_field_name(self):
        """The key is part of the hash: the id of such a definition moves (BREAKING)."""
        a = API.process_fsm_definition(copy.deepcopy(_tool_fsm()))[1]
        b = API.process_fsm_definition(copy.deepcopy(_structured_fsm()))[1]
        assert a != b
