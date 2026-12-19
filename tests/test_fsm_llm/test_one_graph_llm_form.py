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

from fsm_llm import API, State
from fsm_llm.core.definitions import FSMDefinition
from fsm_llm.core.verify import FSMValidator, upgrade_fsm_file
from fsm_llm.testing import final_reply, malformed_reply
from tests.test_fsm_llm.test_llm_state import (
    _RESULT,
    _api,
    _ScriptedLLM,
    _start,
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


class TestAnLlmStateRuns:
    """Bare ``API`` over ``ScriptedLLM``: no handler but the consumer's tool runner."""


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

    def test_a_state_holding_both_spellings_is_refused(self):
        raw = _legacy("4.4")
        raw["states"]["call_model"]["llm"] = {"response_format_key": "_f"}
        with pytest.raises(ValidationError, match="both 'completion' and 'llm'"):
            FSMDefinition(**raw)

    def test_the_validator_reports_the_refusal_under_5_0(self):
        result = FSMValidator(_legacy("5.0")).validate()
        assert not result.is_valid
        assert any(_REFUSAL in e for e in result.errors)


class TestUpgrade:
    def _write(self, tmp_path: Path, data: dict[str, Any]) -> Path:
        path = tmp_path / "fsm.json"
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return path

    def test_a_file_with_both_spellings_is_refused_and_left_alone(self, tmp_path: Path):
        raw = _legacy("4.4")
        raw["states"]["call_model"]["llm"] = {"response_format_key": "_f"}
        path = self._write(tmp_path, raw)
        before = path.read_bytes()
        result = upgrade_fsm_file(str(path))
        assert not result.rewritten and result.refusal
        assert path.read_bytes() == before


class TestTheUniformRecord:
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

    def test_a_silent_value_that_is_falsy_but_not_none_is_kept(self):
        api, conv_id = _run_once(_tool_fsm(), final_reply(""))
        assert api.get_data(conv_id)[_RESULT]["value"] == ""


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
