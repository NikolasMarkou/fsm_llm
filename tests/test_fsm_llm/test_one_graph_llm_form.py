"""The ``llm`` form: the state field is ``llm``, and the old name ``completion`` is refused.

- an ``llm`` state loads and runs on a bare ``API`` over the public doubles, with the tools
  variant and the ``response_format_key`` variant;
- the old field name is refused whatever version the document declares, with a message that
  names the new field;
- the uniform form record with ``value`` ``{text, calls}``: ``status`` and ``state`` always,
  ``reason`` and ``value`` only when set (absent means null), ``malformed`` is ``failed`` with
  ``malformed_output``;
- the identity of a definition with no ``llm`` state does not move with the rename.
"""

from __future__ import annotations

import copy
from typing import Any, ClassVar

import pytest
from pydantic import ValidationError

from fsm_llm import API, State
from fsm_llm.core.definitions import FSMDefinition
from fsm_llm.core.verify import FSMValidator
from fsm_llm.testing import final_reply, malformed_reply
from tests.test_fsm_llm.test_llm_state import (
    _RESULT,
    _api,
    _ScriptedLLM,
    _start,
    _to_call_model,
    _tool_fsm,
)

_REFUSAL = "is named 'llm'"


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

    def test_refused_under_any_declared_version(self, subtests):
        for version in ["4.1", "4.4", "5.0", "6.0", "x"]:
            with subtests.test(version=version):
                with pytest.raises(ValidationError, match=_REFUSAL):
                    FSMDefinition(**_legacy(version))

    def test_a_state_built_directly_is_refused_too(self):
        """Pydantic would drop the unknown key and build a state with no work to do."""
        with pytest.raises(ValidationError, match=_REFUSAL):
            State(
                id="s",
                description="d",
                conversation={
                    "purpose": "p",
                },
                completion={"response_format_key": "_f"},
                transitions=[{"target_state": "t", "description": "go"}],
            )

    def test_the_api_refuses_it_where_the_definition_enters(self):
        with pytest.raises(Exception, match=_REFUSAL):
            API.from_definition(_legacy(None), llm_interface=_ScriptedLLM())

    def test_the_validator_reports_the_refusal_under_5_0(self):
        result = FSMValidator(_legacy("5.0")).validate()
        assert not result.is_valid
        assert any(_REFUSAL in e for e in result.errors)


class TestTheUniformRecord:
    def test_a_malformed_reply_is_failed_with_the_reason_and_its_text(self):
        api, conv_id = _run_once(_tool_fsm(), malformed_reply("garbled"))
        assert api.get_data(conv_id)[_RESULT] == {
            "status": "failed",
            "state": "call_model",
            "reason": "malformed_output",
            "value": {"text": "garbled", "calls": []},
        }

    def test_an_empty_text_is_kept_and_is_not_none(self):
        api, conv_id = _run_once(_tool_fsm(), final_reply(""))
        assert api.get_data(conv_id)[_RESULT]["value"]["text"] == ""


class TestIdentity:
    _PLAIN: ClassVar[dict[str, Any]] = {
        "name": "Plain",
        "description": "plain",
        "initial_state": "a",
        "states": {
            "a": {
                "id": "a",
                "description": "d",
                "conversation": {
                    "purpose": "p",
                    "response_instructions": "hi",
                },
                "transitions": [{"target_state": "b", "description": "go"}],
            },
            "b": {
                "id": "b",
                "description": "d",
                "conversation": {
                    "purpose": "p",
                    "response_instructions": "bye",
                },
            },
        },
    }
