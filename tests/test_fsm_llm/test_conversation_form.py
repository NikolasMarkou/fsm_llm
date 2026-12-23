"""``conversation`` is a form of a state, and a state with no form only binds and routes."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from fsm_llm import API
from fsm_llm.core.definitions import ConversationStateConfig, FSMDefinition, State
from fsm_llm.core.verify import FSMValidator
from fsm_llm.testing import ScriptedLLM, final_reply

_FLAT: dict[str, Any] = {
    "purpose": "p",
    "extraction_instructions": "x",
    "response_instructions": "r",
    "required_context_keys": ["k"],
    "extraction_retries": 1,
    "extraction_confidence_threshold": 0.5,
    "field_extractions": [],
    "classification_extractions": [],
    "say": "hello",
}


def _edge(target: str, **more: Any) -> dict[str, Any]:
    return {"target_state": target, "description": f"to {target}", **more}


def _fsm(middle: dict[str, Any], **top: Any) -> dict[str, Any]:
    """``mid`` (the state under test, the first one) -> ``left`` or ``right``."""
    end = {"purpose": "end", "response_instructions": ""}
    return {
        "name": "Form",
        "description": "d",
        "initial_state": "mid",
        "states": {
            "mid": {"id": "mid", "description": "Pick a side", **middle},
            "left": {"id": "left", "description": "l", "conversation": end},
            "right": {"id": "right", "description": "r", "conversation": end},
        },
        **top,
    }


class TestTheFlatFieldsAreRefused:
    def test_the_list_is_every_setting_of_the_form(self):
        assert set(_FLAT) <= set(ConversationStateConfig.model_fields)

    @pytest.mark.parametrize("name", sorted(_FLAT))
    @pytest.mark.parametrize("version", ["4.1", "5.0", "6.0"])
    def test_by_name_with_the_new_place_and_the_script(self, name: str, version: str):
        data = _fsm({"transitions": [_edge("left"), _edge("right")]}, version=version)
        data["states"]["mid"][name] = _FLAT[name]
        with pytest.raises(ValidationError) as caught:
            FSMDefinition(**data)
        message = str(caught.value)
        assert f"['{name}'] are settings of the conversation form" in message
        assert "scripts/convert_to_conversation_form.py" in message
        assert FSMValidator(data).validate().is_valid is False

    def test_an_unknown_setting_of_the_form_is_refused(self):
        with pytest.raises(ValidationError, match="Extra inputs"):
            ConversationStateConfig(purpose="p", reply="x")  # type: ignore[call-arg]

    def test_purpose_is_required_in_the_form_and_only_there(self):
        with pytest.raises(ValidationError, match="purpose"):
            State(id="s", description="d", conversation={})  # type: ignore[arg-type]
        assert State(id="s", description="d").conversation is None

    def test_the_default_version_is_6_0(self):
        data = _fsm({"transitions": [_edge("left"), _edge("right")]})
        assert FSMDefinition(**data).version == "6.0"


class TestAStateWithNoForm:
    def test_it_binds_routes_and_asks_no_model(self):
        """An edge that requires a key it does not hold does not make it extract the key."""
        gate = [{"description": "side", "requires_context_keys": ["side"]}]
        data = _fsm(
            {
                "set": {"seen": True},
                "transitions": [
                    _edge("left", priority=1, conditions=gate),
                    _edge("right", priority=2),
                ],
            }
        )
        llm = ScriptedLLM(default_response="never", extraction_data={"side": "left"})
        api = API.from_definition(data, llm_interface=llm)
        cid, greeting = api.start_conversation()
        step = api.advance(cid)
        assert (greeting, step.response, step.state_after) == ("", None, "right")
        assert api.get_data(cid)["seen"] is True
        assert llm.call_history == []

    def test_a_tie_still_goes_to_the_classifier(self):
        pick = '{"reasoning": "r", "intent": "left", "confidence": 0.9}'
        llm = ScriptedLLM([final_reply(pick)])
        api = API.from_definition(
            _fsm({"transitions": [_edge("left"), _edge("right")]}), llm_interface=llm
        )
        cid, _ = api.start_conversation()
        assert api.advance(cid).state_after == "left"
        ((method, request),) = llm.call_history
        assert method == "complete"
        # with no purpose the description says what the state is for
        assert "Pick a side" in str(request.messages)
