"""``llm.say``: the model's own text is the user-facing reply (plan 2026-12-18 D-010).

An ``llm`` state with ``say: true``: when a turn ends (stays) on the state, Pass 2 speaks the
``final`` text of the record the state just wrote, with no second model call, exactly as a
state-level ``say`` does. A record that is not a ``final`` (or has no text) leaves Pass 2 as it
was. A model never writes the field (it is an ``LLM_SETTING_KEYS`` entry, shared by G5 and V7).
"""

from __future__ import annotations

from typing import Any

from fsm_llm import API
from fsm_llm.core.definitions import FSMDefinition
from tests.test_fsm_llm.support import _state
from tests.test_fsm_llm.test_llm_state import (
    _MESSAGES,
    _ScriptedLLM,
    final_reply,
)


def _fsm(*, say: bool = True) -> dict[str, Any]:
    """intake -> call_model (llm, plain, say) -> stays on a `final` reply, or tools on `calls`."""
    return {
        "name": "SayTurn",
        "description": "An llm state that speaks its own text",
        "initial_state": "intake",
        "states": {
            "intake": _state(
                "intake",
                transitions=[{"target_state": "call_model", "description": "go"}],
            ),
            "call_model": _state(
                "call_model",
                llm={"plain": True, "say": say, "instructions": "Answer the user."},
                transitions=[
                    {
                        "target_state": "tools",
                        "description": "the model asked for tools",
                        "priority": 1,
                        "conditions": [
                            {
                                "description": "calls",
                                "requires_context_keys": ["completion_result"],
                                "logic": {
                                    "==": [{"var": "completion_result.kind"}, "calls"]
                                },
                            }
                        ],
                    }
                ],
            ),
            "tools": _state("tools"),
        },
    }


def _start(api: API) -> str:
    conv_id, greeting = api.start_conversation(
        initial_context={_MESSAGES: [{"role": "user", "content": "hi"}]}
    )
    assert greeting == ""
    return conv_id


def test_an_llm_state_with_say_speaks_its_own_final_text():
    llm = _ScriptedLLM(final_reply("Hello there."))
    api = API.from_definition(_fsm(), llm_interface=llm)
    conv_id = _start(api)

    # turn 1: intake -> call_model (arrival makes no call); call_model is silent, no reply
    assert api.converse("go", conv_id) == ""
    assert llm.requests == []

    # turn 2: call_model runs its one call and stays; Pass 2 speaks its `final` text
    assert api.converse("again", conv_id) == "Hello there."
    assert [name for name, _ in llm.call_history] == ["complete"]
    assert "Hello there." in api.get_conversation_history(conv_id)[-1]["system"]


def test_a_plain_llm_state_without_say_stays_silent_on_a_final_reply():
    llm = _ScriptedLLM(final_reply("Hello there."))
    api = API.from_definition(_fsm(say=False), llm_interface=llm)
    conv_id = _start(api)

    assert api.converse("go", conv_id) == ""
    # the state stays and says nothing (response_instructions "") ; the call still ran
    assert api.converse("again", conv_id) == ""
    assert [name for name, _ in llm.call_history] == ["complete"]


def test_say_is_a_field_of_the_llm_config():
    definition = FSMDefinition(**_fsm())
    assert definition.states["call_model"].llm.say is True
