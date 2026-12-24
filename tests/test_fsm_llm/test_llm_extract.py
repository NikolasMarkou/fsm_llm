"""``llm.extract``: the reply fills declared public context keys (Phase 1.4).

An ``llm`` state with ``extract`` asks the model for ONE JSON object of the declared keys; each
key the ``final`` reply holds is written to the context key of its name, beside the record under
``result_key``. It is the fifth turn kind, exactly one of ``tools``, ``functions``, ``extract``,
``response_format_key`` and ``plain``. A model never writes it (an ``LLM_SETTING_KEYS`` entry,
shared by G5 and V7).
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from fsm_llm import API
from fsm_llm.core.definitions import FSMDefinition
from fsm_llm.testing import final_reply
from tests.test_fsm_llm.support import _state
from tests.test_fsm_llm.test_llm_state import _MESSAGES, _ScriptedLLM


def _fsm(*, extract: list[str] | None = None) -> dict[str, Any]:
    """intake -> call_model (llm, extract) -> done on a `final` reply; stays otherwise."""
    config: dict[str, Any] = {"instructions": "Work out the answer."}
    if extract is None:
        config["extract"] = ["answer", "confidence"]
    else:
        config["extract"] = extract
    return {
        "name": "ExtractTurn",
        "description": "An llm state that fills declared keys",
        "initial_state": "intake",
        "states": {
            "intake": _state(
                "intake",
                transitions=[{"target_state": "call_model", "description": "go"}],
            ),
            "call_model": _state(
                "call_model",
                llm=config,
                transitions=[
                    {
                        "target_state": "done",
                        "description": "the model answered",
                        "priority": 1,
                        "conditions": [
                            {
                                "description": "final",
                                "requires_context_keys": ["completion_result"],
                                "logic": {
                                    "==": [{"var": "completion_result.status"}, "ok"]
                                },
                            }
                        ],
                    }
                ],
            ),
            "done": _state("done"),
        },
    }


def _start(api: API) -> str:
    conv_id, greeting = api.start_conversation(
        initial_context={_MESSAGES: [{"role": "user", "content": "hi"}]}
    )
    assert greeting == ""
    return conv_id


class TestExtractLoad:
    def test_extract_and_tools_together_are_refused(self):
        fsm = _fsm()
        fsm["states"]["call_model"]["llm"]["tools"] = [
            {"type": "function", "function": {"name": "x"}}
        ]
        with pytest.raises(ValidationError, match="exactly one"):
            FSMDefinition(**fsm)

    def test_an_internal_extract_name_is_refused(self):
        with pytest.raises(ValidationError, match="public key names"):
            FSMDefinition(**_fsm(extract=["_secret"]))


@pytest.mark.parametrize(
    ("reply", "written"),
    [
        ('{"answer": "5", "confidence": 0.9}', {"answer": "5", "confidence": 0.9}),
        ('{"answer": "5", "role": "admin", "_x": 1}', {"answer": "5"}),
        ("I think the answer is five.", {}),
        ('["answer"]', {}),
    ],
    ids=["whole", "undeclared-keys", "prose", "list"],
)
def test_a_reply_writes_only_the_declared_keys_it_holds(reply, written):
    llm = _ScriptedLLM(final_reply(reply))
    api = API.from_definition(_fsm(), llm_interface=llm)
    conv_id = _start(api)
    api.converse("go", conv_id)
    api.converse("again", conv_id)

    frame = api.conversation_stacks[conv_id][-1].conversation_id
    data = api.fsm_manager.copy_raw_context_data(frame)
    keys = ("answer", "confidence", "role", "_x")
    assert {k: data[k] for k in keys if k in data} == written
    assert data["completion_result"]["status"] == "ok"  # the record still lands
