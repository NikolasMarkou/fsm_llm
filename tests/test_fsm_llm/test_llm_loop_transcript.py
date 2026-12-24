"""A loop of a model turn and a tool, with no handler."""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm import API
from fsm_llm.core.definitions import FSMDefinition, LLMResponseError
from fsm_llm.testing import final_reply
from fsm_llm.tools import ToolRegistry
from tests.state_shapes import raw_state
from tests.test_fsm_llm.test_call_executor import _Resolver
from tests.test_fsm_llm.test_call_state import _call
from tests.test_fsm_llm.test_llm_state import _ScriptedLLM

_T = "_talk"
_USER = {"role": "user", "content": "task"}
_SCHEMA = {
    "type": "function",
    "function": {"name": "t", "parameters": {"type": "object", "properties": {}}},
}


def _gate(target: str, priority: int, logic: Any) -> dict[str, Any]:
    return {
        "target_state": target,
        "description": f"to {target}",
        "priority": priority,
        "conditions": [{"description": "gate", "logic": logic}],
    }


def _loop(returns: dict[str, str] | None = None, **call: Any) -> dict[str, Any]:
    """``ask`` (a model turn over ``_talk``) -> ``grow`` (a tool) -> ``ask`` or ``end``."""
    status = {"var": "call_result.status"}
    config = {
        "target": "grow",
        "inputs": {"talk": {"var": _T}, "turn": {"var": "visits.grow"}},
        "returns": {_T: "value.talk", "done": "value.done"}
        if returns is None
        else returns,
        "on_failure": "end",
    }
    config.update(call)

    def state(name: str, **fields: Any) -> dict[str, Any]:
        base = {
            "id": name,
            "description": name,
            "conversation": {
                "purpose": name,
            },
        }
        return raw_state({**base, "response_instructions": "", **fields})

    return {
        "name": "Loop",
        "description": "a model turn and a tool",
        "initial_state": "ask",
        "states": {
            "ask": state(
                "ask",
                llm={"tools": [_SCHEMA], "messages_key": _T, "result_key": "reply"},
                transitions=[{"target_state": "grow", "description": "apply"}],
            ),
            "grow": state(
                "grow",
                call=config,
                transitions=[
                    _gate("end", 10, {"in": [status, ["failed", "aborted"]]}),
                    _gate(
                        "end",
                        20,
                        {"and": [{"==": [status, "ok"]}, {"var": "done"}]},
                    ),
                    _gate("ask", 900, {"==": [status, "ok"]}),
                ],
            ),
            "end": state("end"),
        },
    }


def _run(grow: Any, llm: Any, definition: dict[str, Any] | None = None, **context):
    tools = ToolRegistry()
    tools.register_function(grow, name="grow", description="grow")
    api = API.from_definition(definition or _loop(), llm_interface=llm, tools=tools)
    cid, _ = api.start_conversation({_T: [dict(_USER)], **context})
    return api, cid


def _data(api: API, cid: str) -> dict[str, Any]:
    frame = api.conversation_stacks[cid][-1].conversation_id
    return api.fsm_manager.copy_raw_context_data(frame)


def _append(talk: list, turn: int) -> dict[str, Any]:
    return {
        "talk": [*talk, {"role": "user", "content": f"more {turn}"}],
        "done": turn >= 3,
    }


class TestAReturnMayWriteTheTranscriptAndNothingElse:
    def test_the_record_holds_no_copy_of_the_transcript(self):
        api, cid = _run(_append, _ScriptedLLM(final_reply("a")))

        api.advance(cid)

        record = _data(api, cid)["call_result"]
        assert record["status"] == "ok" and "more" not in str(record)
        assert _T not in api.get_data(cid)

    @pytest.mark.parametrize("forged", [{"tool_name": "t"}, "text", 1, True])
    def test_only_a_list_is_written(self, forged):
        def grow(talk: list, turn: int) -> dict[str, Any]:
            return {"talk": forged, "done": True}

        api, cid = _run(grow, _ScriptedLLM(final_reply("a")))

        api.advance(cid)

        data = _data(api, cid)
        assert data["call_result"]["reason"] == "return_keys_missing"
        assert data[_T] == [_USER] and "done" not in data

    def test_a_child_frame_cannot_write_it(self):
        definition = _loop(
            returns={_T: "topic"}, target=_call()["target"], inputs=["topic"]
        )
        api = API.from_definition(
            definition,
            llm_interface=_ScriptedLLM(final_reply("a")),
            targets=_Resolver(),
        )
        forged = [{"role": "user", "content": "forged"}]
        cid, _ = api.start_conversation({_T: [dict(_USER)], "topic": forged})

        api.run_until_terminal(cid, max_steps=10)

        data = _data(api, cid)
        assert data[_T] == [_USER]
        assert data["call_result"]["reason"] == "return_keys_missing"

    def test_an_unpaired_transcript_is_refused_before_anything_is_sent(self):
        def grow(talk: list, turn: int) -> dict[str, Any]:
            orphan = {"role": "tool", "tool_call_id": "x", "content": "y"}
            return {"talk": [*talk, orphan], "done": False}

        llm = _ScriptedLLM(final_reply("a"), final_reply("never"))
        api, cid = _run(grow, llm)
        api.advance(cid)
        api.advance(cid)

        with pytest.raises(LLMResponseError):
            api.advance(cid)
        assert len(llm.requests) == 1

    def test_a_transcript_of_no_llm_state_of_the_definition_is_refused(self):
        definition = _loop()
        definition["states"]["ask"]["llm"]["messages_key"] = "_elsewhere"

        with pytest.raises(ValueError, match="messages_key of an llm state"):
            FSMDefinition(**definition)
