"""What an observer reads from the event log in place of a hook: the end of a conversation
and the error of a failed turn. The rows drive a real ``API`` over a scripted model."""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm import API
from fsm_llm.core.definitions import LLMResponseError
from fsm_llm.runtime import EventLog
from fsm_llm.testing import ScriptedLLM
from tests.test_fsm_llm.support import stacked
from tests.test_fsm_llm_testing.support import _chain, _stuck


class _Failing(ScriptedLLM):
    """Answers the greeting, then fails every reply to a user message."""

    def generate_response(self, request: Any) -> Any:
        if request.user_message:
            raise LLMResponseError("password=hunter2")
        return super().generate_response(request)


def _api(definition: dict[str, Any], log: EventLog, llm: Any = None) -> API:
    llm = llm or ScriptedLLM(extraction_data={}, default_response="ok")
    return API.from_definition(definition, llm_interface=llm, event_log=log)


class TestTheEndRecord:
    def test_a_host_log_ends_with_the_state_the_conversation_ended_in(self):
        log = EventLog()
        api = _api(_chain(), log)
        conversation_id, _ = api.start_conversation()
        api.advance(conversation_id)
        api.end_conversation(conversation_id)

        last = list(log.read(conversation_id))[-1]
        assert (last["type"], last["source"], last["state"]) == (
            "context/record",
            "end",
            "b",
        )
        assert last["frame"] == 0 and "state_ref" not in last

    def test_the_state_is_the_one_of_the_top_frame(self):
        log = EventLog()
        llm = ScriptedLLM(extraction_data={}, default_response="ok")
        api, conversation_id = stacked(_chain(), llm=llm, event_log=log)
        api.advance(conversation_id)
        api.end_conversation(conversation_id)

        assert list(log.read(conversation_id))[-1]["state"] == "b"

    def test_a_shape_log_keeps_the_record(self):
        log = EventLog(privacy="shape")
        api = _api(_chain(), log)
        conversation_id, _ = api.start_conversation()
        api.end_conversation(conversation_id)

        last = list(log.read(conversation_id))[-1]
        assert (last["source"], last["state"]) == ("end", "a")

    def test_the_end_record_changes_no_fold(self, tmp_path):
        log = EventLog(tmp_path)
        api = _api(_chain(), log)
        conversation_id, _ = api.start_conversation()
        api.advance(conversation_id)
        before = api.get_data(conversation_id)
        api.end_conversation(conversation_id)

        resumed, _ = api.resume(conversation_id)
        assert api.get_current_state(resumed) == "b"
        assert api.get_data(resumed) == before

    def test_the_log_an_api_owns_in_memory_forgets_the_conversation(self):
        llm = ScriptedLLM(extraction_data={}, default_response="ok")
        api = API.from_definition(_chain(), llm_interface=llm)
        conversation_id, _ = api.start_conversation()
        api.end_conversation(conversation_id)

        assert list(api.event_log.read(conversation_id)) == []


class TestTheErrorOfATurn:
    def _ends(self, log: EventLog, llm: Any) -> list[dict[str, Any]]:
        api = _api(_stuck(), log, llm)
        conversation_id, _ = api.start_conversation()
        try:
            api.converse("x", conversation_id)
        except Exception:
            pass
        return list(log.query(conversation_id, types=["turn/end"]))

    def test_a_failed_turn_names_the_type_and_never_the_text(self):
        log = EventLog()
        (end,) = self._ends(log, _Failing(extraction_data={}, default_response="ok"))

        assert end["outcome"] != "committed"
        assert end["error_type"] != "" and "hunter2" not in str(end)
        assert isinstance(end["error_type"], str)

    def test_a_committed_turn_has_no_error_type(self):
        (end,) = self._ends(EventLog(), None)

        assert end["outcome"] == "committed"
        assert "error_type" not in end

    def test_a_shape_log_keeps_the_error_type(self):
        log = EventLog(privacy="shape")
        (end,) = self._ends(log, _Failing(extraction_data={}, default_response="ok"))

        assert "error_type" in end

    @pytest.mark.asyncio
    async def test_a_cancelled_turn_is_told_by_its_outcome_alone(self):
        import asyncio

        class Slow(ScriptedLLM):
            async def agenerate_response(self, request: Any) -> Any:
                if request.user_message:
                    await asyncio.sleep(30)
                return await super().agenerate_response(request)

        log = EventLog()
        api = _api(_stuck(), log, Slow(extraction_data={}, default_response="ok"))
        conversation_id, _ = await api.astart_conversation()
        turn = asyncio.ensure_future(api.aconverse("x", conversation_id))
        await asyncio.sleep(0.2)
        turn.cancel()
        with pytest.raises(asyncio.CancelledError):
            await turn

        (end,) = log.query(conversation_id, types=["turn/end"])
        assert "error_type" not in end
