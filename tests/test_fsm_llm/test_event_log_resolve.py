"""``executable/resolve``: the event a ``call`` state writes when its target resolves.

Every row drives PRODUCT code, a real ``call`` state, never ``EventLog.append``. The rows pin:
the event names the target, the mode and the identities the call resolved to; a target that
does not resolve writes nothing; a failed write is a WARNING and the call goes on; and the
stack fold never moves on the type.
"""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import pytest

from fsm_llm import API
from fsm_llm.runtime import EventLog, EventType, LogWriteError, emit
from fsm_llm.runtime.stores import fold_stack
from fsm_llm.testing import ScriptedLLM
from tests.test_fsm_llm import event_log_child as child
from tests.test_fsm_llm.test_call_log import _api as _call_api
from tests.test_fsm_llm.test_call_log import _play

_ENVELOPE = {"v", "seq", "ts", "conversation_id", "frame", "type"}
_RESOLVE_FIELDS = {"target", "mode", "template_identity", "instance_identity"}


@pytest.fixture
def log(tmp_path: Path):
    with EventLog(tmp_path / "root") as opened:
        yield opened


class TestTheFold:
    def test_a_late_resolve_event_at_frame_zero_after_a_push_keeps_the_child(
        self, log: EventLog
    ):
        api = API(
            child.chat_fsm(),
            llm_interface=ScriptedLLM(default_response="reply"),
            event_log=log,
        )
        cid, _ = api.start_conversation()
        late = api.event_scope(cid)  # bound to frame 0 now
        api.push_fsm(cid, child.tool_fsm())
        with late:
            emit(EventType.EXECUTABLE_RESOLVE, target="t", mode="frame")
        stack = fold_stack(log.read(cid), log.get_json)
        assert stack is not None and len(stack.frames) == 1


class TestExecutableResolve:
    def test_a_frame_call_names_the_target_the_mode_and_both_identities(
        self, log: EventLog
    ):
        cid = _play(_call_api(log))
        (event,) = [e for e in log.read(cid) if e["type"] == "executable/resolve"]
        assert set(event) <= _RESOLVE_FIELDS | _ENVELOPE
        assert event["mode"] == "frame" and event["target"]
        assert event["template_identity"] == f"template:{event['target']}"
        assert event["instance_identity"] == f"instance:{event['target']}"

    def test_an_unresolvable_target_writes_nothing(self, log: EventLog):
        api = _call_api(log)
        cid, _ = api.start_conversation({"topic": "why"})
        with mock.patch.object(
            api._targets, "resolve_target", return_value=None
        ):  # the resolver answers nothing
            api.advance(cid)
        assert [e for e in log.read(cid) if e["type"] == "executable/resolve"] == []

    def test_a_failed_write_is_a_warning_and_the_call_goes_on(self, tmp_path: Path):
        with EventLog(tmp_path / "ev") as log:
            with mock.patch(
                "fsm_llm.engine.kinds.call.emit", side_effect=LogWriteError("full")
            ):
                cid = _play(_call_api(log))
            assert [e for e in log.read(cid) if e["type"] == "executable/resolve"] == []
            assert [e for e in log.read(cid) if e["type"] == "stack/pop"]
