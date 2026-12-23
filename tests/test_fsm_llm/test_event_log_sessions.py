"""The fold of the event log into a ``SessionProjection``, on hand-built logs, so a future
event type, the order of deltas, an unresolved tool call and a damaged blob are exact. Bytes,
counts and sequences, never timing.
"""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm.runtime import EventLog, EventType, LogCorruptError
from fsm_llm.runtime.stores import SessionProjection
from tests.test_fsm_llm.event_log_support import fold_root
from tests.test_fsm_llm.support import _state

_CHAT: dict[str, Any] = {
    "name": "Sessions",
    "description": "Two speaking states",
    "initial_state": "intake",
    "states": {
        "intake": _state(
            "intake",
            required_context_keys=["name"],
            response_instructions="Greet",
            transitions=[
                {
                    "target_state": "talk",
                    "description": "named",
                    "conditions": [
                        {
                            "description": "name known",
                            "requires_context_keys": ["name"],
                            "logic": {"!=": [{"var": "name"}, None]},
                        }
                    ],
                }
            ],
        ),
        "talk": _state(
            "talk",
            response_instructions="Talk",
            transitions=[
                {
                    "target_state": "end",
                    "description": "never taken here",
                    "conditions": [{"description": "never", "logic": {"==": [1, 2]}}],
                }
            ],
        ),
        "end": _state("end"),
    },
}


def _blob(**over: Any) -> dict[str, Any]:
    blob: dict[str, Any] = {
        "fsm_id": "fsm-1",
        "current_state": "a",
        "context_data": {},
        "conversation_history": [],
        "conversation_summary": None,
        "working_memory": None,
        "hidden_buffers": [],
        "provenance": {},
        "internal": {},
    }
    blob.update(over)
    return blob


class _Script:
    """Append hand-built events of one root conversation ``c1``."""

    def __init__(self, log: EventLog) -> None:
        self.log = log

    def state(
        self, kind: EventType, frame: int = 0, outcome: str | None = None, **over: Any
    ) -> int:
        fields: dict[str, Any] = {"state_ref": self.log.put_json(_blob(**over))}
        if outcome:
            fields["outcome"] = outcome
        return self.log.append("c1", kind, frame=frame, **fields)

    def delta(
        self, context: dict[str, Any], internal: dict[str, Any] | None = None
    ) -> int:
        ref = self.log.put_json({"context": context, "internal": internal or {}})
        return self.log.append(
            "c1",
            EventType.CONTEXT_RECORD,
            source="update_context",
            keys=sorted(context),
            delta_ref=ref,
        )

    def fold(self) -> SessionProjection | None:
        return fold_root(self.log.read("c1"), self.log.get_json)


_START, _END, _RECORD = (
    EventType.TURN_START,
    EventType.TURN_END,
    EventType.CONTEXT_RECORD,
)


# --------------------------------------------------------------
# The fold on hand-built logs
# --------------------------------------------------------------


class TestTheFold:
    def test_an_empty_log_and_a_log_without_state_fold_to_nothing(
        self, log: EventLog
    ) -> None:
        assert _Script(log).fold() is None
        log.append("c1", EventType.TOOL_RESULT, call_id="x", status="ok")
        assert _Script(log).fold() is None

    def test_an_unknown_future_event_is_skipped(self, log: EventLog) -> None:
        script = _Script(log)
        script.state(_START, current_state="a")
        events = [
            *log.read("c1"),
            {
                "v": 1,
                "seq": 2,
                "ts": "t",
                "conversation_id": "c1",
                "frame": 0,
                "type": "future/kind",
                "state_ref": "sha256:" + "0" * 64,
            },
        ]
        projection = fold_root(iter(events), log.get_json)
        assert projection is not None and (
            projection.current_state,
            projection.last_seq,
        ) == ("a", 2)

    def test_deltas_apply_in_order_and_none_is_a_value_as_in_the_write(
        self, log: EventLog
    ) -> None:
        script = _Script(log)
        script.state(
            _START,
            context_data={"keep": 1, "drop": 2},
            internal={"_completion_messages": ["x"]},
        )
        script.delta(
            {"new": 3, "drop": None}, {"_completion_messages": ["y"], "other": None}
        )
        script.delta({"new": 4})
        projection = script.fold()
        assert projection is not None
        # API.update_context keeps a key written as None (FSMContext.update), so the fold does
        assert projection.context_data == {"keep": 1, "drop": None, "new": 4}
        assert projection.completion_context == {
            "_completion_messages": ["y"],
            "other": None,
        }

    def test_unresolved_tool_calls_of_any_frame_become_unknown(
        self, log: EventLog
    ) -> None:
        script = _Script(log)
        script.state(_START, current_state="a")
        log.append("c1", EventType.TOOL_CALL, call_id="t1", name="send", arguments={})
        log.append(
            "c1", EventType.TOOL_CALL, frame=1, call_id="t2", name="pay", arguments={}
        )
        log.append("c1", EventType.TOOL_RESULT, call_id="t1", status="ok")
        projection = script.fold()
        assert projection is not None
        assert [
            (c["call_id"], c["status"], c["frame"])
            for c in projection.unknown_tool_calls
        ] == [("t2", "unknown", 1)]

    def test_a_blob_that_is_not_an_object_and_a_missing_blob_are_corrupt(
        self, log: EventLog
    ) -> None:
        log.append("c1", _START, state_ref=log.put_json(["x"]))
        with pytest.raises(LogCorruptError, match="not a JSON object"):
            _Script(log).fold()
        other = EventLog(log.root.parent / "other")
        try:
            other.append("c1", _START, state_ref="sha256:" + "a" * 64)
            with pytest.raises(LogCorruptError):
                fold_root(other.read("c1"), other.get_json)
        finally:
            other.close()

    def test_a_delta_blob_that_is_not_an_object_is_corrupt(self, log: EventLog) -> None:
        script = _Script(log)
        script.state(_START)
        log.append(
            "c1", _RECORD, source="update_context", keys=[], delta_ref=log.put_json([1])
        )
        with pytest.raises(LogCorruptError, match="delta"):
            script.fold()

    def test_a_torn_tail_changes_nothing_and_a_corrupt_middle_line_raises(
        self, log: EventLog
    ) -> None:
        script = _Script(log)
        script.state(_START, current_state="a")
        script.state(_END, outcome="committed", current_state="b")
        path = log.root / "logs" / "c1.jsonl"
        good = path.read_bytes()
        log.release("c1")
        with open(path, "ab") as handle:
            handle.write(b'{"v":1,"seq":3,"ts":"t","conversation_id":"c1","fra')
        projection = _Script(log).fold()
        assert projection is not None and projection.current_state == "b"
        first, rest = good.split(b"\n", 1)
        path.write_bytes(first + b"\n" + b"not json\n" + rest)
        with pytest.raises(LogCorruptError):
            _Script(log).fold()
