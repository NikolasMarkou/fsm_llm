"""The stack in the event log and its fold (plan 5a6a1f80 step 2, roadmap row 1.4): the push and pop
records carry what a stack restore needs, ``fold_stack`` replays them under the recovery rule
(D-004), ``turn_cut`` finds the cut of a fork.

Three layers: the fold on hand-built tapes (one test per clause of the recovery rule, so a gap, a
duplicate or a forged record is exact), the turn cut, and a real stacked conversation
(``ScriptedLLM``) whose log is folded after every state-carrying append and compared with what the
LIVE ``API`` showed at that moment (the golden view of the crash sweep of step 6: it is observed
from the engine, never computed by a second fold). Bytes, counts and sequences, never timing.
Unverified until the Windows run: the byte-level tampering helper opens a blob in binary mode.
"""

from __future__ import annotations

import copy
import threading
from typing import Any

import pytest

from fsm_llm import API, FSMError
from fsm_llm.runtime import EventLog, EventType, LogCorruptError
from fsm_llm.runtime.stores import (
    StackProjection,
    fold_session,
    fold_stack,
    turn_cut,
)
from fsm_llm.testing import ScriptedLLM
from tests.test_fsm_llm.event_log_child import chat_fsm
from tests.test_fsm_llm.event_log_child import stack_view as _view
from tests.test_fsm_llm.support import _state

_START, _END, _RECORD = (
    EventType.TURN_START,
    EventType.TURN_END,
    EventType.CONTEXT_RECORD,
)
_FOLD_TYPES = (_START, _END, _RECORD, EventType.STACK_PUSH, EventType.STACK_POP)


def _blob(state: str = "a", **context: Any) -> dict[str, Any]:
    return {
        "fsm_id": "fsm-1",
        "current_state": state,
        "context_data": context,
        "conversation_history": [],
        "conversation_summary": None,
        "working_memory": None,
        "hidden_buffers": [],
        "provenance": {},
        "internal": {},
    }


_DROP: Any = object()  # a field a test removes from the default push


class _Tape:
    """Hand-built events of one root conversation ``r1``, written through a real ``EventLog``."""

    def __init__(self, log: EventLog) -> None:
        self.log = log

    def _ref(self, state: str, **context: Any) -> str:
        return self.log.put_json(_blob(state, **context))

    def _event(self, kind: EventType, frame: int, state: str, **fields: Any) -> int:
        context = fields.pop("context", {})
        ref = self._ref(state, **context)
        return self.log.append("r1", kind, frame=frame, state_ref=ref, **fields)

    def start(self, frame: int, state: str, **context: Any) -> int:
        return self._event(_START, frame, state, context=context)

    def end(
        self, frame: int, state: str, outcome: str = "committed", **context: Any
    ) -> int:
        return self._event(_END, frame, state, outcome=outcome, context=context)

    def turn(self, frame: int, state: str, **context: Any) -> None:
        self.start(frame, state, **context)
        self.end(frame, state, **context)

    def record(self, frame: int, state: str, source: str = "start", **context: Any):
        return self._event(_RECORD, frame, state, source=source, context=context)

    def delta(self, frame: int, context: dict[str, Any]) -> int:
        ref = self.log.put_json({"context": context, "internal": {}})
        return self.log.append("r1", _RECORD, frame=frame, source="u", delta_ref=ref)

    def push(
        self, depth: int, child: str, state: str | None = "hello", **over: Any
    ) -> int:
        fields: dict[str, Any] = {
            "depth": depth,
            "child_conversation_id": child,
            "fsm_id": f"fsm_{child}",
            "definition_ref": self.log.put_json({"name": child}),
            "return_context_ref": self.log.put_json({}),
            "shared_context_keys": [],
            "preserve_history": False,
        }
        if state is not None:
            fields["state_ref"] = self._ref(state)
        fields.update(over)
        fields = {k: v for k, v in fields.items() if v is not _DROP}
        return self.log.append(
            "r1", EventType.STACK_PUSH, frame=max(depth - 2, 0), **fields
        )

    def pop(self, depth: int, state: str | None = None, **context: Any) -> int:
        fields: dict[str, Any] = {"depth": depth, "child_conversation_id": "kid"}
        if state is not None:
            fields["state_ref"] = self._ref(state, **context)
        return self.log.append("r1", EventType.STACK_POP, frame=depth - 1, **fields)

    def fold(self, until: int | None = None) -> StackProjection | None:
        return fold_stack(self.log.query("r1", until_seq=until), self.log.get_json)

    def states(self) -> list[str]:
        folded = self.fold()
        assert folded is not None
        return [folded.root.current_state] + [
            f.state.current_state for f in folded.frames
        ]


def _tape(log: EventLog) -> _Tape:
    tape = _Tape(log)
    tape.record(0, "root")
    return tape


class TestTheRecoveryRule:
    def test_both_folds_skip_an_empty_delta_reference(self, log: EventLog):
        tape = _tape(log)
        log.append("r1", _RECORD, frame=0, source="u", delta_ref="")
        folded = tape.fold()
        assert folded is not None
        assert fold_session(log.read("r1"), log.get_json) == folded.root

    def test_a_missing_pop_is_inferred_from_an_event_at_a_lower_frame(
        self, log: EventLog
    ):
        tape = _tape(log)
        tape.push(2, "kid", "k0")
        tape.push(3, "grandkid", "g0")
        tape.start(1, "k0")  # only the grandchild's pop was lost
        assert tape.fold().depth == 2  # type: ignore[union-attr]
        tape.turn(0, "root2")  # the child's pop was lost as well
        assert tape.fold().depth == 1  # type: ignore[union-attr]
        assert tape.states() == ["root2"]

    def test_a_delta_of_a_frame_no_push_covers_is_corrupt(self, log: EventLog):
        tape = _tape(log)
        tape.delta(1, {"k": 1})
        with pytest.raises(LogCorruptError, match="no stack/push"):
            tape.fold()

    def test_a_push_before_the_root_has_a_state_is_corrupt(self, log: EventLog):
        tape = _Tape(log)
        tape.push(2, "kid", "k0")
        with pytest.raises(LogCorruptError, match="lost"):
            tape.fold()

    def test_the_unresolved_tool_calls_of_every_frame_are_unknown(self, log: EventLog):
        tape = _tape(log)
        tape.push(2, "kid", "k0")
        log.append(
            "r1", EventType.TOOL_CALL, frame=1, call_id="c1", name="send", arguments={}
        )
        log.append("r1", EventType.TOOL_CALL, frame=1, call_id="c2", name="read")
        log.append("r1", EventType.TOOL_RESULT, frame=1, call_id="c2", status="ok")
        folded = tape.fold()
        assert folded is not None
        assert [(c["call_id"], c["frame"]) for c in folded.root.unknown_tool_calls] == [
            ("c1", 1)
        ]
        tape.pop(1, "root")  # the frame is gone, the call is still unresolved
        folded = tape.fold()
        assert folded is not None and len(folded.root.unknown_tool_calls) == 1

    def test_no_state_at_all_folds_to_none(self, log: EventLog):
        assert fold_stack(iter(()), log.get_json) is None
        log.append("r1", EventType.LLM_REQUEST, frame=0, source="engine")
        assert fold_stack(log.read("r1"), log.get_json) is None
        log.append("r1", _RECORD, frame=0, source="x", delta_ref=log.put_json({}))
        assert fold_stack(log.read("r1"), log.get_json) is None


def _blob_path(log: EventLog, ref: str) -> Any:
    digest = ref.removeprefix("sha256:")
    return log.root / "blobs" / digest[:2] / digest[2:]


class TestADefinitionTheLogCannotGiveBack:
    def _frame(self, log: EventLog, **over: Any) -> _Tape:
        tape = _tape(log)
        tape.push(2, "kid", "k0", **over)
        return tape

    def test_an_unrecorded_definition_is_corrupt(self, log: EventLog):
        tape = self._frame(log, definition_ref=_DROP, definition_unrecorded=True)
        with pytest.raises(LogCorruptError, match="no recorded definition"):
            tape.fold()

    def test_a_push_with_no_definition_reference_is_corrupt(self, log: EventLog):
        tape = self._frame(log, definition_ref=_DROP)
        with pytest.raises(LogCorruptError, match="no recorded definition"):
            tape.fold()

    def test_a_deleted_definition_blob_is_corrupt(self, log: EventLog):
        ref = log.put_json({"name": "gone"})
        tape = self._frame(log, definition_ref=ref)
        _blob_path(log, ref).unlink()
        with pytest.raises(LogCorruptError):
            tape.fold()

    def test_a_tampered_definition_blob_is_corrupt(self, log: EventLog):
        ref = log.put_json({"name": "forged"})
        tape = self._frame(log, definition_ref=ref)
        path = _blob_path(log, ref)
        path.write_bytes(path.read_bytes().replace(b"forged", b"FORGED"))
        with pytest.raises(LogCorruptError):
            tape.fold()

    def test_a_definition_that_is_not_an_object_is_corrupt(self, log: EventLog):
        tape = self._frame(log, definition_ref=log.put_json(["states"]))
        with pytest.raises(LogCorruptError, match="not a JSON object"):
            tape.fold()

    def test_a_return_context_that_is_not_an_object_is_corrupt(self, log: EventLog):
        tape = self._frame(log, return_context_ref=log.put_json([1]))
        with pytest.raises(LogCorruptError, match="malformed"):
            tape.fold()


class TestTheTurnCut:
    def _tape(self, log: EventLog) -> _Tape:
        tape = _tape(log)  # seq 1: start record
        tape.turn(0, "t1")  # 2, 3
        tape.push(2, "kid", "k0")  # 4
        tape.turn(1, "k1")  # 5, 6
        tape.start(1, "k2")  # 7
        tape.end(1, "liar", outcome="rolled_back")  # 8: a rolled-back turn counts
        tape.pop(1, "root")  # 9
        tape.start(0, "t3")  # 10: open
        return tape

    def _cut(self, tape: _Tape, at_turn: Any) -> int:
        return turn_cut(tape.log.read("r1"), at_turn)


# --------------------------------------------------------------
# A real stacked conversation
# --------------------------------------------------------------

_ROOT: dict[str, Any] = chat_fsm()
_KID: dict[str, Any] = {
    "name": "Kid",
    "description": "A child that says hello and bye",
    "initial_state": "hello",
    "states": {
        "hello": _state(
            "hello",
            response_instructions="Kid hello",
            transitions=[{"target_state": "bye", "description": "go"}],
        ),
        "bye": _state("bye", response_instructions="Kid bye"),
    },
}


def _llm() -> ScriptedLLM:
    return ScriptedLLM(
        [],
        extraction_data={"name": "Ann"},
        responses={"chat": "root reply", "hello": "kid hello", "bye": "kid bye"},
    )


def _folded_view(
    folded: StackProjection,
) -> tuple[int, list[tuple[str, dict[str, Any]]]]:
    states = [folded.root, *(f.state for f in folded.frames)]
    return folded.depth, [(s.current_state, s.context_data) for s in states]


class _Watched(EventLog):
    """A log that notes what the live API shows right after each state-carrying append."""

    api: API | None = None
    seen: list[tuple[int, tuple[int, list[tuple[str, dict[str, Any]]]]]]

    def __init__(self, root: Any) -> None:
        super().__init__(root)
        self.seen = []

    def append(self, conversation_id: str, type: Any, **kw: Any) -> int:  # type: ignore[override]
        seq = super().append(conversation_id, type, **kw)
        if self.api is not None and EventType.from_string(type) in _FOLD_TYPES:
            self.seen.append((seq, _view(self.api, conversation_id)))
        return seq


def _scenario(api: API, push_options: dict[str, Any] | None = None) -> str:
    """Start, a root turn, a push (with options), a child turn and delta, a pop with a merge,
    a root turn, a second push left open."""
    cid, _ = api.start_conversation()
    assert api.converse("Ann", cid) == "root reply"
    api.push_fsm(
        cid,
        copy.deepcopy(_KID),
        context_to_pass={"topic": "x"},
        **(push_options or {}),
    )
    assert api.converse("hi", cid) == "kid bye"
    api.update_context(cid, {"note": "n"})
    api.pop_fsm(cid, context_to_return={"result": 1})
    assert api.converse("again", cid) == "root reply"
    api.push_fsm(cid, copy.deepcopy(_KID))
    return cid


def _of(log: EventLog, cid: str, *types: EventType) -> list[dict[str, Any]]:
    return [e for e in log.read(cid) if EventType(e["type"]) in types]


class TestTheLiveStackRecords:
    def test_the_push_carries_what_a_restore_needs(self, log: EventLog):
        api = API(copy.deepcopy(_ROOT), llm_interface=_llm(), event_log=log)
        cid = _scenario(
            api,
            {
                "return_context": {"answer": 42, "password": "hunter2"},
                "shared_context_keys": ["name"],
                "preserve_history": True,
            },
        )
        first, second = _of(log, cid, EventType.STACK_PUSH)
        state = log.get_json(first["state_ref"])
        assert (
            state["current_state"] == "hello" and state["context_data"]["topic"] == "x"
        )
        assert first["shared_context_keys"] == ["name"]
        assert first["preserve_history"] is True
        returned = log.get_json(first["return_context_ref"])
        assert returned["answer"] == 42 and "hunter2" not in str(returned)
        assert second["shared_context_keys"] == [] and not second["preserve_history"]
        assert log.get_json(second["return_context_ref"]) == {}
        assert log.get_json(second["definition_ref"])["name"] == "Kid"


class TestAPopOfAFrameAnotherPopAlreadyTookDown:
    """Two pops of one child frame: the loser writes no second `stack/pop` (plan 0bcc06f1)."""

    def _api(self, log: EventLog) -> tuple[API, str]:
        api = API(copy.deepcopy(_ROOT), llm_interface=_llm(), event_log=log)
        cid, _ = api.start_conversation()
        api.converse("Ann", cid)
        api.push_fsm(cid, copy.deepcopy(_KID))
        return api, cid

    def test_the_loser_of_a_concurrent_pop_raises_and_logs_no_second_pop(
        self, log: EventLog
    ):
        api, cid = self._api(log)
        real = api.fsm_manager.end_conversation
        arrived = threading.Barrier(2, timeout=10)
        t1_done = threading.Event()

        def end(frame_id: str, *args: Any, **kwargs: Any) -> Any:
            name = threading.current_thread().name
            arrived.wait()  # both pops hold the same frame snapshot and have merged
            if name == "T2":
                assert t1_done.wait(10)  # T2 ends the child only after T1 finished
            try:
                return real(frame_id, *args, **kwargs)
            finally:
                if name == "T1":
                    t1_done.set()

        api.fsm_manager.end_conversation = end  # type: ignore[method-assign]
        outcomes: dict[str, BaseException | None] = {}

        def pop(name: str) -> None:
            try:
                api.pop_fsm(cid, context_to_return={name: 1})
                outcomes[name] = None
            except BaseException as error:
                outcomes[name] = error

        threads = [
            threading.Thread(target=pop, args=(n,), name=n) for n in ("T1", "T2")
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(20)
        assert outcomes["T1"] is None
        assert isinstance(outcomes["T2"], FSMError)
        assert len(_of(log, cid, EventType.STACK_POP)) == 1
        assert api.get_stack_depth(cid) == 1
        assert fold_stack(log.read(cid), log.get_json).depth == 1  # type: ignore[union-attr]

    def test_a_sequential_pop_of_a_gone_frame_raises_and_logs_nothing(
        self, log: EventLog
    ):
        api, cid = self._api(log)
        api.pop_fsm(cid, context_to_return={"result": 1})
        with pytest.raises(FSMError):
            api.pop_fsm(cid)
        assert len(_of(log, cid, EventType.STACK_POP)) == 1
        assert api.get_stack_depth(cid) == 1


async def _ascenario(api: API) -> str:
    """The async twin of ``_scenario`` (same calls, the push and the turns awaited)."""
    cid, _ = await api.astart_conversation()
    assert await api.aconverse("Ann", cid) == "root reply"
    await api.apush_fsm(cid, copy.deepcopy(_KID), context_to_pass={"topic": "x"})
    assert await api.aconverse("hi", cid) == "kid bye"
    api.update_context(cid, {"note": "n"})
    api.pop_fsm(cid, context_to_return={"result": 1})
    assert await api.aconverse("again", cid) == "root reply"
    await api.apush_fsm(cid, copy.deepcopy(_KID))
    return cid


def _shape(log: EventLog, cid: str) -> list[tuple[Any, ...]]:
    """What a log says without the bytes that differ between two runs (ids, timestamps)."""
    return [
        (e["type"], e["frame"], e.get("depth"), e.get("source")) for e in log.read(cid)
    ]


class TestAnAsyncPush:
    """Plan 77e5fef9 step 6 (D-008): in async mode ``stack/push`` is one job queued behind the
    tree's lane jobs and an inline write of the tree waits for it. After a drain the log holds
    what the sync run holds, in the same order, and it folds to the stack the API had. Every row
    asserts the log AFTER ``release``/``close`` (the drains) and the NEXT call of the caller."""
