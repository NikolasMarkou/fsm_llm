"""Detach, the run event pair and the resumable run (One Graph plan 9ee64bbc, step 7; D-024).

``API.detach`` lets go of a conversation without ending it: no END handler, nothing written (no
``stack/pop``, no ``turn/end``), the writer released, so another ``EventLog`` on the directory (or
another process) takes the lock and ``API.resume`` folds the same stack the live API showed. A
RESUMABLE FSM-body run (``FsmBodyExecutable.arun`` with an event log in its context) writes
``run/start`` after its start and is HELD from then on: a suspension on a log that stores values
is ``running`` with its handle and the conversation is detached; every other way out writes
``run/end`` and ends it. Every row runs the real core with scripted doubles (no network, no model).
"""

from __future__ import annotations

import asyncio
import copy
import threading
from pathlib import Path
from typing import Any

import pytest

from fsm_llm import API, HandlerTiming, create_handler
from fsm_llm.core.codes import MessageSource, Reason, Status, message_source
from fsm_llm.core.definitions import FSMError, LLMResponseError
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.executables import ExecutableRegistry, FsmBodyExecutable
from fsm_llm.runtime import EventLog, LogWriteError
from fsm_llm.runtime.checkpoint import run_marks
from fsm_llm.runtime.events import EventType
from fsm_llm.runtime.privacy import SHAPE_FIELDS
from fsm_llm.runtime.stores import fold_stack, jsonl
from fsm_llm.testing import ScriptedLLM
from tests.test_fsm_llm import event_log_child as child
from tests.test_fsm_llm.test_executable_adapters import (
    _doc,
    _fsm,
    _long_fsm,
    _needs_user,
)

_ENVELOPE = {"v", "seq", "ts", "conversation_id", "frame", "type", "lvl"}
_BOUND = 20  # seconds: a wait that would hang fails instead


# ---- fixtures ---------------------------------------------------------------------------------


def _executable(fsm: dict[str, Any] | None = None, **kw: Any) -> FsmBodyExecutable:
    """The ``_needs_user`` body by default: it leaves ``ask`` only when a ``name`` was given."""
    kw.setdefault("outputs", ())
    exe = ExecutableRegistry().add_document(
        _doc(fsm=fsm if fsm is not None else _needs_user(), **kw)
    )
    assert isinstance(exe, FsmBodyExecutable)
    return exe


def _stalls(**kw: Any) -> ScriptedLLM:
    """A model that never extracts the name: the body stands still."""
    return ScriptedLLM(extraction_data={}, default_response="r", **kw)


def _context(log: Any, llm: Any = None, **kw: Any) -> RunContext:
    return RunContext(
        llm_interface=llm if llm is not None else _stalls(), event_log=log, **kw
    )


def _run_events(log: EventLog, handle: str) -> list[dict[str, Any]]:
    return [e for e in log.read(handle) if e["type"].startswith("run/")]


def _fields(event: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in event.items() if k not in _ENVELOPE}


class _EndCounter:
    """An END_CONVERSATION handler that counts the conversations it saw end."""

    def __init__(self) -> None:
        self.ended: list[Any] = []

    def register(self, api: API) -> None:
        api.register_handler(
            create_handler("end-counter")
            .at(HandlerTiming.END_CONVERSATION)
            .do(lambda context: self.ended.append(1) or {})
        )


# ---- API.detach -------------------------------------------------------------------------------


class TestDetach:
    def test_a_depth_two_detach_writes_nothing_runs_no_end_handler_and_resumes_the_same_stack(
        self, tmp_path: Path
    ) -> None:
        """Red on the parent (no ``API.detach``). The golden view is the LIVE api's: the depth
        and, per frame, the state and the public data; a new ``EventLog`` on the directory takes
        the lock at once and ``API.resume`` gives back exactly that. Kills: a detach that ends the
        conversation (the END handler runs, the ended cache answers), a detach that writes a
        ``stack/pop``, a detach that keeps the writer (``LogLockedError`` on the other log)."""
        log = EventLog(tmp_path)
        api = API.from_definition(
            child.chat_fsm(),
            llm_interface=ScriptedLLM(default_response="Root reply"),
            event_log=log,
        )
        counter = _EndCounter()
        counter.register(api)
        cid, _ = api.start_conversation()
        api.converse("Ann", cid)
        api.push_fsm(cid, child.chat_fsm(), **child.PUSH_OPTIONS)
        golden = child.stack_view(api, cid)
        assert golden[0] == 2
        before = list(log.read(cid))

        api.detach(cid)

        assert (
            list(log.read(cid)) == before
        )  # nothing written: no stack/pop, no turn/end
        assert counter.ended == []  # no END handler
        assert api.list_active_conversations() == []
        assert not log.has_writer(cid)  # the writer is released
        assert api.has_conversation_ended(cid) is False  # not ended, only not here
        with pytest.raises(ValueError, match="Unknown conversation"):
            api.get_data(cid)
        with EventLog(tmp_path) as other:
            again = API.from_definition(
                child.chat_fsm(),
                llm_interface=ScriptedLLM(default_response="Root reply"),
                event_log=other,
            )
            again.resume(cid)
            assert json_view(child.stack_view(again, cid)) == json_view(golden)
            again.close()
        api.close()
        assert counter.ended == []

    def test_detach_needs_a_log_that_stores_values_and_changes_nothing_when_refused(
        self, tmp_path: Path
    ) -> None:
        """With no log nothing could continue the conversation: detach is refused and the
        conversation stays live (end it instead). A ``shape`` log holds no state either."""
        for log in (None, EventLog(tmp_path / "shape", privacy="shape")):
            api = API.from_definition(
                child.chat_fsm(),
                llm_interface=ScriptedLLM(default_response="r"),
                event_log=log,
            )
            cid, _ = api.start_conversation()
            with pytest.raises(FSMError, match="stores values"):
                api.detach(cid)
            assert api.get_current_state(cid) == "chat"
            api.close()

    def test_an_unknown_or_ended_id_is_refused(self, tmp_path: Path) -> None:
        api = API.from_definition(
            child.chat_fsm(),
            llm_interface=ScriptedLLM(default_response="r"),
            event_log=EventLog(tmp_path),
        )
        with pytest.raises(FSMError, match="not found"):
            api.detach("no-such-id")
        cid, _ = api.start_conversation()
        api.end_conversation(cid)
        with pytest.raises(FSMError, match="not found"):
            api.detach(cid)
        api.close()

    def test_a_turn_in_flight_refuses_at_once_and_a_detach_after_it_works(
        self, tmp_path: Path
    ) -> None:
        """Red on the parent (no ``API.detach``). Kills: a detach that checks a turn and drops the
        records in two steps, or that ends a conversation a turn holds."""
        log = EventLog(tmp_path)
        api = API.from_definition(
            child.chat_fsm(),
            llm_interface=ScriptedLLM(default_response="Root reply"),
            event_log=log,
        )
        cid, _ = api.start_conversation()
        stream = api.converse_stream("Ann", cid)
        next(stream)  # the turn is claimed and suspended mid-stream
        with pytest.raises(FSMError, match="cannot be detached now"):
            api.detach(cid)
        assert cid in api.list_active_conversations()
        list(stream)  # the turn ends
        api.detach(cid)
        assert api.list_active_conversations() == [] and not log.has_writer(cid)
        api.close()

    def test_a_gate_held_by_another_thread_refuses_at_once(
        self, tmp_path: Path
    ) -> None:
        """A frame's gate held by another owner (a reader on another thread) refuses the detach
        at once: the manager takes every gate without waiting, in the same hold as the drop.
        Kills: a detach that checks for a turn and then drops the records in two steps."""
        api = API.from_definition(
            child.chat_fsm(),
            llm_interface=ScriptedLLM(default_response="r"),
            event_log=EventLog(tmp_path),
        )
        cid, _ = api.start_conversation()
        gate = api.fsm_manager._conversation_locks[cid]
        held, release = threading.Event(), threading.Event()

        def holder() -> None:
            with gate:
                held.set()
                release.wait(_BOUND)

        thread = threading.Thread(target=holder, daemon=True)
        thread.start()
        try:
            assert held.wait(_BOUND)
            with pytest.raises(FSMError, match="cannot be detached now"):
                api.detach(cid)
            assert cid in api.list_active_conversations()
        finally:
            release.set()
            thread.join(_BOUND)
        assert not thread.is_alive()
        api.detach(cid)
        assert api.list_active_conversations() == []
        api.close()

    def test_a_settle_in_progress_refuses_and_the_mark_is_given_back(
        self, tmp_path: Path
    ) -> None:
        api = API.from_definition(
            child.chat_fsm(),
            llm_interface=ScriptedLLM(default_response="r"),
            event_log=EventLog(tmp_path),
        )
        cid, _ = api.start_conversation()
        api._call_marks.settling.add(
            cid
        )  # a settle of another turn entry holds the root
        with pytest.raises(FSMError, match="being settled"):
            api.detach(cid)
        assert cid in api._call_marks.settling  # the other driver's mark is untouched
        api._call_marks.settling.discard(cid)
        api.detach(cid)
        assert cid not in api._call_marks.settling  # the detach gave its own mark back
        api.close()


def json_view(view: Any) -> Any:
    """A stack view as JSON-able lists (a resumed frame gives the same values)."""
    depth, frames = view
    return [depth, [[state, dict(data)] for state, data in frames]]


# ---- the run pair -----------------------------------------------------------------------------


class TestTheRunPair:
    def test_a_resumable_run_writes_run_start_after_its_start_and_run_end_last(
        self, tmp_path: Path
    ) -> None:
        """Red on the parent (no producer). ``run/start`` follows the start record (frame 0,
        the instantiation record as a blob), ``run/end`` is the last event."""
        log = EventLog(tmp_path)
        exe = _executable(fsm=_fsm(), outputs=("result",))
        llm = ScriptedLLM(extraction_data={"result": "42"}, default_response="r")
        result = exe.run({"topic": "t"}, context=_context(log, llm))
        assert result.status is Status.OK and result.handle is not None
        events = list(log.read(result.handle))
        types = [e["type"] for e in events]
        assert types[:4] == [
            "llm/request",
            "llm/response",
            "context/record",
            "run/start",
        ]
        assert types[-1] == "run/end" and types.count("run/end") == 1
        start, end = run_marks(events)
        assert start is not None and end is not None
        assert start["frame"] == end["frame"] == 0
        ref = start.pop("record_ref")
        assert log.get_json(ref) == {"options": {}, "variables": {}}
        assert _fields(start) == {
            "handle": result.handle,
            "target": "demo",
            "template_identity": exe.template_identity,
            "instance_identity": result.identity.instance_identity,
            "source": "user",
            "parent": None,
        }
        assert _fields(end) == {
            "handle": result.handle,
            "target": "demo",
            "status": "ok",
            "reason": None,
            "template_identity": exe.template_identity,
            "instance_identity": result.identity.instance_identity,
        }

    def test_the_source_is_run_under_a_parent_and_user_otherwise(
        self, tmp_path: Path
    ) -> None:
        """A record only, and never read from the message-source scope (its one reader is the
        turn writer, D-012 of plan 3f4530d3): a run under a simulator scope still says ``user``."""
        exe = _executable(fsm=_fsm(), outputs=("result",))
        llm = ScriptedLLM(extraction_data={"result": "42"}, default_response="r")
        log = EventLog(tmp_path)
        under = exe.run({"topic": "t"}, context=_context(log, llm, parent="step-1"))
        with message_source(MessageSource.SIMULATOR):
            simulated = exe.run({"topic": "t"}, context=_context(log, llm))
        sources = [
            (run_marks(log.read(r.handle or ""))[0] or {}).get(key)
            for r in (under, simulated)
            for key in ("source", "parent")
        ]
        assert sources == ["run", "step-1", "user", None]

    @pytest.mark.parametrize(
        ("case", "expected"),
        [
            ("budget", ("aborted", "budget_spent")),
            ("cancel", ("aborted", "cancelled")),
            ("provider", ("failed", "provider_error")),
            ("missing", ("failed", "return_keys_missing")),
            ("shape", ("aborted", "needs_user_input")),
        ],
    )
    def test_every_way_a_held_run_ends_writes_its_run_end(
        self, case: str, expected: tuple[str, str], tmp_path: Path
    ) -> None:
        """Kills: ``run/end`` written for the ``ok`` run only, or not at all. A suspension on a
        ``shape`` log is ended (``aborted``), never detached: such a log holds no state."""
        log = EventLog(tmp_path, privacy="shape" if case == "shape" else "values")
        setup = None
        if case == "budget":
            exe, llm, kw = _executable(fsm=_long_fsm()), _stalls(), {"max_steps": 1}
        elif case == "cancel":
            exe, llm, kw = _executable(fsm=_long_fsm()), _stalls(), {}
            context_box: list[RunContext] = []

            def setup(api: Any) -> Any:
                return lambda cid, step: context_box[0].cancel.cancel()

        elif case == "provider":

            class _Down(ScriptedLLM):
                def generate_response(self, request: Any) -> Any:
                    if self.calls("generate_response"):
                        raise LLMResponseError("down")
                    return super().generate_response(request)

            exe, llm, kw = _executable(fsm=_long_fsm()), _Down(default_response="r"), {}
        elif case == "missing":
            exe = _executable(fsm=_long_fsm(), outputs=("never",))
            llm, kw = _stalls(), {}
        else:
            exe, llm, kw = _executable(), _stalls(), {}
        context = _context(log, llm, **kw)
        if case == "cancel":
            context_box.append(context)
        result = exe.instantiate().run(
            {"topic": "t"}, context=context, setup=setup, resumable=True
        )
        assert (result.status.value, result.reason.value) == expected
        (handle,) = log.conversation_ids()
        start, end = run_marks(log.read(handle))
        assert start is not None and end is not None
        assert (end["status"], end["reason"]) == expected
        if case == "shape":
            assert result.handle is None and not log.has_writer(handle)
            for event in (start, end):
                assert set(event) <= SHAPE_FIELDS[EventType(event["type"])] | _ENVELOPE
                assert "record_ref" not in event

    def test_a_suspended_run_is_running_and_detached(self, tmp_path: Path) -> None:
        """Red on the parent (``aborted/needs_user_input``, no handle, the conversation ended).
        Kills: a suspension ended in ``finally``, a ``run/end`` written for it, the writer kept,
        an END handler run, a handle missing."""
        log = EventLog(tmp_path)
        counter = _EndCounter()

        def setup(api: Any) -> None:
            counter.register(api)

        result = (
            _executable()
            .instantiate()
            .run({"topic": "t"}, context=_context(log), setup=setup, resumable=True)
        )
        assert (result.status, result.reason) == (
            Status.RUNNING,
            Reason.NEEDS_USER_INPUT,
        )
        assert result.detail == {"kind": "fsm", "suspended": True, "steps_done": 3}
        assert result.answer is None and result.outputs == {}
        assert result.handle is not None and log.conversation_ids() == [result.handle]
        start, end = run_marks(log.read(result.handle))
        assert start is not None and end is None  # the run is open in its log
        assert counter.ended == []
        assert not log.has_writer(result.handle)
        projection = fold_stack(log.read(result.handle), log.get_json)
        assert projection is not None and projection.root.current_state == "ask"
        assert projection.root.context_data["topic"] == "t"

    def test_log_off_the_suspension_is_ended_as_before(self, tmp_path: Path) -> None:
        """D-004 unchanged: with no log a suspension cannot outlive the run."""
        result = _executable().run(
            {"topic": "t"}, context=RunContext(llm_interface=_stalls())
        )
        assert (result.status, result.reason, result.handle) == (
            Status.ABORTED,
            Reason.NEEDS_USER_INPUT,
            None,
        )

    def test_a_run_that_is_not_resumable_writes_no_pair(self, tmp_path: Path) -> None:
        """An agent's run (``FsmInstance.arun`` with the default ``resumable=False``) owns no
        continuation: no pair, and a suspension is ended even with a log."""
        log = EventLog(tmp_path)
        result = _executable().instantiate().run({"topic": "t"}, context=_context(log))
        assert (result.status, result.reason) == (
            Status.ABORTED,
            Reason.NEEDS_USER_INPUT,
        )
        (handle,) = log.conversation_ids()
        assert _run_events(log, handle) == []

    def test_resumable_needs_an_event_log_and_is_refused_before_anything(self) -> None:
        llm = _stalls()
        with pytest.raises(ValueError, match="event log"):
            _executable().instantiate().run(
                {"topic": "t"}, context=RunContext(llm_interface=llm), resumable=True
            )
        assert llm.call_history == []

    def test_a_run_start_that_cannot_be_written_fails_the_run_before_its_first_step(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A run whose ``run/start`` is not on disk is no run: the write error propagates
        before the first step and the conversation is ended (no ``run/end``: never held)."""
        log = EventLog(tmp_path)
        llm = _stalls()
        real = jsonl._write

        def refuse_run_start(fd: int, data: Any) -> int:
            if b'"type":"run/start"' in bytes(data):
                raise OSError("disk full")
            return real(fd, data)

        monkeypatch.setattr(jsonl, "_write", refuse_run_start)
        with pytest.raises(LogWriteError):
            _executable().run({"topic": "t"}, context=_context(log, llm))
        assert len(llm.calls("generate_response")) == 1  # the greeting, no step
        (handle,) = log.conversation_ids()
        assert _run_events(log, handle) == [] and not log.has_writer(handle)

    async def test_a_task_cancel_of_a_held_run_ends_it_with_aborted_cancelled(
        self, tmp_path: Path
    ) -> None:
        """An ``asyncio`` cancel is never swallowed: the turn rolls back, the conversation is
        ended (not detached) and its ``run/end`` says ``aborted/cancelled``."""
        log = EventLog(tmp_path)
        entered = asyncio.Event()

        class _Parked(ScriptedLLM):
            async def aextract_bulk_data(self, request: Any) -> Any:
                entered.set()
                await asyncio.Event().wait()

        run = asyncio.ensure_future(
            _executable().arun(
                {"topic": "t"},
                context=_context(
                    log, _Parked(extraction_data={}, default_response="r")
                ),
            )
        )
        await asyncio.wait_for(entered.wait(), 10)
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run
        (handle,) = log.conversation_ids()
        start, end = run_marks(log.read(handle))
        assert start is not None and end is not None
        assert (end["status"], end["reason"]) == ("aborted", "cancelled")
        assert not log.has_writer(handle)

    def test_an_error_in_flight_writes_failed_and_propagates(
        self, tmp_path: Path
    ) -> None:
        log = EventLog(tmp_path)

        class _Broken(ScriptedLLM):
            def generate_response(self, request: Any) -> Any:
                if self.calls("generate_response"):
                    raise RuntimeError("a bug of the host's interface")
                return super().generate_response(request)

        with pytest.raises(FSMError):
            _executable(fsm=_long_fsm()).run(
                {"topic": "t"}, context=_context(log, _Broken(default_response="r"))
            )
        (handle,) = log.conversation_ids()
        _, end = run_marks(log.read(handle))
        assert end is not None and (end["status"], end["reason"]) == ("failed", None)


def test_the_solve_document_is_never_resumable() -> None:
    """``reasoning.solve`` owns no continuation (D-004): its run passes no ``resumable`` and its
    instance refuses one like its other seams."""
    from fsm_llm.reasoning.executables import builtin_executables

    solve = builtin_executables()[-1]
    with pytest.raises(TypeError, match="never resumable"):
        solve.instantiate().run({"problem": "p"}, resumable=True)


def test_the_copy_of_the_record_is_what_the_log_holds(tmp_path: Path) -> None:
    """The record is read when ``run/start`` is built (a deep copy): a later change of the
    instance's record does not reach the blob."""
    exe = _executable(fsm=_fsm(), outputs=("result",))
    instance = exe.instantiate()
    record = copy.deepcopy(dict(instance.record))
    log = EventLog(tmp_path)
    llm = ScriptedLLM(extraction_data={"result": "42"}, default_response="r")
    result = instance.run({"topic": "t"}, context=_context(log, llm), resumable=True)
    start, _ = run_marks(log.read(result.handle or ""))
    assert start is not None and log.get_json(start["record_ref"]) == record
