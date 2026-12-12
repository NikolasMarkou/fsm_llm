"""Detach, the run event pair, the resumable run and ``Executable.resume`` (One Graph plan
9ee64bbc, step 7; D-024, D-026).

``API.detach`` lets go of a conversation without ending it: no END handler, nothing written (no
``stack/pop``, no ``turn/end``), the writer released, so another ``EventLog`` on the directory (or
another process) takes the lock and ``API.resume`` folds the same stack the live API showed. A
RESUMABLE FSM-body run (``FsmBodyExecutable.arun`` with an event log in its context) writes
``run/start`` after its start and is HELD from then on: a suspension on a log that stores values
is ``running`` with its handle and the conversation is detached; every other way out writes
``run/end`` and ends it. ``Executable.resume`` takes an open run back from its log (another
``EventLog`` object, another process) and drives it to its next suspension or its end; the kinds
that hold no continuation refuse it. Every row runs the real core with scripted doubles (no
network, no model).
"""

from __future__ import annotations

import asyncio
import copy
import json
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from fsm_llm import API, HandlerTiming, create_handler
from fsm_llm.core.codes import MessageSource, Reason, Status, message_source
from fsm_llm.core.definitions import FSMError, LLMResponseError, PromptTooLargeError
from fsm_llm.core.definitions.executable import (
    ExecutableError,
)
from fsm_llm.core.results import RunResult
from fsm_llm.core.verify.executable import read_envelope as parse_executable
from fsm_llm.engine.api.events import close_run
from fsm_llm.engine.context import CancelToken, RunBudget, RunContext
from fsm_llm.engine.executables import (
    Executable,
    ExecutableRegistry,
    FsmBodyExecutable,
)
from fsm_llm.engine.executables import run_outcome as run_outcome_module
from fsm_llm.runtime import EventLog, LogWriteError, canonical_json
from fsm_llm.runtime.checkpoint import run_marks
from fsm_llm.runtime.events import EventType
from fsm_llm.runtime.privacy import SHAPE_FIELDS
from fsm_llm.runtime.stores import fold_stack, jsonl
from fsm_llm.testing import ScriptedLLM
from tests.conftest import current_timing_factor
from tests.test_fsm_llm import event_log_child as child
from tests.test_fsm_llm.event_log_support import REPO, child_env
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
        under = exe.instantiate().run(
            {"topic": "t"}, context=_context(log, llm, parent="step-1"), resumable=True
        )
        with message_source(MessageSource.SIMULATOR):
            simulated = exe.run({"topic": "t"}, context=_context(log, llm))
        sources = [
            (run_marks(log.read(r.handle or ""))[0] or {}).get(key)
            for r in (under, simulated)
            for key in ("source", "parent")
        ]
        assert sources == ["run", "step-1", "user", None]

    def test_a_child_run_keeps_no_continuation(self, tmp_path: Path) -> None:
        """Review R9 (D-042). A run whose context names a parent (a workflow ``ExecutableStep``
        derives its context from the parent's) has no caller that could resume it: its suspension
        is ended, no ``run/start`` is written and no open run is left in the log. Kills: a child
        that is resumable (a zombie run that a later ``Runner.load`` would index and wake)."""
        log = EventLog(tmp_path)
        result = _executable().run(
            {"topic": "t"}, context=_context(log, _stalls(), parent="step-1")
        )
        assert (result.status, result.reason, result.handle) == (
            Status.ABORTED,
            Reason.NEEDS_USER_INPUT,
            None,
        )
        (handle,) = log.conversation_ids()
        assert _run_events(log, handle) == []

    @pytest.mark.parametrize(
        ("case", "expected"),
        [
            ("missing", ("failed", "return_keys_missing")),
            ("shape", ("aborted", "needs_user_input")),
        ],
    )
    def test_every_way_a_held_run_ends_writes_its_run_end(
        self, case: str, expected: tuple[str, str], tmp_path: Path
    ) -> None:
        """Kills: ``run/end`` written for the ``ok`` run only, or not at all. A suspension on a
        ``shape`` log is ended (``aborted``), never detached: such a log holds no state. (A STOP
        of the run, a token, a budget or a provider failure, leaves it open: ``TestAStopOf...``.)"""
        log = EventLog(tmp_path, privacy="shape" if case == "shape" else "values")
        if case == "missing":
            exe = _executable(fsm=_long_fsm(), outputs=("never",))
        else:
            exe = _executable()
        result = exe.instantiate().run(
            {"topic": "t"}, context=_context(log, _stalls()), resumable=True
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


class TestAStopOfAHeldRunLeavesItOpen:
    """Review R3 (D-039): a stop (the token, a spent budget, a provider failure) stops the LEG
    and not the run: its log holds a consistent continuation (the engine rolled the turn back),
    so the run is detached with its handle and a later leg continues it."""

    @pytest.mark.parametrize("case", ["budget", "cancel", "provider"])
    def test_a_stop_detaches_the_run_with_its_handle_and_a_later_leg_ends_it(
        self, case: str, tmp_path: Path
    ) -> None:
        """Kills: ``run/end`` written for a stop (the run could never be resumed), a handle
        missing, a conversation ended instead of detached, a provider failure called ``failed``."""
        log = EventLog(tmp_path)
        setup = None
        box: list[RunContext] = []
        if case == "budget":
            llm: ScriptedLLM = _stalls()
            kw: dict[str, Any] = {"max_steps": 1}
            expected = ("aborted", "budget_spent")
        elif case == "cancel":
            llm, kw, expected = _stalls(), {}, ("aborted", "cancelled")

            def setup(api: Any) -> Any:
                return lambda cid, step: box[0].cancel.cancel()

        else:

            class _Down(ScriptedLLM):
                def generate_response(self, request: Any) -> Any:
                    if self.calls("generate_response"):
                        raise LLMResponseError("down")
                    return super().generate_response(request)

            llm, kw, expected = (
                _Down(default_response="r"),
                {},
                ("aborted", "provider_error"),
            )
        exe = _executable(fsm=_long_fsm())
        context = _context(log, llm, **kw)
        box.append(context)
        stopped = exe.instantiate().run(
            {"topic": "t"}, context=context, setup=setup, resumable=True
        )
        assert (stopped.status.value, stopped.reason.value) == expected
        (handle,) = log.conversation_ids()
        assert stopped.handle == handle
        start, end = run_marks(log.read(handle))
        assert start is not None and end is None  # OPEN: no run/end
        assert not log.has_writer(handle)  # detached, not ended
        done = exe.resume(handle, context=_context(log, _stalls()))
        assert done.status is Status.OK
        _, end = run_marks(log.read(handle))
        assert end is not None and end["status"] == "ok"

    def test_a_prompt_over_the_cap_ends_the_run_it_stopped(
        self, tmp_path: Path
    ) -> None:
        """Review P4 (D-052): every leg would meet the same prompt, so the run is not left open
        (it held a ``max_live`` slot and no leg could end it). Kills: ``detach`` for a
        ``PromptTooLargeError`` (``aborted/prompt_too_large`` with no ``run/end``)."""

        class _TooBig(ScriptedLLM):
            def generate_response(self, request: Any) -> Any:
                if self.calls("generate_response"):
                    raise PromptTooLargeError("over the cap")
                return super().generate_response(request)

        log = EventLog(tmp_path)
        exe = _executable(fsm=_long_fsm())
        stopped = exe.instantiate().run(
            {"topic": "t"},
            context=_context(log, _TooBig(default_response="r")),
            resumable=True,
        )
        assert (stopped.status, stopped.reason) == (
            Status.FAILED,
            Reason.PROMPT_TOO_LARGE,
        )
        (handle,) = log.conversation_ids()
        _, end = run_marks(log.read(handle))
        assert end is not None and (end["status"], end["reason"]) == (
            "failed",
            "prompt_too_large",
        )
        with pytest.raises(ExecutableError, match="has ended"):
            exe.resume(handle, context=_context(log, _stalls()))

    def test_a_stop_with_no_event_log_is_ended_as_before(self, tmp_path: Path) -> None:
        """Nothing could resume it: the pre-plan behaviour, ``failed/provider_error`` for an
        outage and the conversation ended."""

        class _Down(ScriptedLLM):
            def generate_response(self, request: Any) -> Any:
                if self.calls("generate_response"):
                    raise LLMResponseError("down")
                return super().generate_response(request)

        result = _executable(fsm=_long_fsm()).run(
            {"topic": "t"},
            context=RunContext(llm_interface=_Down(default_response="r")),
        )
        assert (result.status, result.reason) == (Status.FAILED, Reason.PROVIDER_ERROR)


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


# ---- Executable.resume (plan 9ee64bbc step 7, D-026) ----------------------------------------


def _suspend(
    path: Path, exe: FsmBodyExecutable | None = None
) -> tuple[FsmBodyExecutable, str]:
    """A resumable run of the ``_needs_user`` body that suspended on the log at *path*; the log
    object is closed after the run, as a process that exits closes it."""
    exe = exe if exe is not None else _executable(outputs=("name",))
    with EventLog(path) as log:
        result = exe.run({"topic": "t"}, context=_context(log))
    assert result.status is Status.RUNNING and result.handle is not None
    return exe, result.handle


def _named(**kw: Any) -> ScriptedLLM:
    """A model that extracts the name and answers the terminal state."""
    return ScriptedLLM(
        extraction_data={"name": "Ann"},
        responses={"done": "Thanks Ann"},
        default_response="r",
        **kw,
    )


def _log_bytes(path: Path) -> bytes:
    return b"".join(p.read_bytes() for p in sorted((path / "logs").glob("*.jsonl")))


def _rewrite(path: Path, handle: str, pick: Any, edit: Any) -> None:
    """Rewrite the first event *pick* accepts in the log of *handle* (a forged log)."""
    file = path / "logs" / f"{handle}.jsonl"
    lines = file.read_bytes().splitlines(keepends=True)
    for index, line in enumerate(lines):
        event = json.loads(line)
        if pick(event):
            lines[index] = canonical_json(edit(event)) + b"\n"
            file.write_bytes(b"".join(lines))
            return
    raise AssertionError("no such event in the log")


def _drop_last(path: Path, handle: str) -> dict[str, Any]:
    """Cut the last event of the log of *handle* (a run killed before it) and return it."""
    file = path / "logs" / f"{handle}.jsonl"
    lines = file.read_bytes().splitlines(keepends=True)
    file.write_bytes(b"".join(lines[:-1]))
    return json.loads(lines[-1])


class TestResume:
    def test_a_message_resumes_the_run_on_a_new_event_log_of_the_same_directory(
        self, tmp_path: Path
    ) -> None:
        """Red on the parent (no ``resume``). The message is ONE user turn with source ``user``
        whatever scope the caller is in, then the loop; one ``run/start``, and ``run/end`` once
        the run ends. Kills: the message under the caller's (simulator) source, no ``run/end``."""
        exe, handle = _suspend(tmp_path)
        with EventLog(tmp_path) as log, message_source(MessageSource.SIMULATOR):
            result = exe.resume(handle, context=_context(log, _named()), message="Ann")
        assert (result.status, result.reason, result.handle) == (
            Status.OK,
            None,
            handle,
        )
        assert result.outputs == {"name": "Ann"} and result.answer == "Thanks Ann"
        with EventLog(tmp_path) as log:
            events = list(log.read(handle))
            assert not log.has_writer(handle)
        users = [
            e for e in events if e["type"] == "turn/start" and e["has_user_message"]
        ]
        assert [e["source"] for e in users] == ["user"]
        assert [e["type"] for e in events].count("run/start") == 1
        _, end = run_marks(events)
        assert end is not None and (end["status"], end["reason"]) == ("ok", None)
        assert end["instance_identity"] == result.identity.instance_identity

    def test_without_a_message_the_loop_runs_again(self, tmp_path: Path) -> None:
        """``needs_user_input`` is an observation of a loop, never a stored state (D-026): a leg
        with no message runs the loop. A model that still does not extract suspends the run
        again after the dwell steps (the same handle, still open); one that does ends it."""
        exe, handle = _suspend(tmp_path)
        with EventLog(tmp_path) as log:
            again = exe.resume(handle, context=_context(log))
        assert (again.status, again.reason, again.handle) == (
            Status.RUNNING,
            Reason.NEEDS_USER_INPUT,
            handle,
        )
        assert again.detail["steps_done"] == 3
        with EventLog(tmp_path) as log:
            done = exe.resume(handle, context=_context(log, _named()))
            types = [e["type"] for e in log.read(handle)]
        assert (done.status, done.outputs) == (Status.OK, {"name": "Ann"})
        assert (types.count("run/start"), types.count("run/end")) == (1, 1)

    def test_the_event_log_may_be_a_path(self, tmp_path: Path) -> None:
        exe = _executable(outputs=("name",))
        first = exe.run({"topic": "t"}, context=_context(str(tmp_path)))
        assert first.status is Status.RUNNING and first.handle is not None
        result = exe.resume(
            first.handle, context=_context(str(tmp_path), _named()), message="Ann"
        )
        assert (result.status, result.handle) == (Status.OK, first.handle)

    async def test_aresume_is_the_one_body(self, tmp_path: Path) -> None:
        exe, handle = _suspend(tmp_path)
        with EventLog(tmp_path) as log:
            result = await exe.aresume(
                handle, context=_context(log, _named()), message="Ann"
            )
        assert (result.status, result.answer) == (Status.OK, "Thanks Ann")

    def test_a_message_to_a_run_whose_body_already_ended_is_not_sent(
        self, tmp_path: Path
    ) -> None:
        """A run killed after its body ended and before its ``run/end`` resumes as ended: the
        message is not sent (one WARNING), the leg writes the ``run/end``."""
        exe = _executable(outputs=("name",))
        with EventLog(tmp_path) as log:
            done = exe.run({"topic": "t"}, context=_context(log, _named()))
        assert done.status is Status.OK and done.handle is not None
        assert _drop_last(tmp_path, done.handle)["type"] == "run/end"
        llm = _named()
        with (
            EventLog(tmp_path) as log,
            patch("fsm_llm.engine.executables.run_outcome.logger") as warned,
        ):
            result = exe.resume(done.handle, context=_context(log, llm), message="Bo")
            _, end = run_marks(log.read(done.handle))
        assert result.status is Status.OK and llm.calls("generate_response") == []
        assert end is not None and end["status"] == "ok"
        assert "not sent" in warned.warning.call_args.args[0]


class TestTheRefusalsOfAResume:
    def test_no_log_an_unknown_handle_or_a_bad_message_touch_nothing(
        self, tmp_path: Path
    ) -> None:
        exe, handle = _suspend(tmp_path)
        before = _log_bytes(tmp_path)
        llm = _named()
        with pytest.raises(ExecutableError, match="event log"):
            exe.resume(handle, context=RunContext(llm_interface=llm))
        with EventLog(tmp_path) as log:
            with pytest.raises(ExecutableError, match="no run"):
                exe.resume("no-such-run", context=_context(log, llm))
            with pytest.raises(TypeError, match="message"):
                exe.resume(handle, context=_context(log, llm), message=42)  # type: ignore[arg-type]
        assert llm.call_history == [] and _log_bytes(tmp_path) == before

    def test_another_executables_run_is_refused(self, tmp_path: Path) -> None:
        _, handle = _suspend(tmp_path)
        other = _executable(ident="other", outputs=("name",))
        before = _log_bytes(tmp_path)
        with EventLog(tmp_path) as log, pytest.raises(ExecutableError, match="belongs"):
            other.resume(handle, context=_context(log, _named()))
        assert _log_bytes(tmp_path) == before

    def test_a_second_leg_while_the_first_holds_the_run_is_refused(
        self, tmp_path: Path
    ) -> None:
        """The double resume: the second leg meets the writer lock of the first, gets an
        ``ExecutableError`` and writes nothing; the first ends the run."""
        exe, handle = _suspend(tmp_path)
        entered, release = threading.Event(), threading.Event()

        class _Holding(ScriptedLLM):
            def _hold(self) -> None:
                if not entered.is_set():
                    entered.set()
                    release.wait(_BOUND)

            def extract_field(self, request: Any) -> Any:
                self._hold()
                return super().extract_field(request)

            def extract_bulk_data(self, request: Any) -> Any:
                self._hold()
                return super().extract_bulk_data(request)

        first: list[RunResult] = []

        def leg() -> None:
            with EventLog(tmp_path) as log:
                holding = _Holding(
                    extraction_data={"name": "Ann"},
                    responses={"done": "Thanks Ann"},
                    default_response="r",
                )
                first.append(exe.resume(handle, context=_context(log, holding)))

        thread = threading.Thread(target=leg, daemon=True)
        thread.start()
        try:
            assert entered.wait(_BOUND)
            with EventLog(tmp_path) as log:
                before = list(log.read(handle))
                with pytest.raises(ExecutableError, match="held"):
                    exe.resume(handle, context=_context(log, _named()), message="Bo")
                assert list(log.read(handle)) == before
        finally:
            release.set()
            thread.join(_BOUND)
        assert not thread.is_alive() and first[0].status is Status.OK

    def test_a_run_that_ended_is_refused_and_nothing_is_written(
        self, tmp_path: Path
    ) -> None:
        exe, handle = _suspend(tmp_path)
        with EventLog(tmp_path) as log:
            assert exe.resume(handle, context=_context(log, _named())).success
        before = _log_bytes(tmp_path)
        with EventLog(tmp_path) as log, pytest.raises(ExecutableError, match="ended"):
            exe.resume(handle, context=_context(log, _named()))
        assert _log_bytes(tmp_path) == before

    def test_an_end_written_after_the_first_read_gives_the_run_back(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Another leg ended the run between this leg's first read and its lock: the second read
        UNDER the lock sees the ``run/end``, the conversation is given back with ``detach`` (no
        model call, no second ``run/end``) and the leg is refused. Kills: no read under the lock
        (the run would be continued past its end)."""
        exe, handle = _suspend(tmp_path)
        real = run_outcome_module.open_run

        def then_ended(log: Any, handle_: str, target: str) -> Any:
            opened = real(log, handle_, target)
            close_run(log, handle_, target=target, status="aborted", reason="cancelled")
            return opened

        # the take-back reads the log in `run_outcome.taken` (the module that looks it up)
        monkeypatch.setattr(run_outcome_module, "open_run", then_ended)
        llm = _named()
        with EventLog(tmp_path) as log:
            with pytest.raises(ExecutableError, match="ended"):
                exe.resume(handle, context=_context(log, llm), message="Ann")
            types = [e["type"] for e in log.read(handle)]
            assert not log.has_writer(handle)
        assert types.count("run/end") == 1
        assert llm.call_history == []

    def test_a_shape_run_holds_no_continuation(self, tmp_path: Path) -> None:
        """A run on a ``shape`` log is never detached; one killed before its ``run/end`` is open
        but its ``run/start`` holds no record: refused."""
        exe = _executable(fsm=_long_fsm())
        with EventLog(tmp_path, privacy="shape") as log:
            result = exe.run({"topic": "t"}, context=_context(log, max_steps=1))
            (handle,) = log.conversation_ids()
        assert result.status is Status.ABORTED
        assert _drop_last(tmp_path, handle)["type"] == "run/end"
        with EventLog(tmp_path) as log, pytest.raises(ExecutableError, match="shape"):
            exe.resume(handle, context=_context(log))


class TestALostRun:
    def test_a_changed_template_loses_the_run_and_closes_it(
        self, tmp_path: Path
    ) -> None:
        """The executable of that id now serves another body: ``failed/run_lost`` with the logged
        identities and a ``run/end`` (the run can never continue under it), no model call."""
        exe, handle = _suspend(tmp_path)
        changed = _needs_user()
        changed["states"]["done"]["response_instructions"] = "Thanks, changed."
        newer = _executable(fsm=changed, outputs=("name",))
        assert newer.template_identity != exe.template_identity
        llm = _named()
        with EventLog(tmp_path) as log:
            lost = newer.resume(handle, context=_context(log, llm), message="Ann")
            _, end = run_marks(log.read(handle))
            assert not log.has_writer(handle)
        assert (lost.status, lost.reason, lost.handle) == (
            Status.FAILED,
            Reason.RUN_LOST,
            None,
        )
        assert lost.identity.template_identity == exe.template_identity
        assert end is not None and (end["status"], end["reason"]) == (
            "failed",
            "run_lost",
        )
        assert llm.call_history == []
        with EventLog(tmp_path) as log, pytest.raises(ExecutableError, match="ended"):
            exe.resume(handle, context=_context(log, _named()))

    def test_a_document_edited_around_an_unchanged_body_continues_the_run(
        self, tmp_path: Path
    ) -> None:
        """Review R6 (D-038): the body that was logged decides, not the template. The same body
        under an edited document (a description added) has another template identity and the
        same instance identity: the run goes on, nothing is closed. Kills: a leg that compares
        the template identity first (every documentation edit would lose the open runs)."""
        exe, handle = _suspend(tmp_path)
        edited = _executable(outputs=("name",), description="one more sentence")
        assert edited.template_identity != exe.template_identity
        with EventLog(tmp_path) as log:
            done = edited.resume(handle, context=_context(log, _named()), message="Ann")
            _, end = run_marks(log.read(handle))
        assert (done.status, done.outputs) == (Status.OK, {"name": "Ann"})
        assert end is not None and end["status"] == "ok"

    def test_a_forged_instance_identity_loses_the_run(self, tmp_path: Path) -> None:
        """The rebuilt instance does not hash to the logged identity: lost, closed, nothing run.
        Kills: a resume that skips the identity check of ``rebuild``."""
        exe, handle = _suspend(tmp_path)
        _rewrite(
            tmp_path,
            handle,
            lambda event: event["type"] == "run/start",
            lambda event: {**event, "instance_identity": "0" * 64},
        )
        llm = _named()
        with EventLog(tmp_path) as log:
            lost = exe.resume(handle, context=_context(log, llm), message="Ann")
            _, end = run_marks(log.read(handle))
        assert (lost.status, lost.reason) == (Status.FAILED, Reason.RUN_LOST)
        assert end is not None and end["reason"] == "run_lost"
        assert llm.call_history == []

    def test_a_folded_fsm_id_that_differs_loses_the_run(self, tmp_path: Path) -> None:
        """The log's state was recorded under another definition id: the leg takes the run back,
        sees the id and ends it ``failed/run_lost`` with its ``run/end``, before any model call.
        Kills: a leg that resumes anyway (``API.resume`` only warns)."""
        exe, handle = _suspend(tmp_path)
        with EventLog(tmp_path) as log:
            last = [
                e for e in log.read(handle) if e["frame"] == 0 and e.get("state_ref")
            ][-1]
            forged = log.put_json(
                {**log.get_json(last["state_ref"]), "fsm_id": "another_definition"}
            )
        _rewrite(
            tmp_path,
            handle,
            lambda event: event["seq"] == last["seq"],
            lambda event: {**event, "state_ref": forged},
        )
        llm = _named()
        with EventLog(tmp_path) as log:
            lost = exe.resume(handle, context=_context(log, llm), message="Ann")
            _, end = run_marks(log.read(handle))
            assert not log.has_writer(handle)
        assert (lost.status, lost.reason) == (Status.FAILED, Reason.RUN_LOST)
        assert end is not None and end["reason"] == "run_lost"
        assert llm.call_history == []


class TestTheStopsOfALeg:
    def test_a_token_set_before_the_leg_leaves_the_run_suspended(
        self, tmp_path: Path
    ) -> None:
        """A stop of the leg's own context is not a verdict on the run (D-026): nothing is taken
        back, written or asked, and a later leg continues it."""
        exe, handle = _suspend(tmp_path)
        before = _log_bytes(tmp_path)
        llm = _named()
        token = CancelToken()
        token.cancel()
        with EventLog(tmp_path) as log:
            stopped = exe.resume(
                handle, context=_context(log, llm, cancel=token), message="Ann"
            )
        assert (stopped.status, stopped.reason) == (Status.ABORTED, Reason.CANCELLED)
        assert llm.call_history == [] and _log_bytes(tmp_path) == before
        with EventLog(tmp_path) as log:
            again = exe.resume(handle, context=_context(log, _named()), message="Ann")
        assert again.status is Status.OK

    def test_a_spent_ledger_before_the_leg_leaves_the_run_suspended(
        self, tmp_path: Path
    ) -> None:
        exe, handle = _suspend(tmp_path)
        before = _log_bytes(tmp_path)
        budget = RunBudget(max_steps=1)
        budget.charge()
        with EventLog(tmp_path) as log:
            stopped = exe.resume(handle, context=_context(log, _named(), budget=budget))
        assert (stopped.status, stopped.reason) == (
            Status.ABORTED,
            Reason.BUDGET_SPENT,
        )
        assert _log_bytes(tmp_path) == before

    def test_a_token_set_during_the_leg_stops_the_leg_and_leaves_the_run_open(
        self, tmp_path: Path
    ) -> None:
        """Once the leg holds the run a stop is the leg's, not the run's (D-039): ``aborted/cancelled``
        with the handle, no ``run/end``, and a later leg continues the run."""
        exe, handle = _suspend(tmp_path)
        token = CancelToken()

        class _Cancelling(ScriptedLLM):
            def extract_bulk_data(self, request: Any) -> Any:
                token.cancel()
                return super().extract_bulk_data(request)

            def extract_field(self, request: Any) -> Any:
                token.cancel()
                return super().extract_field(request)

        llm = _Cancelling(extraction_data={}, default_response="r")
        with EventLog(tmp_path) as log:
            stopped = exe.resume(handle, context=_context(log, llm, cancel=token))
            _, end = run_marks(log.read(handle))
            assert not log.has_writer(handle)
        assert (stopped.status, stopped.reason) == (Status.ABORTED, Reason.CANCELLED)
        assert stopped.handle == handle and end is None
        with EventLog(tmp_path) as log:
            again = exe.resume(handle, context=_context(log, _named()), message="Ann")
        assert again.status is Status.OK


_CHILD = """
import json, sys
from pathlib import Path
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.runtime import EventLog
from fsm_llm.testing import ScriptedLLM
root = Path(sys.argv[1])
exe = ExecutableRegistry().add_document(json.loads((root / "doc.json").read_text("utf-8")))
llm = ScriptedLLM(extraction_data={}, default_response="r")
with EventLog(root / "log") as log:
    result = exe.run({"topic": "t"}, context=RunContext(llm_interface=llm, event_log=log))
print(result.status.value, result.reason.value, result.handle)
"""


def test_a_child_process_suspends_and_exits_and_this_one_resumes(
    tmp_path: Path,
) -> None:
    """One real child process runs the body until it suspends, prints the handle and exits;
    this process resumes the run from the log with a message."""
    document = _doc(fsm=_needs_user(), outputs=("name",))
    (tmp_path / "doc.json").write_text(json.dumps(document), encoding="utf-8")
    done = subprocess.run(
        [sys.executable, "-c", _CHILD, str(tmp_path)],
        cwd=REPO,
        env=child_env(),
        capture_output=True,
        text=True,
        timeout=120 * current_timing_factor(),
    )
    assert done.returncode == 0, done.stderr[-2000:]
    status, reason, handle = done.stdout.strip().splitlines()[-1].split()
    assert (status, reason) == ("running", "needs_user_input")
    exe = ExecutableRegistry().add_document(document)
    with EventLog(tmp_path / "log") as log:
        result = exe.resume(handle, context=_context(log, _named()), message="Ann")
    assert (result.status, result.outputs, result.handle) == (
        Status.OK,
        {"name": "Ann"},
        handle,
    )


class TestTheProtocol:
    def _no_continuation(self) -> dict[str, Any]:
        from fsm_llm.reasoning.executables import builtin_executables
        from fsm_llm.workflows.executable import workflow_adapter
        from tests.test_fsm_llm.test_executable_code_backed import _Probe
        from tests.test_fsm_llm.test_one_graph_namespace import _registry
        from tests.test_fsm_llm_workflows.test_workflow_executable import (
            _chain,
            _document,
        )

        tools = ExecutableRegistry()
        tools.mount_tools(_registry())
        return {
            "code-backed": _Probe(),
            "tool": tools.get("add"),
            "workflow": workflow_adapter(parse_executable(_document(_chain(1)))),
            "reasoning.solve": builtin_executables()[-1],
        }

    def test_every_adapter_is_still_an_executable(self) -> None:
        """The protocol gained ``resume`` and ``aresume``: every adapter has both."""
        for name, exe in {**self._no_continuation(), "fsm": _executable()}.items():
            assert isinstance(exe, Executable), name

    def test_the_kinds_with_no_continuation_refuse_before_anything(self) -> None:
        llm = _named()
        for name, exe in self._no_continuation().items():
            context = RunContext(llm_interface=llm)
            with pytest.raises(ExecutableError, match="holds no continuation"):
                exe.resume("h", context=context, message="Ann")
            with pytest.raises(ExecutableError, match="holds no continuation"):
                asyncio.run(exe.aresume("h", context=context))
            if name == "code-backed":
                assert exe.calls == []
        assert llm.call_history == []
