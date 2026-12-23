"""Detach, the run event pair, the resumable run and ``Executable.resume`` (One Graph plan
9ee64bbc, step 7; D-024, D-026).

``API.detach`` lets go of a conversation without ending it: no END handler, nothing written (no
``stack/pop``, no ``turn/end``), the writer released, so another ``EventLog`` on the directory (or
another process) takes the lock and ``API.resume`` folds the same stack the live API showed. A
RESUMABLE FSM-body run (``GraphExecutable.arun`` with an event log in its context) writes
``run/start`` after its start and is HELD from then on: a suspension on a log that stores values
is ``running`` with its handle and the conversation is detached; every other way out writes
``run/end`` and ends it. ``Executable.resume`` takes an open run back from its log (another
``EventLog`` object, another process) and drives it to its next suspension or its end; the kinds
that hold no continuation refuse it. Every row runs the real core with scripted doubles (no
network, no model).
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from fsm_llm import API, HandlerTiming, create_handler
from fsm_llm.core.codes import MessageSource, Status, message_source
from fsm_llm.core.definitions import FSMError
from fsm_llm.core.definitions.executable import (
    ExecutableError,
)
from fsm_llm.core.results import RunResult
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.executables import (
    ExecutableRegistry,
    GraphExecutable,
)
from fsm_llm.runtime import EventLog, LogWriteError, canonical_json
from fsm_llm.runtime.checkpoint import run_marks
from fsm_llm.runtime.stores import jsonl
from fsm_llm.testing import ScriptedLLM
from tests.conftest import current_timing_factor
from tests.test_fsm_llm import event_log_child as child
from tests.test_fsm_llm.event_log_support import REPO, child_env
from tests.test_fsm_llm.test_executable_adapters import (
    _doc,
    _long_fsm,
    _needs_user,
)

_ENVELOPE = {"v", "seq", "ts", "conversation_id", "frame", "type", "lvl"}
_BOUND = 20  # seconds: a wait that would hang fails instead


# ---- fixtures ---------------------------------------------------------------------------------


def _executable(fsm: dict[str, Any] | None = None, **kw: Any) -> GraphExecutable:
    """The ``_needs_user`` body by default: it leaves ``ask`` only when a ``name`` was given."""
    kw.setdefault("outputs", ())
    exe = ExecutableRegistry().add_document(
        _doc(fsm=fsm if fsm is not None else _needs_user(), **kw)
    )
    assert isinstance(exe, GraphExecutable)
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
        """A ``shape`` log holds no state, so nothing could continue the conversation: detach
        is refused and the conversation stays live (end it instead), in a directory and in
        memory."""
        for log in (
            EventLog(privacy="shape"),
            EventLog(tmp_path / "shape", privacy="shape"),
        ):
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


# ---- Executable.resume (plan 9ee64bbc step 7, D-026) ----------------------------------------


def _suspend(
    path: Path, exe: GraphExecutable | None = None
) -> tuple[GraphExecutable, str]:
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

    async def test_aresume_is_the_one_body(self, tmp_path: Path) -> None:
        exe, handle = _suspend(tmp_path)
        with EventLog(tmp_path) as log:
            result = await exe.aresume(
                handle, context=_context(log, _named()), message="Ann"
            )
        assert (result.status, result.answer) == (Status.OK, "Thanks Ann")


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
        from tests.test_fsm_llm.test_executable_code_backed import _Probe
        from tests.test_fsm_llm.test_one_graph_namespace import _registry

        tools = ExecutableRegistry()
        tools.mount_tools(_registry())
        return {
            "code-backed": _Probe(),
            "tool": tools.get("add"),
            "reasoning.solve": builtin_executables()[-1],
        }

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
