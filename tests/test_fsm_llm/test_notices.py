"""The notice events and the durable inbox (plan 9ee64bbc step 10, D-032).

With an event log, ``API.notify`` makes a notice durable before anything can take it: its inbox
entry holds its place as pending, ``notice/send`` (a checkpoint, frame 0) is written, and only then
does the entry carry that line's ``seq``. ``settle_wait`` writes ``notice/deliver`` naming that
``seq`` AFTER the final record of the wait that took the notice. ``API.resume`` gives back every
send no deliver names: delivery is AT LEAST ONCE, and the sweep at the end kills a resumable run at
every event offset of a send, a deliver and the run pair. With the log off nothing is written.
A name new in this step is read inside the rows that need it, so on a tree without the pair each
row fails on its own.

Every row runs the real core with scripted doubles and names the mutant it kills. The lock-order,
turn-gate and cancel rows of the wait form are in ``test_fsm_lock_order.py``, ``test_turn_gate.py``
and ``test_async_cancel.py``; the producer, privacy and parity matrices hold the two types too.
"""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from typing import Any, ClassVar
from unittest import mock

import pytest

from fsm_llm import API
from fsm_llm.aio import run_sync
from fsm_llm.constants import MAX_NOTICE_PAYLOAD_CHARS
from fsm_llm.core.codes import MessageSource, Reason, Status
from fsm_llm.core.definitions import FSMError
from fsm_llm.core.definitions.executable import ExecutableError
from fsm_llm.core.results import RunResult
from fsm_llm.engine.api.calls import settle
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.executables import ExecutableRegistry, GraphExecutable
from fsm_llm.runtime import (
    EventLog,
    EventType,
    LogCorruptError,
    LogWriteError,
    RedactionKind,
    TurnScope,
    activate,
    is_checkpoint,
)
from fsm_llm.runtime.checkpoint import run_marks
from fsm_llm.runtime.privacy import SHAPE_FIELDS
from fsm_llm.runtime.stores import fold_stack, jsonl
from fsm_llm.testing import ScriptedLLM
from tests.test_fsm_llm import kind_corpus as kc
from tests.test_fsm_llm.event_log_support import _Dead, tree_bytes
from tests.test_fsm_llm.test_event_log_census import Census
from tests.test_fsm_llm.test_event_log_crash import _Crash
from tests.test_fsm_llm.test_executable_adapters import _doc
from tests.test_fsm_llm.test_wait_engine import _definition
from tests.test_fsm_llm.test_wait_multi import _definition as _several_definition

_ENVELOPE = {"v", "seq", "ts", "conversation_id", "frame", "type", "lvl"}


def _fsm() -> dict[str, Any]:
    """``start`` -> ``hold`` (waits for ``paid``, returns ``receipt``) -> ``done``."""
    return _definition(returns={"receipt": "value.receipt"})


def _api(log: EventLog | None, definition: dict[str, Any] | None = None) -> API:
    return API.from_definition(
        definition or _fsm(),
        llm_interface=ScriptedLLM(default_response="r"),
        event_log=log,
    )


def _compact(value: Any) -> str:
    """The compact JSON of *value*, as ``notify`` measures a payload."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _of(log: EventLog, cid: str, kind: EventType) -> list[dict[str, Any]]:
    return [e for e in log.read(cid) if e["type"] == kind.value]


def _record(api: API, cid: str, key: str = "wait_result") -> Any:
    frame = api.conversation_stacks[cid][-1].conversation_id
    return api.fsm_manager.copy_raw_context_data(frame).get(key)


def _queued(api: API, cid: str) -> list[tuple[str, Any]]:
    return [(e["notice"], e["seq"]) for e in api._inbox.get(cid) or ()]


class TestTheEvents:
    def test_the_send_comes_before_the_notice_can_be_taken_and_the_deliver_after_its_record(
        self, tmp_path: Path
    ) -> None:
        """Kills: no send, a deliver before the final record, a deliver that names no send."""
        with EventLog(tmp_path) as log:
            api = _api(log)
            cid, _ = api.start_conversation()
            api.notify(cid, "paid", {"receipt": "R-1"}, correlation="A-7")
            (send,) = _of(log, cid, EventType.NOTICE_SEND)
            assert send["frame"] == 0 and is_checkpoint(send["type"], send)
            assert {k: send[k] for k in ("notice", "source", "payload_chars")} == {
                "notice": "paid",
                "source": "user",
                "payload_chars": len('{"receipt":"R-1"}'),
            }
            assert log.get_json(send["payload_ref"]) == {
                "payload": {"receipt": "R-1"},
                "correlation": "A-7",
            }
            assert _queued(api, cid) == [("paid", send["seq"])]
            api.advance(cid)  # start -> hold: the end settle takes it
            assert _record(api, cid)["status"] == "ok" and _queued(api, cid) == []
            (deliver,) = _of(log, cid, EventType.NOTICE_DELIVER)
            final = [
                e
                for e in _of(log, cid, EventType.CONTEXT_RECORD)
                if "wait_result" in e.get("keys", ())
            ]
            assert (
                final[-1]["seq"] == deliver["seq"] - 1
            )  # right after the final record
            assert {
                k: deliver[k] for k in ("notice", "send_seq", "state", "frame")
            } == {
                "notice": "paid",
                "send_seq": send["seq"],
                "state": "hold",
                "frame": 0,
            }
            api.close()

    def test_the_send_is_a_checkpoint_and_the_deliver_is_not(
        self, tmp_path: Path
    ) -> None:
        """Kills: ``notice/send`` dropped from ``CHECKPOINT_TYPES`` (notify would return with the
        line unsynced)."""
        assert is_checkpoint(EventType.NOTICE_SEND, {})
        assert not is_checkpoint(EventType.NOTICE_DELIVER, {})
        with EventLog(tmp_path) as log:
            api = _api(log)
            cid, _ = api.start_conversation()
            synced: list[int] = []
            real = jsonl._fsync
            with mock.patch.object(
                jsonl, "_fsync", lambda fd: (synced.append(fd), real(fd))
            ):
                api.notify(cid, "other")  # nothing waits for it: the send alone
            assert len(synced) == 1
            api.close()

    def test_a_send_to_a_tree_with_a_pushed_child_moves_no_frame(
        self, tmp_path: Path
    ) -> None:
        """The send is written at frame 0 whatever frame is on top. Kills: the pair dropped
        from ``NON_MOVING_TYPES`` (the fold would read a lost pop)."""
        with EventLog(tmp_path) as log:
            api = _api(log)
            cid, _ = api.start_conversation()
            api.push_fsm(cid, kc._fsm("Child", "c", kc._state("c")))
            api.notify(cid, "paid")  # the top is the child: queued
            assert _of(log, cid, EventType.NOTICE_SEND)[0]["frame"] == 0
            folded = fold_stack(log.read(cid), log.get_json)
            assert folded is not None and folded.depth == 2
            for kind in (EventType.NOTICE_DELIVER, EventType.NOTICE_SEND):
                log.append(cid, kind, frame=0, notice="x", send_seq=1, state="hold")
                again = fold_stack(log.read(cid), log.get_json)
                assert again is not None and again.depth == 2, kind
            api.close()


class TestDurableFirst:
    def test_no_settle_takes_a_notice_whose_send_is_being_written(
        self, tmp_path: Path
    ) -> None:
        """A settle that runs while the send line is written (the end settle of a turn on
        another thread) finds the entry pending. Kills: the entry queued takeable before its
        line (a death would lose an accepted notice, and its deliver could name no send)."""
        with EventLog(tmp_path) as log:
            api = _api(log)
            cid, _ = api.start_conversation()
            api.run_until_terminal(cid, max_steps=5)  # waits at hold
            seen: list[Any] = []
            real = EventLog.append

            def append(
                self: EventLog, conversation_id: str, kind: Any, **kw: Any
            ) -> int:
                if EventType.from_string(kind) is EventType.NOTICE_SEND:
                    run_sync(settle(api, cid, wake=True, waiting_only=True))
                    seen.append(_record(api, cid)["status"])
                return real(self, conversation_id, kind, **kw)

            with mock.patch.object(EventLog, "append", append):
                api.notify(cid, "paid", {"receipt": "R-2"})
            assert seen == ["running"]  # the concurrent settle took nothing
            assert (
                _record(api, cid)["status"] == "ok"
            )  # notify's own settle, after the line
            (send,) = _of(log, cid, EventType.NOTICE_SEND)
            (deliver,) = _of(log, cid, EventType.NOTICE_DELIVER)
            assert deliver["send_seq"] == send["seq"] < deliver["seq"]
            api.close()

    def test_a_send_that_cannot_be_written_queues_nothing(self, tmp_path: Path) -> None:
        """Kills: the entry left in the inbox when its line failed (an unlogged notice a
        settle would take and a resume would not know)."""
        with EventLog(tmp_path) as log:
            api = _api(log)
            cid, _ = api.start_conversation()
            api.run_until_terminal(cid, max_steps=5)
            real = EventLog.append

            def append(
                self: EventLog, conversation_id: str, kind: Any, **kw: Any
            ) -> int:
                if EventType.from_string(kind) is EventType.NOTICE_SEND:
                    raise LogWriteError("disk full")
                return real(self, conversation_id, kind, **kw)

            with mock.patch.object(EventLog, "append", append):
                with pytest.raises(LogWriteError):
                    api.notify(cid, "paid")
            assert _queued(api, cid) == [] and _record(api, cid)["status"] == "running"
            assert _of(log, cid, EventType.NOTICE_SEND) == []
            api.notify(cid, "paid", {"receipt": "R-0"})  # the next one is taken
            assert _record(api, cid)["status"] == "ok"
            api.close()

    def test_a_notice_that_meets_a_detach_before_its_line_writes_nothing(
        self, tmp_path: Path
    ) -> None:
        """The conversation is detached between ``notify``'s check and its line: the job
        writes nothing and ``notify`` refuses. Kills: a line written anyway (it re-opens the
        released writer, whose lock then blocks the next resume)."""
        with EventLog(tmp_path) as log:
            api = _api(log)
            cid, _ = api.start_conversation()
            real = EventLog.lane_call

            async def lane_call(
                self: EventLog, root_id: str, fn: Any, *args: Any
            ) -> Any:
                api.detach(cid)  # what a run that stops to wait does in its finally
                return await real(self, root_id, fn, *args)

            with mock.patch.object(EventLog, "lane_call", lane_call):
                with pytest.raises(ValueError, match="Unknown conversation"):
                    api.notify(cid, "paid")
            assert not log.has_writer(cid)
            assert _of(log, cid, EventType.NOTICE_SEND) == []
            api.close()
            resumer = _api(log)
            resumer.resume(cid)  # the lock is free
            assert _queued(resumer, cid) == []
            resumer.close()

    def test_a_notice_for_a_live_conversation_on_a_closed_log_says_the_log_is_closed(
        self, tmp_path: Path
    ) -> None:
        """Review P7 (D-053): the host closed the shared log first. The held append names the
        closed log (``LogWriteError``), not "unknown conversation" (a ``ValueError`` that read
        as a conversation that was gone), and queues nothing. Kills: the released-id check
        before the closed check."""
        log = EventLog(tmp_path)
        api = _api(log)
        cid, _ = api.start_conversation()
        api.run_until_terminal(cid, max_steps=10)
        log.close()
        with pytest.raises(LogWriteError, match="closed"):
            api.notify(cid, "paid", {"receipt": "R"})
        assert _queued(api, cid) == []
        api.close()

    def test_a_detach_on_another_thread_while_the_send_is_written_leaves_no_writer(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Review R11 (D-045). In sync mode no lane orders the detach and the write: the
        notifier checked the conversation, then (the window is widened by holding the blob) a
        detach on another thread released the writer, and the late line re-opened it, so this
        EventLog kept the lock of a conversation no API holds. The line is appended ``held``:
        nothing is written, ``notify`` refuses, no lock is leaked. Kills: a plain ``append`` for
        the send, or a check that is not the append's own step."""
        log = EventLog(tmp_path)
        api = _api(log)
        cid, _ = api.start_conversation()
        api.run_until_terminal(cid, max_steps=10)
        in_window, detached = threading.Event(), threading.Event()
        real = EventLog.put_json

        def slow_put(self: EventLog, value: Any, *args: Any, **kwargs: Any) -> Any:
            if threading.current_thread().name == "notifier" and (
                isinstance(value, dict) and "payload" in value
            ):
                in_window.set()
                assert detached.wait(10)
            return real(self, value, *args, **kwargs)

        monkeypatch.setattr(EventLog, "put_json", slow_put)
        outcome: dict[str, Any] = {}

        def notifier() -> None:
            try:
                api.notify(cid, "later", {"x": 1})
                outcome["notify"] = "returned"
            except Exception as error:
                outcome["notify"] = error

        thread = threading.Thread(target=notifier, name="notifier")
        thread.start()
        assert in_window.wait(10)
        api.detach(cid)  # the host lets go of the waiting conversation
        detached.set()
        thread.join(10)
        monkeypatch.setattr(EventLog, "put_json", real)
        assert isinstance(outcome["notify"], ValueError)
        assert not log.has_writer(cid) and _of(log, cid, EventType.NOTICE_SEND) == []
        other = EventLog(tmp_path)
        other.open_existing(
            cid
        )  # another process could take the lock: no LogLockedError
        other.release(cid)
        other.close()
        again = _api(log)
        again.resume(cid)  # and so can this EventLog
        again.close()
        api.close()
        log.close()

    async def test_a_cancel_while_the_send_is_written_queues_nothing_and_the_log_keeps_it(
        self, tmp_path: Path
    ) -> None:
        """The cancel hazard of a lane job: the await returns at once and the job still writes
        the line, so the notice is not queued here and a resume gives it back (at least once).
        Kills: a pending entry left in the inbox by a cancel (it would hold a slot forever)."""
        entered, release = threading.Event(), threading.Event()
        real = EventLog.append

        def append(self: EventLog, conversation_id: str, kind: Any, **kw: Any) -> int:
            if EventType.from_string(kind) is EventType.NOTICE_SEND:
                entered.set()
                release.wait(10)
            return real(self, conversation_id, kind, **kw)

        log = EventLog(tmp_path)
        api = _api(log)
        cid, _ = await api.astart_conversation()
        with mock.patch.object(EventLog, "append", append):
            task = asyncio.create_task(api.anotify(cid, "paid", {"receipt": "R-3"}))
            while not entered.is_set() and not task.done():
                await asyncio.sleep(0)
            assert entered.is_set()  # the send is being written on its lane
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert _queued(api, cid) == []
            release.set()
            api.detach(cid)  # the release waits for the lane job behind it
        log.close()
        with EventLog(tmp_path) as again:
            resumed = _api(again)
            resumed.resume(cid)
            (send,) = _of(again, cid, EventType.NOTICE_SEND)
            assert _queued(resumed, cid) == [("paid", send["seq"])]
            resumed.close()


class TestTheInboxComesBack:
    def test_a_notice_queued_before_a_detach_is_taken_after_a_resume(
        self, tmp_path: Path
    ) -> None:
        """Kills: a resume that does not rebuild the inbox (the wait would wait for ever)."""
        with EventLog(tmp_path) as log:
            api = _api(log)
            cid, _ = api.start_conversation()
            api.notify(cid, "paid", {"receipt": "R-4"}, correlation=7)
            api.detach(cid)
            api.close()
        with EventLog(tmp_path) as log:
            api = _api(log)
            api.resume(cid)
            (send,) = _of(log, cid, EventType.NOTICE_SEND)
            assert list(api._inbox[cid]) == [
                {
                    "notice": "paid",
                    "payload": {"receipt": "R-4"},
                    "correlation": 7,
                    "source": MessageSource.USER,
                    "seq": send["seq"],
                }
            ]
            results = api.run_until_terminal(cid, max_steps=5)
            assert results[-1].state_after == "done"
            assert api.get_data(cid)["receipt"] == "R-4" and _queued(api, cid) == []
            assert [d["send_seq"] for d in _of(log, cid, EventType.NOTICE_DELIVER)] == [
                send["seq"]
            ]
            api.close()

    @pytest.mark.parametrize(
        "case", ["secret-looking entry at the cap", "lengthening hook"]
    )
    def test_a_notice_notify_accepted_always_comes_back_as_its_line_holds_it(
        self, case: str, tmp_path: Path
    ) -> None:
        """Review R1 (D-037). What is on disk is the REDACTED body: a secret-looking entry of a
        payload at the cap grows past it (``"x"`` becomes ``"<redacted>"``), and a host's hook may
        lengthen or reshape the payload and the correlation. Such a notice was accepted, so the
        run it waits in must still resume, with the notice in its inbox as the line holds it. Kills:
        a rebuild that checks the cap or the correlation shape again (``LogCorruptError`` on every
        resume of the run, for ever)."""
        cap = MAX_NOTICE_PAYLOAD_CHARS
        hook = None
        if case == "lengthening hook":

            def hook(kind: RedactionKind, value: Any) -> Any:
                if kind is RedactionKind.DELTA and set(value) == {
                    "payload",
                    "correlation",
                }:
                    return {"payload": "p" * (cap + 50), "correlation": ["c"] * 300}
                return value

            payload: Any = {"receipt": "R"}
        else:
            payload = {"password": "x", "pad": ""}
            payload["pad"] = "a" * (cap - len(_compact(payload)))
            assert len(_compact(payload)) == cap
        with EventLog(tmp_path, redact=hook) as log:
            api = _api(log)
            cid, _ = api.start_conversation()
            api.notify(cid, "later", payload, correlation="A-1")  # accepted, queued
            api.detach(cid)
            api.close()
        with EventLog(tmp_path) as log:
            api = _api(log)
            api.resume(cid)  # not LogCorruptError
            (queued,) = api._inbox[cid]
            assert queued["notice"] == "later"
            if hook is None:
                assert queued["payload"]["pad"] == payload["pad"]
                assert (
                    queued["payload"]["password"] != "x"
                )  # the redacted body, as written
            else:
                assert len(queued["payload"]) == cap + 50
                assert queued["correlation"] == ["c"] * 300
            api.close()

    def test_a_delivered_notice_does_not_come_back(self, tmp_path: Path) -> None:
        """Kills: a fold that ignores the deliver lines (a notice taken twice after a resume)."""
        with EventLog(tmp_path) as log:
            api = _api(log)
            cid, _ = api.start_conversation()
            api.notify(cid, "paid", {"receipt": "R-5"})
            api.advance(cid)  # taken
            api.notify(cid, "later", 1)  # queued, not taken
            api.detach(cid)
        with EventLog(tmp_path) as log:
            api = _api(log)
            api.resume(cid)
            assert [n for n, _ in _queued(api, cid)] == ["later"]
            api.close()

    def test_the_rebuilt_notices_keep_their_order(self, tmp_path: Path) -> None:
        """Kills: the rebuilt notices put back in reverse (the first match would change)."""
        with EventLog(tmp_path) as log:
            api = _api(log, _definition(returns={"got": "value"}))
            cid, _ = api.start_conversation()
            for payload in (1, 2, 3):
                api.notify(cid, "paid", payload)
            api.detach(cid)
        with EventLog(tmp_path) as log:
            api = _api(log, _definition(returns={"got": "value"}))
            api.resume(cid)
            assert [e["payload"] for e in api._inbox[cid]] == [1, 2, 3]
            api.run_until_terminal(cid, max_steps=5)
            assert api.get_data(cid)["got"] == 1
            api.close()

    def test_a_fork_carries_no_notice(self, tmp_path: Path) -> None:
        """A notice is addressed to one conversation id: the fork starts with none (D-032)."""
        with EventLog(tmp_path) as log:
            api = _api(log)
            cid, _ = api.start_conversation()
            api.notify(cid, "paid")
            fork_id, _ = api.fork(cid, at_turn=0)
            assert _queued(api, fork_id) == [] and len(_queued(api, cid)) == 1
            assert _of(log, fork_id, EventType.NOTICE_SEND) == []
            api.close()

    @pytest.mark.parametrize(
        "forged",
        [
            {"notice": "pay-ment"},
            {"payload_ref": "sha256:" + "0" * 64},
            {"payload_ref": 3},
        ],
        ids=["a bad name", "a missing blob", "no reference"],
    )
    def test_a_send_the_log_cannot_give_back_refuses_the_resume_and_frees_the_lock(
        self, tmp_path: Path, forged: dict[str, Any]
    ) -> None:
        """A forged line is refused, never queued as it stands. Kills: a rebuild that skips
        the check ``notify`` makes, a resume that keeps the lock after the refusal."""
        with EventLog(tmp_path) as log:
            api = _api(log)
            cid, _ = api.start_conversation()
            api.notify(cid, "paid")
            api.detach(cid)
            (send,) = _of(log, cid, EventType.NOTICE_SEND)
            fields = {k: send[k] for k in ("notice", "source", "payload_ref")}
            log.append(cid, EventType.NOTICE_SEND, **{**fields, **forged})
            log.release(cid)
            resumer = _api(log)
            with pytest.raises(LogCorruptError):
                resumer.resume(cid)
            assert not log.has_writer(cid) and cid not in resumer.conversation_stacks
            resumer.close()


class TestAnAppendThatNeverReopens:
    """Review R11 (D-045): ``EventLog.append(..., held=True)`` is the check and the append in one
    step against ``release``."""

    _FIELDS: ClassVar[dict[str, Any]] = {"notice": "x", "send_seq": 1, "state": "s"}

    def test_a_released_id_is_refused_and_no_writer_is_opened(
        self, tmp_path: Path
    ) -> None:
        from fsm_llm.runtime.events import LogReleasedError

        with EventLog(tmp_path) as log:
            log.append("c1", EventType.NOTICE_DELIVER, **self._FIELDS)
            log.release("c1")
            before = (tmp_path / "logs" / "c1.jsonl").read_bytes()
            with pytest.raises(LogReleasedError):
                log.append("c1", EventType.NOTICE_DELIVER, held=True, **self._FIELDS)
            assert not log.has_writer("c1")
            assert (tmp_path / "logs" / "c1.jsonl").read_bytes() == before
            log.append(
                "c1", EventType.NOTICE_DELIVER, **self._FIELDS
            )  # a plain one re-opens
            assert log.has_writer("c1")

    def test_a_held_id_appends_even_when_its_idle_writer_was_evicted(
        self, tmp_path: Path
    ) -> None:
        """Green on the parent by design (there ``held`` is only a field). Kills: a ``held`` that
        refuses an id whose idle writer the bound closed (it is still held: the lock is gone,
        the id is live)."""
        with EventLog(tmp_path, max_open_writers=1) as log:
            first = log.append("c1", EventType.NOTICE_DELIVER, **self._FIELDS)
            log.append(
                "c2", EventType.NOTICE_DELIVER, **self._FIELDS
            )  # evicts c1's writer
            assert log.open_writer_count() == 1 and log.has_writer("c1")
            seq = log.append("c1", EventType.NOTICE_DELIVER, held=True, **self._FIELDS)
            assert seq == first + 1

    def test_a_rebuilt_inbox_over_the_cap_keeps_every_notice_and_refuses_new_ones(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Review R14 (D-047). Lines that cancelled ``anotify`` calls left can put the rebuilt
        inbox over ``MAX_NOTICE_INBOX``: none is dropped, and ``notify`` refuses new notices until
        it is under the cap. Green on the parent by design. Kills: a rebuild that cuts the inbox
        (an accepted notice would be lost)."""
        from fsm_llm.engine.api import notices as notices_module

        monkeypatch.setattr(notices_module, "MAX_NOTICE_INBOX", 3)
        with EventLog(tmp_path) as log:
            api = _api(log)
            cid, _ = api.start_conversation()
            for number in range(3):
                api.notify(cid, "later", number)
            first = _of(log, cid, EventType.NOTICE_SEND)[0]
            fields = {
                k: first[k]
                for k in ("notice", "source", "payload_ref", "payload_chars")
            }
            for _ in range(2):  # the lines two cancelled notifies left
                log.append(cid, EventType.NOTICE_SEND, frame=0, **fields)
            api.detach(cid)
            api.close()
        with EventLog(tmp_path) as log:
            api = _api(log)
            api.resume(cid)
            assert len(api._inbox[cid]) == 5  # none dropped
            with pytest.raises(FSMError, match="full"):
                api.notify(cid, "later", 9)
            api.close()


class TestPrivacy:
    def test_a_shape_log_writes_names_and_sizes_and_no_payload(
        self, tmp_path: Path
    ) -> None:
        """Kills: a payload blob (or the payload inline) at level ``shape``."""
        with EventLog(tmp_path, privacy="shape") as log:
            api = _api(log)
            cid, _ = api.start_conversation()
            api.notify(
                cid, "paid", {"receipt": "TEXT-OF-THE-PAYLOAD"}, correlation="CC9"
            )
            api.advance(cid)
            assert _record(api, cid)["status"] == "ok"
            for kind in (EventType.NOTICE_SEND, EventType.NOTICE_DELIVER):
                (event,) = _of(log, cid, kind)
                assert set(event) - _ENVELOPE == SHAPE_FIELDS[kind], kind
            api.close()
        assert not (tmp_path / "blobs").exists()
        data = tree_bytes(tmp_path)
        assert b"TEXT-OF-THE-PAYLOAD" not in data and b"CC9" not in data

    def test_a_secret_looking_entry_of_a_payload_is_redacted_on_disk(
        self, tmp_path: Path
    ) -> None:
        """The payload blob goes through the filter of a context value. Kills: a raw blob."""
        secret = "sk-proj-ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789abcd"
        with EventLog(tmp_path) as log:
            api = _api(log)
            cid, _ = api.start_conversation()
            api.notify(cid, "paid", {"api_key": secret, "receipt": "R-6"})
            api.detach(cid)  # not delivered: the send blob is the only copy on disk
            (send,) = _of(log, cid, EventType.NOTICE_SEND)
            kept = log.get_json(send["payload_ref"])["payload"]
        assert kept["receipt"] == "R-6" and kept["api_key"] != secret
        assert secret.encode() not in tree_bytes(tmp_path)

    def test_the_redaction_hook_is_handed_the_notice_as_a_delta(
        self, tmp_path: Path
    ) -> None:
        seen: list[tuple[RedactionKind, Any]] = []

        def hook(kind: RedactionKind, value: Any) -> Any:
            seen.append((kind, value))
            return value

        with EventLog(tmp_path, redact=hook) as log:
            api = _api(log)
            cid, _ = api.start_conversation()
            seen.clear()
            api.notify(cid, "paid", [1, 2], correlation="c")
            assert seen == [
                (RedactionKind.DELTA, {"payload": [1, 2], "correlation": "c"})
            ]
            api.close()


class TestTheLogOff:
    def test_a_log_off_notify_queues_a_takeable_entry_at_once(self) -> None:
        """Kills: a notice that stays pending for a send the log-off API never writes."""
        api = _api(None)
        cid, _ = api.start_conversation()
        api.notify(cid, "paid", {"receipt": "R-7"})
        assert _queued(api, cid) == [("paid", None)]
        api.advance(cid)
        assert api.get_data(cid)["receipt"] == "R-7"
        api.close()

    def test_a_log_off_api_under_another_logs_scope_writes_nothing_there(
        self, tmp_path: Path
    ) -> None:
        """A tool or an executable may run a log-off API inside another tree's turn scope.
        Kills: a notice written through the scope instead of the API's own log. Green on the
        parent by design (it writes no notice at all): a guard of the mutant."""
        with EventLog(tmp_path) as outer:
            owner = _api(outer)
            outer_id, _ = owner.start_conversation()
            before = list(outer.read(outer_id))
            api = _api(None)
            cid, _ = api.start_conversation()
            with activate(TurnScope(outer, outer_id, 0)):
                api.notify(cid, "paid", {"receipt": "R-8"})
                api.advance(cid)
            assert api.get_data(cid)["receipt"] == "R-8"
            assert list(outer.read(outer_id)) == before
            assert outer.conversation_ids() == [outer_id]
            api.close()
            owner.close()


def _twice() -> dict[str, Any]:
    """``first`` waits for ``a``, then ``second`` for ``b`` (each with its own result key)."""

    def hold(sid: str, notice: str, after: str) -> dict[str, Any]:
        key = f"{notice}_result"
        status = {"var": f"{key}.status"}
        return kc._state(
            sid,
            wait={
                "notice": notice,
                "on_failure": "sorry",
                "result_key": key,
                "returns": {f"{notice}_got": "value"},
            },
            transitions=[
                kc._go(
                    after, priority=1, conditions=kc._when(key, {"==": [status, "ok"]})
                ),
                kc._go(
                    "sorry",
                    priority=2,
                    conditions=kc._when(key, {"in": [status, ["failed", "aborted"]]}),
                ),
            ],
        )

    return kc._fsm(
        "Twice", "start", kc._state("start", transitions=[kc._go("first")]),
        hold("first", "a", "second"), hold("second", "b", "done"),
        kc._state("done"), kc._state("sorry"),
    )  # fmt: skip


def _executable(fsm: dict[str, Any], outputs: tuple[str, ...]) -> GraphExecutable:
    exe = ExecutableRegistry().add_document(_doc(fsm=fsm, inputs=(), outputs=outputs))
    assert isinstance(exe, GraphExecutable)
    return exe


def _context(log: EventLog) -> RunContext:
    return RunContext(llm_interface=ScriptedLLM(default_response="r"), event_log=log)


class TestAnExecutableRun:
    def test_a_notice_queued_for_a_later_wait_is_taken_by_the_resumed_run(
        self, tmp_path: Path
    ) -> None:
        """The run detaches at ``first``; a host on another log object takes it back, sends
        ``b`` (queued: ``first`` waits for ``a``) and ``a`` (taken at once), and lets go; the
        resumed run takes ``b`` from the rebuilt inbox and ends. Kills: an inbox that dies
        with the host's API (the leg would stop at ``second``)."""
        exe = _executable(_twice(), ("a_got", "b_got"))
        with EventLog(tmp_path) as log:
            first = exe.run({}, context=_context(log))
        assert (first.status, first.reason) == (Status.RUNNING, Reason.AWAITING_NOTICE)
        handle = first.handle
        assert handle is not None
        with EventLog(tmp_path) as log:
            host = _api(log, _twice())
            host.resume(handle)
            host.notify(handle, "b", {"n": 2})
            host.notify(handle, "a", {"n": 1})
            assert _record(host, handle, "a_result")["status"] == "ok"
            assert [n for n, _ in _queued(host, handle)] == ["b"]
            host.detach(handle)
            host.close()
        with EventLog(tmp_path) as log:
            leg = exe.resume(handle, context=_context(log))
            assert (leg.status, leg.outputs) == (
                Status.OK,
                {"a_got": {"n": 1}, "b_got": {"n": 2}},
            )
            sends = _of(log, handle, EventType.NOTICE_SEND)
            delivers = _of(log, handle, EventType.NOTICE_DELIVER)
            assert sorted(d["send_seq"] for d in delivers) == [s["seq"] for s in sends]
            assert run_marks(log.read(handle))[1] is not None  # the run ended


def _sweep_play(log: EventLog) -> RunResult:
    """A resumable run whose host sends ``paid`` before the first step (the ``setup`` seam),
    so one root log holds ``run/start``, ``notice/send``, ``notice/deliver`` and ``run/end``."""
    sent: list[bool] = []

    def setup(api: API) -> Any:
        def hook(conversation_id: str, step: int) -> None:
            if not sent:
                sent.append(True)
                api.notify(conversation_id, "paid", {"receipt": "R-9"})

        return hook

    return (
        _executable(_fsm(), ("receipt",))
        .instantiate()
        .run({}, context=_context(log), setup=setup, resumable=True)
    )


def _golden(root: Path) -> list[dict[str, Any]]:
    """The events of the uncrashed sweep run (the parity file reads its types too)."""
    crash = _Crash(None)
    with EventLog(root) as log, mock.patch.object(jsonl, "_write", crash):
        result = _sweep_play(log)
        assert result.status is Status.OK and result.handle is not None
        events = list(log.read(result.handle))
    assert len(events) == crash.writes  # one write is one event
    return events


def _die_after(root: Path, survive: int, torn: bool) -> str:
    crash = _Crash(survive, torn)
    with EventLog(root) as log, mock.patch.object(jsonl, "_write", crash):
        with pytest.raises(_Dead):
            _sweep_play(log)
    assert crash.dead
    with EventLog(root) as reopened:
        (cid,) = reopened.conversation_ids()
    return cid


def _check_death(
    root: Path, golden: list[dict[str, Any]], survive: int, torn: bool
) -> str:
    """What one death offset gives back; returns ``at_least_once`` for the one offset where the
    record is final and its notice comes back, ``lost`` where the send was never durable."""
    cid = _die_after(root, survive, torn)
    where = f"death at event {survive + 1} (torn={torn})"
    with EventLog(root) as log:
        prefix = list(log.read(cid))
        assert [e["type"] for e in prefix] == [e["type"] for e in golden[:survive]], (
            where
        )
        sent = [e["seq"] for e in prefix if e["type"] == "notice/send"]
        taken = {e["send_seq"] for e in prefix if e["type"] == "notice/deliver"}
        llm = ScriptedLLM([])
        api = API.from_definition(_fsm(), llm_interface=llm, event_log=log)
        record = None
        if fold_stack(iter(prefix), log.get_json) is None:
            with pytest.raises(FSMError):
                api.resume(cid)
            inbox: list[Any] = []
        else:
            api.resume(cid)
            inbox = [e["seq"] for e in api._inbox.get(cid) or ()]
            record = _record(api, cid)
            api.detach(cid)
        api.close()
        assert inbox == [s for s in sent if s not in taken], (
            where
        )  # never lost, never twice
        assert llm.call_history == [], where  # a resume calls no model
        if run_marks(prefix)[0] is None:  # the run never started: nothing to resume
            with pytest.raises(ExecutableError):
                _executable(_fsm(), ("receipt",)).resume(cid, context=_context(log))
            return "unstarted"
        leg = _executable(_fsm(), ("receipt",)).resume(cid, context=_context(log))
        if not sent:  # notify died inside its send: the notice was never accepted
            assert (leg.status, leg.reason) == (
                Status.RUNNING,
                Reason.AWAITING_NOTICE,
            ), where
            return "lost"
        # an accepted notice is never lost: every leg ends with its payload
        assert (leg.status, leg.outputs) == (Status.OK, {"receipt": "R-9"}), where
        if record is not None and record.get("status") == "ok" and inbox:
            return "at_least_once"
        return "kept"


class TestEveryDeathOffset:
    @pytest.mark.parametrize("torn", [False, True], ids=["whole", "torn"])
    def test_a_run_that_sends_and_takes_a_notice_dies_at_every_event(
        self, tmp_path: Path, torn: bool
    ) -> None:
        """Kills: a deliver written before its record (the notice would be lost at the offset
        between them), a fold that ignores the delivers, a resume that does not rebuild the
        inbox, a send taken before it is durable."""
        golden = _golden(tmp_path / "golden")
        types = [e["type"] for e in golden]
        # non-vacuity: the run holds what the sweep claims to cover, in this order
        wanted = ["run/start", "notice/send", "notice/deliver", "run/end"]
        assert [t for t in types if t in wanted] == wanted
        outcomes = [
            _check_death(tmp_path / f"k{k}", golden, k, torn)
            for k in range(len(golden))
        ]
        # exactly one offset delivers again: between the final record and its deliver
        assert outcomes.count("at_least_once") == 1
        assert outcomes[types.index("notice/deliver")] == "at_least_once"
        assert outcomes[types.index("notice/send")] == "lost"
        assert outcomes[types.index("run/start")] == "unstarted"
        assert (
            outcomes[types.index("run/end")] == "kept"
        )  # a body that ended, closed by the leg


def _pair() -> dict[str, Any]:
    """``hold`` waits for ``a`` and ``b`` (mode ``all``) and returns the list as ``got``."""
    return _several_definition(notices=["a", "b"], returns={"got": "value"})


def _pair_exe() -> GraphExecutable:
    return _executable(_pair(), ("got",))


def _pair_play(log: EventLog) -> RunResult:
    """Two legs of a resumable run over one log. Leg 1: the host sends ``a`` before the first
    step, the wait takes it (the ``running`` record holds it) and the run stops, open. Leg 2: a
    host on the log takes the run back, sends ``b`` (the record turns ``ok``) and lets go; the
    executable runs on to its end. Every write is one event of the golden."""
    sent: list[bool] = []

    def setup(api: API) -> Any:
        def hook(conversation_id: str, step: int) -> None:
            if not sent:
                sent.append(True)
                api.notify(conversation_id, "a", {"n": 1})

        return hook

    first = (
        _pair_exe()
        .instantiate()
        .run({}, context=_context(log), setup=setup, resumable=True)
    )
    assert (first.status, first.reason) == (Status.RUNNING, Reason.AWAITING_NOTICE)
    handle = first.handle
    assert handle is not None
    host = _api(log, _pair())
    host.resume(handle)
    host.notify(handle, "b", {"n": 2})
    host.detach(handle)
    host.close()
    return _pair_exe().resume(handle, context=_context(log))


def _pair_golden(root: Path) -> list[dict[str, Any]]:
    crash = _Crash(None)
    with EventLog(root) as log, mock.patch.object(jsonl, "_write", crash):
        result = _pair_play(log)
        assert result.status is Status.OK and result.handle is not None
        assert result.outputs == {
            "got": [
                {"notice": "a", "payload": {"n": 1}},
                {"notice": "b", "payload": {"n": 2}},
            ]
        }
        events = list(log.read(result.handle))
    assert len(events) == crash.writes
    return events


def _check_pair_death(
    root: Path, golden: list[dict[str, Any]], survive: int, torn: bool
) -> str:
    """Kill the two-leg run after *survive* events, recover as a host does and finish the run:
    never a lost notice, never a duplicate entry. Returns ``unstarted``, ``kept`` (every send
    delivered at the end) or ``at_least_once`` (the one send a final record left undelivered)."""
    crash = _Crash(survive, torn)
    with EventLog(root) as log, mock.patch.object(jsonl, "_write", crash):
        with pytest.raises(_Dead):
            _pair_play(log)
    assert crash.dead
    where = f"death at event {survive + 1} (torn={torn})"
    with EventLog(root) as log:
        (cid,) = log.conversation_ids()
        prefix = list(log.read(cid))
        assert [e["type"] for e in prefix] == [e["type"] for e in golden[:survive]], (
            where
        )
        if run_marks(prefix)[0] is None:  # the run never started: nothing to resume
            with pytest.raises(ExecutableError):
                _pair_exe().resume(cid, context=_context(log))
            return "unstarted"
        sent = [e for e in prefix if e["type"] == "notice/send"]
        taken = {e["send_seq"] for e in prefix if e["type"] == "notice/deliver"}
        llm = ScriptedLLM([])
        api = API.from_definition(_pair(), llm_interface=llm, event_log=log)
        api.resume(cid)
        inbox = [e["seq"] for e in api._inbox.get(cid) or ()]
        before = _record(api, cid)
        assert inbox == [e["seq"] for e in sent if e["seq"] not in taken], where
        assert llm.call_history == [], where  # a resume calls no model
        for name, payload in (("a", {"n": 1}), ("b", {"n": 2})):
            if name not in {e["notice"] for e in sent}:
                api.notify(
                    cid, name, payload
                )  # a send that was never durable: sent again
        api.detach(cid)
        api.close()
        leg = _pair_exe().resume(cid, context=_context(log))
        assert leg.status is Status.OK, where
        got = (leg.outputs or {})["got"]
        assert sorted(e["notice"] for e in got) == ["a", "b"], (
            where
        )  # each exactly once
        assert {e["notice"]: e["payload"] for e in got} == {
            "a": {"n": 1},
            "b": {"n": 2},
        }, where
        sends = _of(log, cid, EventType.NOTICE_SEND)
        delivered = {d["send_seq"] for d in _of(log, cid, EventType.NOTICE_DELIVER)}
        residual = [s["seq"] for s in sends if s["seq"] not in delivered]
        if before is None or before["status"] == "running":
            # a send the record already holds (or one still to be taken) is delivered by the leg
            assert residual == [], where
            return "kept"
        assert len(residual) <= 1, where
        return "at_least_once" if residual else "kept"


class TestEveryDeathOffsetOfASeveralNoticeWait:
    @pytest.mark.parametrize("torn", [False, True], ids=["whole", "torn"])
    def test_a_two_notice_run_dies_at_every_event(
        self, tmp_path: Path, torn: bool
    ) -> None:
        """The sweep of a two-notice ``all`` wait over two legs: a partial record, then the final
        one. Kills: a deliver written before its record, a partial record that does not hold the
        arrival, a send a crash gave back that is collected twice (a duplicate entry) or never
        consumed (the offset between the partial record and its deliver would leave ``a``
        undelivered), a notice lost between its send and its record."""
        golden = _pair_golden(tmp_path / "golden")
        types = [e["type"] for e in golden]
        wanted = [
            "run/start",
            "notice/send",
            "notice/deliver",
            "notice/send",
            "notice/deliver",
            "run/end",
        ]
        wanted_at = [i for i, t in enumerate(types) if t in wanted]
        assert [
            types[i] for i in wanted_at
        ] == wanted  # non-vacuity: the order the sweep covers
        outcomes = [
            _check_pair_death(tmp_path / f"k{k}", golden, k, torn)
            for k in range(len(golden))
        ]
        # exactly one offset delivers again: between the final record and the deliver of ``b``
        assert outcomes.count("at_least_once") == 1
        assert outcomes[wanted_at[4]] == "at_least_once"
        # the offset between the partial record and the deliver of ``a`` leaves nothing behind
        assert outcomes[wanted_at[2]] == "kept"
        assert outcomes[wanted_at[0]] == "unstarted"


def test_the_fold_pairs_a_deliver_with_its_send_only() -> None:
    """``undelivered_notices`` reads ``send_seq`` and nothing else."""
    from fsm_llm.runtime.checkpoint import undelivered_notices

    events = [
        {"seq": 1, "type": "notice/send", "notice": "a"},
        {"seq": 2, "type": "notice/send", "notice": "a"},
        {"seq": 3, "type": "notice/deliver", "notice": "a", "send_seq": 2},
        {"seq": 4, "type": "notice/deliver", "notice": "b", "send_seq": 9},
        {"seq": 5, "type": "notice/send", "notice": "b"},
    ]
    assert [e["seq"] for e in undelivered_notices(events)] == [1, 5]


class TestTheLoopCensus:
    async def test_an_async_notify_writes_its_send_on_a_lane(
        self, tmp_path: Path
    ) -> None:
        """Kills: the send written inline on the loop (its blob and its fsync would block it)."""
        census, synchronous = Census(), Census()
        with EventLog(tmp_path / "a") as log, EventLog(tmp_path / "s") as sync_log:
            api = _api(log)
            cid, _ = await api.astart_conversation()
            census.loop_ident = threading.get_ident()
            with census.watching():
                await api.anotify(cid, "other", {"x": 1})
            assert dict(census.on_loop) == {}, dict(census.on_loop)
            other = _api(sync_log)
            other_id, _ = await asyncio.to_thread(other.start_conversation)
            with synchronous.watching():
                await asyncio.to_thread(other.notify, other_id, "other", {"x": 1})
            assert synchronous.total["fsync"] >= 1  # a vacuous census would count none
            assert census.durable() == synchronous.durable()
            api.close()
            other.close()
