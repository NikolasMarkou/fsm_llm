"""The EventLog of the runtime layer (plan 21e6f00d step 5): append, read, query, checkpoints.

Bytes, counts and orderings, never timing: ``ts`` comes from an injected clock and is never
asserted on for order (``seq`` is the order); fsyncs are counted through the module-level
``_write`` and ``_fsync`` of ``runtime.stores.jsonl``. Unverified until the Windows run: the
behaviour of the files under a real Windows file system (the lock and ``O_BINARY`` are
``stores.jsonl``'s, proven there).
"""

from __future__ import annotations

import ast
import copy
import json
from pathlib import Path
from typing import Any, ClassVar
from unittest.mock import patch

import pytest

from fsm_llm.runtime import log as log_module
from fsm_llm.runtime.checkpoint import is_checkpoint
from fsm_llm.runtime.constants import MAX_INLINE_BYTES
from fsm_llm.runtime.events import (
    EventPayloadError,
    LogCorruptError,
    LogLockedError,
    LogWriteError,
)
from fsm_llm.runtime.filtering import filter_context
from fsm_llm.runtime.log import EventLog, warn_on_failure
from fsm_llm.runtime.stores import jsonl
from tests.conftest import EveryReadLater
from tests.test_fsm_llm.event_log_support import (
    _Dead,
    tree_bytes,
    tree_files,
)

SECRET_KEY = "sk-live-0123456789abcdefghijklmnopqrstuv"
SECRET_PASSWORD = "hunter2-correct-horse-battery"
SECRET_TOKEN = "tok_live_9876543210zyxwvutsrqponmlkj"


def _types(events: Any) -> list[str]:
    return [event["type"] for event in events]


@pytest.fixture
def trace(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """Record every write (with its event type) and every fsync of the JSONL writer."""
    steps: list[tuple[str, str]] = []
    real_write = jsonl._write

    def write(fd: int, data: Any) -> int:
        for line in bytes(data).split(b"\n")[:-1]:
            steps.append(("write", json.loads(line)["type"]))
        return real_write(fd, data)

    def fsync(fd: int) -> None:
        steps.append(("fsync", ""))

    monkeypatch.setattr(jsonl, "_write", write)
    monkeypatch.setattr(jsonl, "_fsync", fsync)
    return steps


class TestAppend:
    def test_a_closed_log_refuses_and_release_lets_an_id_reopen(
        self, log: EventLog
    ) -> None:
        log.append("c1", "turn/start")
        log.release("c1")
        assert (
            log.append("c1", "turn/end") == 2
        )  # reopened: seq continues from the file
        log.close()
        log.close()
        with pytest.raises(LogWriteError):
            log.append("c1", "turn/start")

    def test_a_second_log_on_one_directory_refuses_the_second_writer(
        self, log: EventLog
    ) -> None:
        log.append("c1", "turn/start")
        with EventLog(log.root) as other:
            with pytest.raises(LogLockedError):
                other.append("c1", "turn/start")
            assert other.append("c2", "turn/start") == 1  # another tree is free

    def test_close_releases_every_lock_so_another_log_can_take_the_id(
        self, log: EventLog
    ) -> None:
        log.append("c1", "turn/start")
        log.append("c2", "turn/start")
        log.close()
        with EventLog(log.root) as other:
            assert (other.append("c1", "turn/end"), other.append("c2", "turn/end")) == (
                2,
                2,
            )


class TestClock:
    def test_ts_comes_from_the_module_level_clock(
        self, log: EventLog, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(log_module, "time", EveryReadLater(start=0.0, step=1.0))
        for _ in range(3):
            log.append("c1", "turn/start")
        stamps = [e["ts"] for e in log.read("c1")]
        assert stamps == [
            "1970-01-01T00:00:01.000Z",
            "1970-01-01T00:00:02.000Z",
            "1970-01-01T00:00:03.000Z",
        ]


class TestReadAndQuery:
    @pytest.fixture
    def filled(self, log: EventLog) -> EventLog:
        plan = [
            ("turn/start", 0),
            ("llm/request", 0),
            ("llm/response", 0),
            ("stack/push", 0),
            ("llm/request", 1),
            ("llm/response", 1),
            ("stack/pop", 0),
            ("turn/end", 0),
        ]
        for n, (kind, frame) in enumerate(plan, start=1):
            log.append("c1", kind, frame=frame, n=n)
        return log

    def test_read_since_seq_and_an_unknown_type_and_an_unknown_id(
        self, filled: EventLog
    ) -> None:
        assert [e["seq"] for e in filled.read("c1", since_seq=6)] == [7, 8]
        with pytest.raises(ValueError, match="event type"):
            list(filled.query("c1", types=["llm_request"]))
        assert list(filled.read("nobody")) == []

    def test_a_damaged_middle_line_raises_and_the_reader_repairs_nothing(
        self, log: EventLog
    ) -> None:
        log.append("c1", "turn/start")
        log.append("c1", "turn/end")
        path = log.root / "logs" / "c1.jsonl"
        lines = path.read_bytes().split(b"\n")
        damaged = b"\n".join([b"{not json", lines[1], b""])
        path.write_bytes(damaged)
        with pytest.raises(LogCorruptError):
            list(log.read("c1"))
        assert path.read_bytes() == damaged


class TestFsyncPolicy:
    def test_is_checkpoint_refuses_a_type_outside_the_vocabulary(self) -> None:
        with pytest.raises(ValueError):
            is_checkpoint("llm_request", {})


class TestFailClosed:
    def test_a_failing_checkpoint_raises_and_every_later_append_refuses(
        self, log: EventLog, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def broken(fd: int) -> None:
            raise OSError(5, "disk gone")

        monkeypatch.setattr(jsonl, "_fsync", broken)
        called: list[str] = []
        with pytest.raises(LogWriteError):
            log.append("c1", "llm/request")
            called.append(
                "the model call"
            )  # never reached: this is what fail closed means
        assert called == []
        with pytest.raises(LogWriteError):
            log.append("c1", "transition")  # poisoned: even a non-checkpoint refuses
        assert [e["type"] for e in log.read("c1")] == [
            "llm/request"
        ]  # written, never acknowledged

    def test_a_failing_tool_checkpoint_never_runs_the_tool(
        self, log: EventLog, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def broken(fd: int, data: Any) -> int:
            raise OSError(28, "no space")

        monkeypatch.setattr(jsonl, "_write", broken)
        ran: list[int] = []
        with pytest.raises(LogWriteError):
            with log.tool_call("c1", name="w", call_id="1", arguments={}):
                ran.append(1)
        assert ran == []


class TestToolCall:
    def test_a_failing_body_records_the_type_name_only_and_reraises(
        self, log: EventLog
    ) -> None:
        with pytest.raises(ValueError, match="private-detail"):
            with log.tool_call("c1", name="w", call_id="k1", arguments={}):
                raise ValueError("private-detail")
        result = list(log.read("c1"))[-1]
        assert (result["status"], result["error_type"]) == ("failed", "ValueError")
        assert b"private-detail" not in tree_bytes(log.root)
        assert log.unknown_tool_calls("c1") == []

    def test_secret_arguments_are_redacted_and_large_ones_become_a_blob(
        self, log: EventLog
    ) -> None:
        with log.tool_call(
            "c1", name="w", call_id="a", arguments={"api_key": SECRET_KEY, "q": "x"}
        ):
            pass
        big = {"text": "y" * (MAX_INLINE_BYTES + 1), "password": SECRET_PASSWORD}
        with log.tool_call("c1", name="w", call_id="b", arguments=big):
            pass
        first, _, second, _ = list(log.read("c1"))
        assert first["arguments"] == {"api_key": "<redacted>", "q": "x"}
        assert "arguments" not in second
        stored = log.get_json(second["arguments_ref"])
        assert (
            stored["password"] == "<redacted>"
            and len(stored["text"]) > MAX_INLINE_BYTES
        )
        data = tree_bytes(log.root)
        assert SECRET_KEY.encode() not in data and SECRET_PASSWORD.encode() not in data


class TestAppendHelpers:
    def test_warn_on_failure_swallows_an_exception_and_names_its_type_only(
        self,
    ) -> None:
        with patch.object(log_module, "logger") as logger:
            with warn_on_failure("turn/end"):
                raise RuntimeError("PRIVATE detail")
        text = logger.warning.call_args[0][0]
        assert "turn/end" in text and "RuntimeError" in text and "PRIVATE" not in text
        with pytest.raises(_Dead), warn_on_failure("turn/end"):
            raise _Dead  # an interrupt or a vanished process is never swallowed


class TestSecretFilter:
    CONTEXT: ClassVar[dict[str, Any]] = {
        "api_key": SECRET_KEY,
        "password": SECRET_PASSWORD,
        "user": {"token": SECRET_TOKEN, "name": "ada"},
        "history": [{"role": "user", "secret": SECRET_PASSWORD}],
        "city": "Paris",
        "_approval_granted": "grant-1",
        "system_note": "n",
        "__dunder": 1,
        "nested": {"_hidden": "h", "ok": 1},
    }

    def test_no_secret_reaches_a_log_or_a_blob_and_public_values_do(
        self, log: EventLog
    ) -> None:
        safe = filter_context(self.CONTEXT)
        log.append("c1", "context/record", delta=safe)
        log.put_json(safe)
        data = tree_bytes(log.root)
        for secret in (SECRET_KEY, SECRET_PASSWORD, SECRET_TOKEN):
            assert secret.encode() not in data
        assert b"Paris" in data and b"<redacted>" in data  # not vacuous: it did write
        assert safe["api_key"] == "<redacted>"
        assert safe["user"] == {"token": "<redacted>", "name": "ada"}

    def test_the_input_is_never_mutated_and_a_non_mapping_is_refused(self) -> None:
        context = copy.deepcopy(self.CONTEXT)
        filter_context(context, keep_internal=["_approval_granted"])
        assert context == self.CONTEXT
        with pytest.raises(TypeError):
            filter_context([("a", 1)])  # type: ignore[arg-type]

    def test_a_transcripts_tool_call_arguments_text_is_redacted_when_it_holds_a_secret(
        self,
    ) -> None:
        def calls(arguments: str) -> list[dict[str, Any]]:
            function = {"name": "login", "arguments": arguments}
            call = {"id": "1", "type": "function", "function": function}
            return [{"role": "assistant", "tool_calls": [call]}]

        secret = json.dumps(
            {"user": "a", "password": SECRET_PASSWORD, "opts": {"api_key": SECRET_KEY}}
        )
        plain, broken = json.dumps({"user": "a", "n": 1}, indent=1), "not json {"
        transcripts = {"_s": calls(secret), "_p": calls(plain), "_b": calls(broken)}
        safe = filter_context(transcripts, keep_internal=list(transcripts))
        text = safe["_s"][0]["tool_calls"][0]["function"]["arguments"]
        redacted = {
            "user": "a",
            "password": "<redacted>",
            "opts": {"api_key": "<redacted>"},
        }
        assert json.loads(text) == redacted
        assert SECRET_PASSWORD not in json.dumps(safe) and SECRET_KEY not in json.dumps(
            safe
        )
        assert safe["_p"] == calls(plain) and safe["_b"] == calls(broken)  # untouched


class TestBlobs:
    def test_a_blob_that_is_not_json_or_is_too_deep_is_corruption(
        self, log: EventLog
    ) -> None:
        with pytest.raises(LogCorruptError):
            log.get_json(log.put_blob(b"\xff not json"))
        for depth in (
            40,
            100_000,
        ):  # valid JSON: past the cap, and past any parser's recursion
            deep = b"[" * depth + b"]" * depth
            with pytest.raises(LogCorruptError):
                log.get_json(log.put_blob(deep))


def _reads_every_file(source: str) -> list[int]:
    """Line numbers of comprehensions that read file content over ``rglob("*")``."""

    def calls(node: ast.AST, attrs: set[str]) -> list[ast.Call]:
        return [
            n
            for n in ast.walk(node)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr in attrs
        ]

    found: list[int] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            continue
        every = [
            c
            for gen in node.generators
            for c in calls(gen.iter, {"rglob"})
            if c.args and isinstance(c.args[0], ast.Constant) and c.args[0].value == "*"
        ]
        if every and calls(node.elt, {"read_bytes", "read_text"}):
            found.append(node.lineno)
    return found


class TestTheTestsNeverReadALockFile:
    """Windows refuses a read of a byte-range-locked file, even in the process that holds the
    lock (CI run 44121497599: nine tests failed on it), so a test reads a log tree through
    ``tree_bytes`` / ``tree_files`` only, which skip the ``*.lock`` files."""

    def test_tree_bytes_skips_a_lock_file_that_cannot_be_read(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        (tmp_path / "logs").mkdir()
        (tmp_path / "logs" / "c1.jsonl").write_bytes(b"line\n")
        (tmp_path / "logs" / "c1.lock").write_bytes(b"\x00")
        (tmp_path / "blobs").mkdir()
        (tmp_path / "blobs" / "ab").write_bytes(b"blob")
        real = Path.read_bytes

        def read_bytes(self: Path) -> bytes:
            if self.name.endswith(".lock"):
                raise PermissionError(13, "simulated: a byte range is locked")
            return real(self)

        monkeypatch.setattr(Path, "read_bytes", read_bytes)
        assert tree_bytes(tmp_path) == b"blob" + b"line\n"  # sorted by path
        assert [p.name for p in tree_files(tmp_path)] == ["ab", "c1.jsonl"]
        with pytest.raises(PermissionError):  # the stand-in is a real trap
            (tmp_path / "logs" / "c1.lock").read_bytes()

    def test_an_empty_or_missing_tree_is_empty_bytes(self, tmp_path: Path) -> None:
        assert tree_bytes(tmp_path) == b"" == tree_bytes(tmp_path / "missing")


def _nest(depth: int) -> dict[str, Any]:
    value: Any = 1
    for _ in range(depth):
        value = {"a": value}
    return value  # type: ignore[no-any-return]


def _depth_and_leaf(value: Any) -> tuple[int, Any]:
    depth = 0
    while isinstance(value, dict):
        depth, value = depth + 1, value["a"]
    return depth, value


class TestAHookThatDeepensToolArguments:
    """D4 (runtime audit 2.1): a hook output of depth 31 or 32 was cut to ``<truncated:depth>``
    when it fit inline, and kept whole when it was big enough for a blob. The inline form is
    only for what an event field can hold whole; the rest takes the blob path, intact."""

    @staticmethod
    def _call(tmp_path: Path, depth: int) -> tuple[EventLog, dict[str, Any]]:
        log = EventLog(tmp_path / "deep", redact=lambda kind, value: _nest(depth))
        with log.tool_call("c1", name="t", call_id="k1", arguments={"q": 1}):
            pass
        (event,) = [e for e in log.read("c1") if e["type"] == "tool/call"]
        return log, event

    def test_depth_33_is_refused_and_the_body_never_runs(self, tmp_path: Path) -> None:
        with EventLog(tmp_path / "deep", redact=lambda kind, value: _nest(33)) as log:
            with pytest.raises(EventPayloadError):
                with log.tool_call("c1", name="t", call_id="k1", arguments={"q": 1}):
                    pytest.fail("the body must not run")


class TestAnEmptyBatchCreatesNothing:
    """D4 (runtime audit 1.5): ``nothing is created until something is written``."""

    def test_an_empty_batch_makes_no_file_and_no_writer(self, log: EventLog) -> None:
        assert log.append_batch("c1", []) == []
        assert not log.has_writer("c1")
        assert not (log.root / "logs").exists()
        assert log.conversation_ids() == []

    def test_an_empty_batch_does_not_take_the_lock_of_a_second_log(
        self, log: EventLog, tmp_path: Path
    ) -> None:
        log.append_batch("c1", [])
        with EventLog(
            log.root
        ) as second:  # would be LogLockedError if the first took it
            assert second.append("c1", "turn/start") == 1

    def test_an_empty_batch_still_refuses_a_bad_id_and_checks_it_once(
        self, log: EventLog
    ) -> None:
        with pytest.raises(EventPayloadError):
            log.append_batch("Bad Id", [])
        with patch.object(
            log_module, "check_conversation_id", wraps=log_module.check_conversation_id
        ) as check:
            log.append_batch("c1", [])
        assert check.call_count == 1
