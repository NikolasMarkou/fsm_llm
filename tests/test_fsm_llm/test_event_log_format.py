"""The event log format: the vocabulary, the safe encoder and the rules of the runtime layer.

Plan 21e6f00d step 1. Everything here is about bytes and vocabulary, with no clock and no
file: one event is one ASCII line ending in one newline, a hostile value cannot make the
encoder or the decoder recurse, and a source scan keeps the banned file and JSON idioms out
of ``src/fsm_llm/runtime`` (every module, including those later steps add).
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from fsm_llm.core.definitions import FSMError
from fsm_llm.runtime import events
from fsm_llm.runtime.constants import (
    ENVELOPE_KEYS,
    MAX_EVENT_BYTES,
    MAX_INT_BITS,
    MAX_PAYLOAD_DEPTH,
)
from fsm_llm.runtime.events import (
    EventLogError,
    EventPayloadError,
    EventType,
    LogCorruptError,
    LogLockedError,
    LogWriteError,
    canonical_json,
    check_depth,
    decode_event,
    encode_event,
    to_jsonable,
)

RUNTIME_DIR = Path(__file__).resolve().parents[2] / "src" / "fsm_llm" / "runtime"

#: A literal copy of the types of roadmap row 1.1 (docs/2026_roadmap.md), in its order, then the
#: three run types of row E2.1 (declared by plan ace7a8c8 D-059), then the notice pair (plan
#: 9ee64bbc step 10, D-032). The wire strings are the contract; no count is pinned, the enum is
#: the source of every set below.
ROADMAP_TYPES = [
    "turn/start",
    "llm/request",
    "llm/response",
    "provider/error",
    "extraction",
    "extraction/miss",
    "intent/out_of_scope",
    "transition",
    "decision",
    "handler",
    "tool/call",
    "tool/result",
    "approval/request",
    "approval/outcome",
    "executor/start",
    "executor/result",
    "stack/push",
    "stack/pop",
    "context/record",
    "compaction/epoch",
    "turn/end",
    "executable/resolve",
    "run/start",
    "run/end",
    "notice/send",
    "notice/deliver",
]


def _envelope(**fields: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "v": 1,
        "seq": 1,
        "ts": "2026-11-17T10:00:00.000Z",
        "conversation_id": "c1",
        "frame": 0,
        "type": EventType.TURN_START,
    }
    base.update(fields)
    return base


def _deep_list(depth: int) -> list[Any]:
    """A list nested *depth* levels (depth 0 is None), built without recursion."""
    value: Any = None
    for _ in range(depth):
        value = [value]
    return value


class TestErrors:
    def test_the_family_roots_at_fsm_error(self) -> None:
        assert issubclass(EventLogError, FSMError)
        for sub in (LogCorruptError, LogLockedError, LogWriteError, EventPayloadError):
            assert issubclass(sub, EventLogError)
        assert not issubclass(EventLogError, RuntimeError)

    def test_an_error_carries_its_message_and_details(self) -> None:
        error = LogCorruptError("bad", details={"seq": 3})
        assert str(error) == "bad"
        assert error.details == {"seq": 3}


class TestEncoding:
    def test_non_finite_floats_and_unjsonable_leaves_are_refused(self) -> None:
        for value in (float("nan"), float("inf"), {1, 2}, b"raw", object()):
            with pytest.raises(EventPayloadError, match="not JSON serializable"):
                encode_event(_envelope(x=value))

    def test_a_missing_envelope_key_is_refused(self) -> None:
        for key in ENVELOPE_KEYS:
            envelope = _envelope()
            del envelope[key]
            with pytest.raises(EventPayloadError, match=key):
                encode_event(envelope)
        with pytest.raises(EventPayloadError):
            encode_event([1, 2])  # type: ignore[arg-type]

    def test_a_100000_deep_value_is_refused_without_recursion(self) -> None:
        deep = _deep_list(100_000)
        with pytest.raises(EventPayloadError, match="deeper"):
            encode_event(_envelope(x=deep))

    def test_a_cycle_is_refused(self) -> None:
        loop: list[Any] = []
        loop.append(loop)
        with pytest.raises(EventPayloadError):
            encode_event(_envelope(x=loop))


class TestDecoding:
    def test_a_line_over_the_cap_is_refused_before_json_loads(
        self, monkeypatch
    ) -> None:
        def boom(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("json.loads reached before the size check")

        monkeypatch.setattr(events.json, "loads", boom)
        with pytest.raises(LogCorruptError, match="byte cap"):
            decode_event(b"x" * (MAX_EVENT_BYTES + 1))
        with pytest.raises(LogCorruptError, match="byte cap"):
            decode_event(b"[" * 10_000_000)

    def test_a_10_mb_line_without_a_newline_is_refused_by_size(self) -> None:
        with pytest.raises(LogCorruptError, match="byte cap"):
            decode_event(b"{" + b" " * (10 * 1024 * 1024))

    def test_a_deep_line_within_the_byte_cap_is_corruption_not_a_crash(self) -> None:
        # 30,000 levels is 60,000 bytes, under the cap: Python 3.11 gives up in json.loads
        # (RecursionError), 3.14 and 3.15 parse it; both end as LogCorruptError.
        depth = 30_000
        head = (
            b'{"conversation_id":"c","frame":0,"seq":1,"ts":"t","type":"x","v":1,"x":'
        )
        line = head + b"[" * depth + b"]" * depth + b"}"
        assert len(line) < MAX_EVENT_BYTES
        with pytest.raises(LogCorruptError):
            decode_event(line)

    def test_a_line_just_over_the_depth_cap_is_corruption(self) -> None:
        head = (
            b'{"conversation_id":"c","frame":0,"seq":1,"ts":"t","type":"x","v":1,"x":'
        )
        ok = (
            head
            + b"[" * (MAX_PAYLOAD_DEPTH - 1)
            + b"]" * (MAX_PAYLOAD_DEPTH - 1)
            + b"}"
        )
        decode_event(ok)
        over = head + b"[" * MAX_PAYLOAD_DEPTH + b"]" * MAX_PAYLOAD_DEPTH + b"}"
        with pytest.raises(LogCorruptError, match="deeper"):
            decode_event(over)

    def test_memory_error_and_recursion_error_are_corruption(self, monkeypatch) -> None:
        for error in (MemoryError, RecursionError):

            def fail(*_args: Any, _error: type = error, **_kwargs: Any) -> Any:
                raise _error()

            monkeypatch.setattr(events.json, "loads", fail)
            with pytest.raises(LogCorruptError, match=error.__name__):
                decode_event(b"{}")

    def test_a_non_ascii_line_is_corruption(self) -> None:
        line = encode_event(_envelope(text="x")).replace(b'"x"', '"é"'.encode())
        with pytest.raises(LogCorruptError):
            decode_event(line)

    def test_a_missing_envelope_key_is_corruption(self) -> None:
        for key in ENVELOPE_KEYS:
            envelope = _envelope(type="x")
            del envelope[key]
            with pytest.raises(LogCorruptError, match=key):
                decode_event(json.dumps(envelope).encode())


class TestCheckDepth:
    def test_the_limit_is_exact_for_a_deep_list(self) -> None:
        assert check_depth(_deep_list(MAX_PAYLOAD_DEPTH))
        assert not check_depth(_deep_list(MAX_PAYLOAD_DEPTH + 1))
        assert not check_depth(_deep_list(100_000))


class TestToJsonable:
    def test_an_int_within_the_bound_stays_under_the_smallest_digit_limit(self) -> None:
        small, before = (1 << MAX_INT_BITS) - 1, sys.get_int_max_str_digits()
        sys.set_int_max_str_digits(640)  # the smallest limit Python accepts
        try:
            data = to_jsonable({"n": small, "t": True, "f": False})
            assert data == {"n": small, "t": True, "f": False}
            assert json.loads(canonical_json(data)) == data
        finally:
            sys.set_int_max_str_digits(before)
        assert to_jsonable(1 << MAX_INT_BITS) == f"<int:{MAX_INT_BITS + 1} bits>"


# ---------------------------------------------------------------------------------------------
# The source scan: banned idioms in every module of the runtime layer.
# ---------------------------------------------------------------------------------------------


def _violations(source: str) -> list[str]:
    """The banned idioms in *source* as ``"<line> <idiom>"`` strings (empty when clean).

    Banned in the runtime layer: ``indent=`` (``json.dumps`` of a deep value allocates
    gigabytes on 3.14 and 3.15), ``default=str`` (hides an object's ``str`` in the log),
    a text-mode builtin ``open`` (newline translation and the locale codec on Windows),
    ``Path.read_text`` and ``write_text`` (the same), ``splitlines`` (it splits on U+2028
    and U+0085, which would cut one event into three) and ``perf_counter``.
    """
    found: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.keyword):
            if node.arg == "indent":
                found.append(f"{node.value.lineno} indent=")
            if node.arg == "default" and (
                isinstance(node.value, ast.Name) and node.value.id == "str"
            ):
                found.append(f"{node.value.lineno} default=str")
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id == "open":
                mode: ast.expr | None = node.args[1] if len(node.args) > 1 else None
                for keyword in node.keywords:
                    if keyword.arg == "mode":
                        mode = keyword.value
                binary = (
                    isinstance(mode, ast.Constant)
                    and isinstance(mode.value, str)
                    and "b" in mode.value
                )
                if not binary:
                    found.append(f"{node.lineno} text-mode open")
        if isinstance(node, ast.Attribute) and node.attr in {
            "splitlines",
            "perf_counter",
            "read_text",
            "write_text",
        }:
            found.append(f"{node.lineno} {node.attr}")
    return found
