"""Usage as a projection (roadmap row 1.13, plan 5a6a1f80 step 9, D-014, D-015, D-027).

The meter of an interface is a ledger with a marker: ``reset_usage()`` moves the marker and keeps
the history, a mark survives it, and the ledger and the events of the log fold through ONE record
shape and ONE function (``fsm_llm.llm.usage.fold``). A reader picks one source, never the sum.
The provider is the patched ``fsm_llm.llm.providers.litellm.completion`` binding. Counts, never
timing.
"""

from __future__ import annotations

import copy
import importlib
from types import ModuleType
from typing import Any
from unittest.mock import patch

import pytest

from fsm_llm import API
from fsm_llm.core.definitions import (
    LLMResponseError,
    LLMUsage,
)
from fsm_llm.llm import LiteLLMInterface
from fsm_llm.llm.usage import (
    fold,
    ledger_mark,
    ledger_since,
)
from fsm_llm.runtime import EventLog, bind, llm_call
from tests.test_fsm_llm.event_log_support import _chunk, sync_stream
from tests.test_fsm_llm.event_log_support import greeting_request as _request
from tests.test_fsm_llm.event_log_support import usage_reply as _reply
from tests.test_fsm_llm.test_event_log_producers import _FSM, _script

ROOT = "root-1"
COMPLETION = "fsm_llm.llm.providers.litellm.completion"
_FIELDS = (
    "calls",
    "errors",
    "usage_missing",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
)


def projection() -> ModuleType:
    """``fsm_llm.runtime.usage``, imported on use (a missing module fails the test using it)."""
    return importlib.import_module("fsm_llm.runtime.usage")


def _llm() -> LiteLLMInterface:
    return LiteLLMInterface(model="gpt-4o", api_key="sk-unused")


def _events(log: EventLog, *types: str) -> list[dict[str, Any]]:
    return list(log.query(ROOT, types=types or None))


def _dump(usage: LLMUsage) -> dict[str, Any]:
    return usage.model_dump()


class TestOneRecordShapeAndOneFold:
    def test_an_empty_fold_is_no_usage(self):
        assert fold([]) == LLMUsage()


def _read_a_stream_that_is_cut(log: EventLog) -> LiteLLMInterface:
    """Read one streamed reply that raises half way, as the engine does (``stream_done`` in a
    ``finally``), through the event scope of ROOT."""

    def completion(**kwargs: Any) -> Any:
        def chunks() -> Any:
            yield _chunk("he")
            raise RuntimeError("cut")

        return chunks()

    llm, parts = _llm(), []
    with patch(COMPLETION, completion), bind(log, ROOT):
        with pytest.raises(LLMResponseError):
            with llm_call(llm, "response_stream", _request(), stream=True) as call:
                try:
                    for chunk in sync_stream(
                        call, llm.generate_response_stream(_request())
                    ):
                        parts.append(chunk)
                finally:
                    call.stream_done("".join(parts))
    return llm


class TestTheEventsWriteTokensInline:
    def test_a_stream_that_errors_marks_its_error_as_a_stream_and_writes_no_response(
        self, log
    ):
        _read_a_stream_that_is_cut(log)

        (error,) = _events(log, "provider/error")
        assert error["stream"] is True and not _events(log, "llm/response")

    def test_a_failed_call_that_is_not_a_stream_has_no_stream_field(self, log):
        def completion(**kwargs: Any) -> Any:
            raise RuntimeError("down")

        with patch(COMPLETION, completion), bind(log, ROOT):
            with pytest.raises(LLMResponseError):
                _llm().generate_response(_request())

        (error,) = _events(log, "provider/error")
        assert "stream" not in error


class TestTheProjectionOfEvents:
    def _event(self, kind: str, **fields: Any) -> dict[str, Any]:
        return {"type": kind, "call_type": "response_generation", **fields}

    def test_it_folds_responses_and_errors_and_skips_every_other_event(self):
        events = [
            {"type": "llm/request", "call_type": "response_generation"},
            self._event(
                "llm/response", prompt_tokens=5, completion_tokens=2, total_tokens=7
            ),
            self._event("provider/error", error_type="Down"),
            {"type": "turn/start"},
            self._event("llm/response", unrecorded=True),
            self._event("llm/response", call_type="field_extraction", prompt_tokens=1),
        ]

        got = projection().usage_from_events(events)

        assert (got.calls, got.errors, got.usage_missing) == (4, 1, 2)
        assert (got.prompt_tokens, got.completion_tokens, got.total_tokens) == (5, 2, 7)
        assert {k: v.calls for k, v in got.by_kind.items()} == {
            "generate": 3,
            "extract": 1,
        }

    def test_a_response_without_three_clean_integers_is_usage_missing(self, subtests):
        for tokens in [
            {"prompt_tokens": True, "completion_tokens": 1, "total_tokens": 2},
            {"prompt_tokens": -1, "completion_tokens": 1, "total_tokens": 0},
            {"prompt_tokens": "5", "completion_tokens": 1, "total_tokens": 6},
            {"prompt_tokens": 5, "completion_tokens": 1},
            {},
        ]:
            with subtests.test(tokens=tokens):
                got = projection().usage_from_events(
                    [self._event("llm/response", **tokens)]
                )

                assert (got.calls, got.usage_missing, got.total_tokens) == (1, 1, 0)

    def test_a_stream_flag_makes_the_kind_stream_for_a_response_and_an_error(self):
        events = [
            self._event("llm/response", stream=True),
            self._event("provider/error", stream=True),
            self._event("provider/error", stream=False),
        ]

        got = projection().usage_from_events(events)

        assert {k: (v.calls, v.errors) for k, v in got.by_kind.items()} == {
            "stream": (2, 1),
            "generate": (1, 1),
        }

    def test_it_never_reads_a_blob_so_a_missing_one_changes_nothing(self, log):
        with patch(COMPLETION, lambda **kw: _reply(prompt=3, completion=1)):
            with bind(log, ROOT):
                _llm().generate_response(_request())
        for path in (log.root / "blobs").rglob("*"):
            if path.is_file():
                path.unlink()

        got = projection().usage_from_events(log.read(ROOT))

        assert (got.calls, got.total_tokens) == (1, 4)


def _provider(state: dict[str, Any]) -> Any:
    def completion(**kwargs: Any) -> Any:
        if state.get("down"):
            raise RuntimeError("provider down")
        if kwargs.get("stream"):
            return iter([_chunk("wo"), _chunk("rk")])
        return _reply("working", prompt=9, completion=3)

    return completion


class TestTheProjectionEqualsTheMeter:
    def test_an_engine_logged_double_carries_usage_missing_like_scripted_llm(self, log):
        llm = _script()
        api = API(copy.deepcopy(_FSM), llm_interface=llm, event_log=log)
        mark = ledger_mark(llm)  # before the greeting: it is a logged call
        cid, _ = api.start_conversation()
        api.converse("Ann", cid)
        api.advance(cid)

        meter = ledger_since(llm, mark)  # type: ignore[arg-type]
        folded = projection().usage_from_events(log.read(cid))

        assert _dump(folded) == _dump(meter)
        assert folded.calls > 3 and folded.usage_missing == folded.calls
        assert folded.total_tokens == 0

    def test_a_stream_that_errors_mid_read_is_one_error_where_the_meter_saw_a_call(
        self, log
    ):
        llm = _read_a_stream_that_is_cut(log)

        folded = projection().usage_from_events(log.read(ROOT))

        assert (llm.usage().calls, llm.usage().errors) == (1, 0)  # counted at the send
        assert (folded.calls, folded.errors) == (1, 1)  # one error, never two calls
        assert set(folded.by_kind) == {"stream"}
