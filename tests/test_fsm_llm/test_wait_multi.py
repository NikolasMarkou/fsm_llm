"""The several-notice ``wait`` (plan b437dce8 step 6): ``notices`` and ``mode``.

A ``wait`` state may list 1 to ``WAIT_MAX_NOTICES`` distinct notice names (``notices``, exactly
one of it and ``notice``) and a ``mode`` (``any``, ``all`` the default, or ``{"count": n}``). The
state takes, in arrival order, the FIRST matching notice of each name until the mode is met: a
``running`` record whose ``value`` lists the ``{notice, payload}`` arrivals so far, then the ``ok``
record with the whole list as ``value`` (the ``returns`` get it whole). One ``notice/deliver`` per
send, written after the record. ``matches`` is the one rule of which wait takes which notice, so
the ``Runner`` reads the list too. Every row runs the real core with scripted doubles and names the
mutant it kills; each fails on the parent commit, where the field does not exist. The crash sweep
of a two-notice wait is in ``test_notices.py``; the model-origin rows in ``test_policy.py``.
"""

from __future__ import annotations

from typing import Any, ClassVar
from unittest import mock

import pytest
from pydantic import ValidationError

from fsm_llm import API
from fsm_llm.core.codes import Reason
from fsm_llm.core.definitions import FSMDefinition, WaitStateConfig
from fsm_llm.testing import ScriptedLLM
from tests.test_fsm_llm import kind_corpus as kc

_AWAITING = Reason.AWAITING_NOTICE
_STATUS = {"var": "wait_result.status"}


def _edges() -> list[dict[str, Any]]:
    return [
        kc._go(
            "done",
            priority=1,
            conditions=kc._when("wait_result", {"==": [_STATUS, "ok"]}),
        ),
        kc._go(
            "sorry",
            priority=2,
            conditions=kc._when(
                "wait_result", {"in": [_STATUS, ["failed", "aborted"]]}
            ),
        ),
    ]


def _definition(**wait: Any) -> dict[str, Any]:
    """``start`` -> ``hold`` (waits for ``a``, ``b`` and ``c`` unless *wait* says more) ->
    ``done`` on ``ok``, ``sorry`` on a failure."""
    config = {"notices": ["a", "b", "c"], "on_failure": "sorry", **wait}
    fsm = kc._fsm(
        "Several",
        "start",
        kc._state("start", transitions=[kc._go("hold")]),
        kc._state("hold", wait=config, transitions=_edges()),
        kc._state("done"),
        kc._state("sorry"),
    )
    if "correlation_key" in config:  # the key is host-owned: listed
        fsm["handler_only_keys"] = [config["correlation_key"]]
    return fsm


def _loop(**wait: Any) -> dict[str, Any]:
    """``hold`` -> ``again`` -> ``hold`` until ``hold`` was entered three times, then ``done``."""
    again = [
        kc._go(
            "hold",
            priority=1,
            conditions=[
                {"description": "again", "logic": {"<": [{"var": "visits.hold"}, 3]}}
            ],
        ),
        kc._go("done", priority=2),
    ]
    config = {"notices": ["a", "b"], "on_failure": "sorry", **wait}
    edges = [
        kc._go(
            "again",
            priority=1,
            conditions=kc._when("wait_result", {"==": [_STATUS, "ok"]}),
        ),
        _edges()[1],
    ]
    return kc._fsm(
        "Loop",
        "start",
        kc._state("start", transitions=[kc._go("hold")]),
        kc._state("hold", wait=config, transitions=edges),
        kc._state("again", transitions=again),
        kc._state("done"),
        kc._state("sorry"),
    )


def _waiting(definition: dict[str, Any] | None = None, **kw: Any) -> tuple[API, str]:
    api = API.from_definition(
        definition or _definition(),
        llm_interface=ScriptedLLM(default_response="r"),
        **kw,
    )
    cid, _ = api.start_conversation()
    results = api.run_until_terminal(cid, max_steps=10)
    assert results[-1].suspended is _AWAITING
    return api, cid


def _record(api: API, cid: str, key: str = "wait_result") -> Any:
    frame = api.conversation_stacks[cid][-1].conversation_id
    return api.fsm_manager.copy_raw_context_data(frame).get(key)


def _queued(api: API, cid: str) -> list[str]:
    return [e["notice"] for e in api._inbox.get(cid) or ()]


def _entries(*pairs: tuple[str, Any]) -> list[dict[str, Any]]:
    return [{"notice": name, "payload": payload} for name, payload in pairs]


class TestTheModel:
    @pytest.mark.parametrize(
        ("fields", "why"),
        [
            ({}, "until a deadline"),
            ({"notice": "a", "notices": ["a"]}, "exactly one of notice and notices"),
            ({"notices": []}, "at least 1 item"),
            ({"notices": ["a", "a"]}, "must be distinct"),
            ({"notices": ["a b"]}, "should match pattern"),
            ({"notices": [f"n{i}" for i in range(17)]}, "at most 16 items"),
            ({"notice": "a", "mode": "any"}, "mode is for the notices form"),
            ({"notices": ["a", "b"], "mode": "some"}, "wait mode must be"),
            ({"notices": ["a", "b"], "mode": {"count": 0}}, "count must be from 1"),
            ({"notices": ["a", "b"], "mode": {"count": 3}}, "count must be from 1"),
            ({"notices": ["a", "b"], "mode": {"count": True}}, "wait mode must be"),
            ({"notices": ["a"], "mode": {"count": 1, "x": 1}}, "wait mode must be"),
            ({"notices": ["a", "b"], "mode": 2}, "wait mode must be"),
            (
                {"notices": ["a"], "returns": {"got": "value.x"}},
                "only the output 'value'",
            ),
        ],
        ids=lambda v: str(sorted(v)) if isinstance(v, dict) else None,
    )
    def test_a_bad_shape_is_refused_for_its_own_reason(
        self, fields: dict[str, Any], why: str
    ) -> None:
        """Kills: a missing rule of the model (each row is one; the message names the rule, so
        pydantic's refusal of an unknown field cannot stand in for it)."""
        with pytest.raises(ValidationError, match=why):
            WaitStateConfig(on_failure="sorry", **fields)


class TestTheLoaderRule:
    def test_an_edge_that_passes_on_the_partial_record_is_refused(self) -> None:
        """The partial ``running`` record holds a list: an edge on it fires before the wait is
        met. Kills: samples without the partial record."""
        fsm = _definition()
        fsm["states"]["hold"]["transitions"][0] = kc._go(
            "done",
            priority=1,
            conditions=kc._when("wait_result", {"!!": [{"var": "wait_result.value"}]}),
        )
        with pytest.raises(ValueError, match="fires before"):
            FSMDefinition.model_validate(fsm)

    def test_the_failure_edge_must_still_win_for_the_several_form(self) -> None:
        fsm = _definition()
        fsm["states"]["hold"]["transitions"][0] = kc._go(
            "done",
            priority=0,
            conditions=kc._when("wait_result", {"var": "wait_result.status"}),
        )
        with pytest.raises(ValueError):
            FSMDefinition.model_validate(fsm)


class TestCollecting:
    def test_a_list_too_big_to_return_ends_failed_and_merges_nothing(self) -> None:
        """Kills: a return cap that is not applied to the list (a partial record of any size)."""
        names = ["a", "b"]
        api, cid = _waiting(
            _definition(notices=names, returns={"got": "value"}),
        )
        big = "x" * 100
        with (
            mock.patch(
                "fsm_llm.engine.api.primitive_run.MAX_PRIMITIVE_RETURN_CHARS", 150
            ),
            mock.patch(
                "fsm_llm.engine.kinds.call_records.MAX_PRIMITIVE_RETURN_CHARS", 150
            ),
        ):
            api.notify(cid, "a", big)
            assert _record(api, cid)["status"] == "running"
            api.notify(cid, "b", big)
        record = _record(api, cid)
        assert (record["status"], record["reason"]) == ("failed", "return_keys_missing")
        assert "got" not in api.get_data(cid)

    def test_a_partial_list_over_the_cap_ends_failed(self) -> None:
        api, cid = _waiting()
        with mock.patch(
            "fsm_llm.engine.kinds.call_records.MAX_PRIMITIVE_RETURN_CHARS", 60
        ):
            api.notify(cid, "a", "x" * 100)
        record = _record(api, cid)
        assert (record["status"], record["reason"]) == ("failed", "return_keys_missing")


class TestALongArrivalNeverLocksTheWait:
    """One accepted notice of 90,000 characters. Prompts render the record, so its ``value`` is
    cut (the ``bounded_value`` rule of the ``ok`` record); the whole list waits under an internal
    key for the ``returns``. On the parent commit the partial list was in the record whole and
    every later step raised ``PromptTooLargeError``."""

    _BIG: ClassVar[dict[str, Any]] = {"blob": "x" * 90_000}
    _KEY = "_wait_arrivals"

    def test_on_timeout_is_still_reached(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Kills: a timeout record that keeps the partial list whole (the prompt of the
        ``on_timeout`` state could not be built)."""
        from tests.test_fsm_llm.test_wait_timeout import _Clock
        from tests.test_fsm_llm.test_wait_timeout import _definition as _timed

        clock = _Clock()
        monkeypatch.setattr("fsm_llm.engine.kinds.wait.time", clock)
        llm = ScriptedLLM(default_response="r")
        api = API.from_definition(
            _timed(notice=None, notices=["a", "b"]), llm_interface=llm
        )
        cid, _ = api.start_conversation()
        api.run_until_terminal(cid, max_steps=10)
        api.notify(cid, "a", self._BIG)
        clock.advance(10_000_000)
        api.run_until_terminal(cid, max_steps=10)
        assert api.get_current_state(cid) not in ("start", "hold")
        assert api.has_conversation_ended(cid)
        assert max(len(repr(call)) for call in llm.call_history) < 60_000
        data = api.get_data(cid)
        assert data["wait_result"]["reason"] == "budget_spent"
        assert "not returned" in data["wait_result"]["value"]

    def test_on_failure_is_still_reached(self) -> None:
        """The list outgrows the return cap with the second arrival: ``return_keys_missing``,
        and the failure state can be spoken."""
        api, cid = _waiting()
        api.notify(cid, "a", self._BIG)
        with mock.patch(
            "fsm_llm.engine.kinds.call_records.MAX_PRIMITIVE_RETURN_CHARS", 95_000
        ):
            api.notify(cid, "b", "y" * 9_000)
        assert _record(api, cid)["reason"] == "return_keys_missing"
        assert api.run_until_terminal(cid, max_steps=10)[-1].state_after == "sorry"
        assert _record(api, cid, self._KEY) is None

    def test_a_resume_from_the_log_still_returns_the_whole_list(
        self, tmp_path: Any
    ) -> None:
        """The whole copy is a declared internal key of a definition with a several-notice wait.
        Kills: a copy the log drops (the arrival would be lost: its send is already delivered)."""
        from fsm_llm.runtime import EventLog

        definition = _definition(returns={"got": "value"})

        def api_on(log: EventLog) -> API:
            return API.from_definition(
                definition,
                llm_interface=ScriptedLLM(default_response="r"),
                event_log=log,
            )

        with EventLog(tmp_path) as log:
            api = api_on(log)
            cid, _ = api.start_conversation()
            api.run_until_terminal(cid, max_steps=10)
            api.notify(cid, "a", self._BIG)
            assert isinstance(_record(api, cid)["value"], str)
            api.detach(cid)
            api.close()
        with EventLog(tmp_path) as log:
            api = api_on(log)
            api.resume(cid)
            api.notify(cid, "b", 2)
            api.notify(cid, "c", 3)
            assert api.get_data(cid)["got"] == _entries(
                ("a", self._BIG), ("b", 2), ("c", 3)
            )
            api.close()
