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
from fsm_llm.core.definitions.fsm import definition_canonical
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
    def test_the_several_form_loads_and_counts(self) -> None:
        """Kills: a field that is not read, a default mode other than ``all``."""
        for mode, needed in (
            (None, 3),
            ("all", 3),
            ("any", 1),
            ({"count": 2}, 2),
            ({"count": 3}, 3),
        ):
            config = WaitStateConfig(
                notices=["a", "b", "c"], mode=mode, on_failure="sorry"
            )
            assert (config.is_multi, config.needed) == (True, needed)
            assert config.notice_names == ("a", "b", "c")
        one = WaitStateConfig(notice="a", on_failure="sorry")
        assert (one.is_multi, one.needed, one.notice_names) == (False, 1, ("a",))

    @pytest.mark.parametrize(
        ("fields", "why"),
        [
            ({}, "exactly one of notice and notices"),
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

    def test_the_most_notices_load(self) -> None:
        from fsm_llm.core.definitions.limits import WAIT_MAX_NOTICES

        names = [f"n{i}" for i in range(WAIT_MAX_NOTICES)]
        assert WaitStateConfig(notices=names, on_failure="x").needed == WAIT_MAX_NOTICES
        assert WAIT_MAX_NOTICES == 16

    def test_a_single_notice_wait_keeps_its_identity(self) -> None:
        """The new fields are None for the old form and so absent from the canonical text, which
        is what makes the ``fsm_id`` of a definition that omits them. Kills: a default that is
        not ``None`` (every wait definition would move)."""
        fsm = kc._fsm(
            "One",
            "hold",
            kc._state(
                "hold",
                wait={"notice": "paid", "on_failure": "sorry"},
                transitions=_edges(),
            ),
            kc._state("done"),
            kc._state("sorry"),
        )
        _, text = definition_canonical(FSMDefinition.model_validate(fsm))
        assert '"notices"' not in text and '"mode"' not in text
        assert '"notice": "paid"' in text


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

    def test_the_ok_edge_form_loads(self) -> None:
        FSMDefinition.model_validate(_definition())
        FSMDefinition.model_validate(_definition(mode="any"))


class TestCollecting:
    def test_all_collects_in_arrival_order_and_completes_on_the_last(self) -> None:
        """Kills: a record that waits for the notices in LIST order, one that does not keep the
        partial list, one that completes early, one that drops a payload."""
        api, cid = _waiting(_definition(returns={"got": "value"}))
        api.notify(cid, "c", {"n": 3})
        assert _record(api, cid) == {
            "status": "running",
            "state": "hold",
            "value": _entries(("c", {"n": 3})),
            "mode": "wait",
        }
        assert api.get_suspension(cid) is _AWAITING
        api.notify(cid, "a", {"n": 1})
        assert _record(api, cid)["value"] == _entries(("c", {"n": 3}), ("a", {"n": 1}))
        assert api.get_suspension(cid) is _AWAITING
        api.notify(cid, "b", 2)
        done = _record(api, cid)
        assert done == {
            "status": "ok",
            "state": "hold",
            "value": _entries(("c", {"n": 3}), ("a", {"n": 1}), ("b", 2)),
            "mode": "wait",
        }
        assert api.get_data(cid)["got"] == done["value"]
        assert api.get_suspension(cid) is None and _queued(api, cid) == []
        assert api.run_until_terminal(cid, max_steps=10)[-1].state_after == "done"

    def test_any_takes_the_first_and_leaves_the_rest_queued(self) -> None:
        """Both are queued before the state: one notice completes it, the other waits for a
        later state. Kills: a collector that takes every match."""
        api = API.from_definition(
            _definition(mode="any"), llm_interface=ScriptedLLM(default_response="r")
        )
        cid, _ = api.start_conversation()
        api.notify(cid, "b", "first")
        api.notify(cid, "a", "second")
        api.run_until_terminal(cid, max_steps=10)
        assert _record(api, cid)["value"] == _entries(("b", "first"))
        assert _record(api, cid)["status"] == "ok"
        assert _queued(api, cid) == ["a"]

    def test_count_completes_at_n(self) -> None:
        api, cid = _waiting(_definition(mode={"count": 2}))
        api.notify(cid, "b", 1)
        assert _record(api, cid)["status"] == "running"
        api.notify(cid, "c", 2)
        assert _record(api, cid)["status"] == "ok"
        assert [e["notice"] for e in _record(api, cid)["value"]] == ["b", "c"]
        api.notify(cid, "a", 3)  # the wait is met: stays queued
        assert _queued(api, cid) == ["a"]

    def test_the_first_notice_of_a_name_wins_and_a_second_stays_queued(self) -> None:
        """Kills: a second ``a`` that replaces the first or fills another name's slot, one that
        is dropped."""
        api, cid = _waiting(_definition(mode={"count": 2}))
        api.notify(cid, "a", "first")
        api.notify(cid, "a", "second")
        assert _record(api, cid)["value"] == _entries(("a", "first"))
        assert _queued(api, cid) == ["a"]
        api.notify(cid, "b", "x")
        assert _record(api, cid)["value"] == _entries(("a", "first"), ("b", "x"))
        assert _queued(api, cid) == ["a"]  # never taken twice, never lost

    def test_a_notice_that_is_not_listed_is_not_taken(self) -> None:
        api, cid = _waiting()
        api.notify(cid, "z", 1)
        assert _record(api, cid)["status"] == "running" and "value" not in _record(
            api, cid
        )
        assert _queued(api, cid) == ["z"]

    def test_notices_that_came_early_are_taken_at_arrival_in_one_record(self) -> None:
        """Kills: an arrival that takes one notice only."""
        api = API.from_definition(
            _definition(mode={"count": 2}),
            llm_interface=ScriptedLLM(default_response="r"),
        )
        cid, _ = api.start_conversation()
        for name in ("c", "z", "a", "b"):
            api.notify(cid, name, name)
        api.run_until_terminal(cid, max_steps=10)
        assert _record(api, cid)["value"] == _entries(("c", "c"), ("a", "a"))
        assert _queued(api, cid) == ["z", "b"]

    def test_the_correlation_key_applies_to_every_notice_of_the_list(self) -> None:
        """Kills: a correlation checked for the first notice only."""
        fsm = _definition(correlation_key="order", mode="all", notices=["a", "b"])
        api = API.from_definition(fsm, llm_interface=ScriptedLLM(default_response="r"))
        cid, _ = api.start_conversation({"order": "o-1"})
        api.run_until_terminal(cid, max_steps=10)
        api.notify(cid, "a", 1, correlation="o-2")
        api.notify(cid, "a", 2, correlation="o-1")
        api.notify(cid, "b", 3, correlation="o-9")
        assert _record(api, cid)["value"] == _entries(("a", 2))
        api.notify(cid, "b", 4, correlation="o-1")
        assert _record(api, cid)["status"] == "ok"
        assert _record(api, cid)["value"] == _entries(("a", 2), ("b", 4))
        assert _queued(api, cid) == ["a", "b"]  # the two with another order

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

    def test_a_forged_partial_record_is_read_as_evidence_only(self) -> None:
        """A running record naming an unlisted notice or a repeated one is not trusted whole.
        Kills: a collector that counts every entry of the record."""
        api, cid = _waiting(_definition(mode={"count": 2}))
        frame = api.conversation_stacks[cid][-1].conversation_id
        forged = {
            "status": "running",
            "state": "hold",
            "mode": "wait",
            "value": [
                {"notice": "z", "payload": 1},
                {"notice": "a", "payload": 2},
                {"notice": "a", "payload": 3},
                "junk",
            ],
        }
        api.fsm_manager.update_conversation_context(frame, {"wait_result": forged})
        api.notify(cid, "b", 4)
        assert _record(api, cid)["value"] == _entries(("a", 2), ("b", 4))


class TestVisits:
    def test_a_wait_entered_again_waits_again_with_no_arrival_left_over(self) -> None:
        """Visit 2 and 3 start from an empty list. Kills: a record that survives the re-entry
        (the second visit would be met by the first one's arrivals)."""
        api, cid = _waiting(_loop(returns={"got": "value"}))
        api.notify(cid, "a", 1)
        api.notify(cid, "b", 2)
        assert api.get_data(cid)["got"] == _entries(("a", 1), ("b", 2))
        results = api.run_until_terminal(cid, max_steps=10)
        assert results[-1].suspended is _AWAITING  # visit 2 waits
        assert _record(api, cid)["status"] == "running"
        assert "value" not in _record(api, cid)
        api.notify(cid, "b", 3)
        assert _record(api, cid)["value"] == _entries(("b", 3))
        api.notify(cid, "a", 4)
        assert api.get_data(cid)["got"] == _entries(("b", 3), ("a", 4))
        results = api.run_until_terminal(cid, max_steps=10)
        assert results[-1].suspended is _AWAITING  # visit 3 waits
        assert "value" not in _record(api, cid)
        api.notify(cid, "a", 5)
        api.notify(cid, "b", 6)
        assert api.get_data(cid)["got"] == _entries(("a", 5), ("b", 6))
        assert api.run_until_terminal(cid, max_steps=10)[-1].state_after == "done"

    def test_a_notice_left_queued_by_one_visit_is_taken_by_the_next(self) -> None:
        """A second ``a`` that visit 1 did not take is the ``a`` of visit 2."""
        api, cid = _waiting(_loop())
        api.notify(cid, "a", "one")
        api.notify(cid, "a", "two")
        api.notify(cid, "b", "x")
        assert _queued(api, cid) == ["a"]
        api.run_until_terminal(cid, max_steps=10)
        assert _record(api, cid)["value"] == _entries(("a", "two"))


class TestTheRuleOfMatching:
    def test_matches_reads_every_name_of_the_list(self) -> None:
        """The ONE rule the ``Runner`` reads too. Kills: a rule that reads ``notice`` alone."""
        from fsm_llm.engine.api.notices import matches

        config = WaitStateConfig(notices=["a", "b"], on_failure="x")
        entry = {"payload": None, "correlation": None, "seq": None}
        assert matches({**entry, "notice": "a"}, config, {})
        assert matches({**entry, "notice": "b"}, config, {})
        assert not matches({**entry, "notice": "c"}, config, {})

    def test_the_runner_lists_and_wakes_a_several_notice_wait(
        self, tmp_path: Any
    ) -> None:
        """``list_waiting`` names the list, and a ``publish`` of one listed name is taken by the
        wait (it stays waiting for the others). Kills: ``runner_table.waits_for`` reading ``notice``
        only (a broadcast would skip the run)."""
        from fsm_llm.core.codes import Status
        from fsm_llm.engine.context import RunContext
        from fsm_llm.engine.executables import ExecutableRegistry, Runner
        from fsm_llm.runtime import EventLog
        from tests.test_fsm_llm.test_executable_adapters import _doc

        document = _doc(
            fsm=_definition(notices=["a", "b"], returns={"got": "value"}),
            ident="several",
            inputs=(),
            outputs=("got",),
        )
        registry = ExecutableRegistry()
        registry.add_document(document)
        with EventLog(tmp_path) as log:
            context = RunContext(
                llm_interface=ScriptedLLM(default_response="r"), event_log=log
            )
            runner = Runner(registry, context=context)
            run = runner.start("several")
            assert (run.status, run.reason) == (Status.RUNNING, _AWAITING)
            assert runner.list_waiting()[run.handle]["notice"] == ["a", "b"]
            woke = runner.publish("b", {"n": 2})
            assert woke == {}  # taken, still waiting for ``a``: no leg to report
            assert runner.list_waiting()[run.handle]["reason"] is _AWAITING
            woke = runner.publish("a", {"n": 1})
            (result,) = woke.values()
            assert result.status is Status.OK
            assert result.outputs == {"got": _entries(("b", {"n": 2}), ("a", {"n": 1}))}
            assert runner.list_waiting() == {}


class TestALongArrivalNeverLocksTheWait:
    """One accepted notice of 90,000 characters. Prompts render the record, so its ``value`` is
    cut (the ``bounded_value`` rule of the ``ok`` record); the whole list waits under an internal
    key for the ``returns``. On the parent commit the partial list was in the record whole and
    every later step raised ``PromptTooLargeError``."""

    _BIG: ClassVar[dict[str, Any]] = {"blob": "x" * 90_000}
    _KEY = "_wait_arrivals"

    def test_the_running_record_is_cut_and_a_turn_still_runs(self) -> None:
        """Kills: a partial list written whole into the record."""
        api, cid = _waiting()
        api.notify(cid, "a", self._BIG)
        record = _record(api, cid)
        assert record["status"] == "running"
        assert isinstance(record["value"], str) and "not returned" in record["value"]
        api.advance(cid)
        assert api.get_current_state(cid) == "hold"
        assert api.get_suspension(cid) is _AWAITING

    def test_the_returns_get_the_whole_list_and_the_copy_is_cleared(self) -> None:
        """Kills: a cut that loses the arrivals, a next round that reads the marker as the list,
        a whole copy left behind after the final record."""
        api, cid = _waiting(_definition(returns={"got": "value"}))
        api.notify(cid, "a", self._BIG)
        api.notify(cid, "b", 2)
        assert _record(api, cid)["status"] == "running"
        api.notify(cid, "c", 3)
        assert _record(api, cid)["status"] == "ok"
        assert api.get_data(cid)["got"] == _entries(
            ("a", self._BIG), ("b", 2), ("c", 3)
        )
        assert _record(api, cid, self._KEY) is None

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

    def test_no_request_holds_the_arrival(self) -> None:
        llm = ScriptedLLM(default_response="r")
        api = API.from_definition(_definition(), llm_interface=llm)
        cid, _ = api.start_conversation()
        api.run_until_terminal(cid, max_steps=10)
        api.notify(cid, "a", self._BIG)
        api.converse("are we there yet?", cid)
        assert "xxxxxxxxxx" not in repr(llm.call_history)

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
