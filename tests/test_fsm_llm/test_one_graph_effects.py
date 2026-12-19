"""Arrival effects, the visit counter, static ``say`` and the terminal result at run time (One Graph
plan 31d45e86, step 4).

Step 3 gave a state the fields ``set``, ``clear``, ``say`` and ``result``; here the engine honours
them on a bare ``API``. A scripted double makes the model calls countable: a state that says its
reply, or only moves, must make none.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest

from fsm_llm import API, FileSessionStore
from fsm_llm.core.definitions import (
    FSMDefinition,
    FSMError,
    TransitionEvaluationResult,
)
from fsm_llm.engine.events import state_blob
from fsm_llm.handlers import BaseHandler, HandlerTiming
from fsm_llm.testing import ScriptedLLM


class _Watcher(BaseHandler):
    """Records the keys of every CONTEXT_UPDATE and never runs."""

    def __init__(self) -> None:
        super().__init__(name="watch", priority=100)
        self.seen: list[set[str]] = []

    def should_execute(
        self, timing, current_state, target_state, context, updated_keys=None
    ):
        if timing == HandlerTiming.CONTEXT_UPDATE:
            self.seen.append(set(updated_keys or ()))
        return False

    def execute(self, context):
        return {}


def _state(state_id: str, **fields: Any) -> dict[str, Any]:
    """A silent state (no model call on arrival) with the given extra fields."""
    base: dict[str, Any] = {
        "id": state_id,
        "description": state_id,
        "purpose": state_id,
    }
    if "say" not in fields:
        base["response_instructions"] = ""
    return {**base, **fields}


def _edge(
    target: str, priority: int = 1, logic: Any = None, **extra: Any
) -> dict[str, Any]:
    edge: dict[str, Any] = {
        "target_state": target,
        "description": f"to {target}",
        "priority": priority,
        **extra,
    }
    if logic is not None:
        edge["conditions"] = [{"description": "gate", "logic": logic}]
    return edge


def _definition(initial: str, *states: dict[str, Any]) -> FSMDefinition:
    return FSMDefinition(
        **{
            "name": "Effects",
            "description": "d",
            "initial_state": initial,
            "states": {state["id"]: state for state in states},
        }
    )


def _api(definition: FSMDefinition, llm: ScriptedLLM | None = None, **kw: Any) -> API:
    return API(
        fsm_definition=copy.deepcopy(definition),
        llm_interface=llm or ScriptedLLM(),
        **kw,
    )


def _raw(api: API, cid: str) -> dict[str, Any]:
    """The raw context data of the (top) frame, internal keys included."""
    frame = api._get_current_fsm_conversation_id(cid)
    return api.fsm_manager.instances[frame].context.data


def _visits(api: API, cid: str) -> dict[str, int]:
    return dict(_raw(api, cid).get("_visits", {}))


# `loop` counts up to three visits, then ends.
def _looping() -> FSMDefinition:
    return _definition(
        "loop",
        _state(
            "loop",
            set={
                "a": {"+": [{"var": "visits.loop"}, 1]},
                "b": {"*": [{"var": "a"}, 10]},
            },
            transitions=[
                _edge("loop", 1, {"<": [{"var": "visits.loop"}, 3]}),
                _edge("end", 2),
            ],
        ),
        _state("end"),
    )


# `w` waits for `ready`, then moves on.
def _waiting() -> FSMDefinition:
    return _definition(
        "w",
        _state(
            "w",
            transitions=[
                _edge(
                    "done",
                    1,
                    {"and": [{"var": "ready"}, {">=": [{"var": "visits.w"}, 1]}]},
                )
            ],
        ),
        _state("done"),
    )


class TestArrivalOrder:
    def test_an_expression_that_is_none_drops_its_key(self):
        definition = _definition(
            "a",
            _state("a", transitions=[_edge("b")]),
            _state("b", set={"x": {"var": "nothing_here"}}),
        )
        api = _api(definition)
        cid, _ = api.start_conversation(initial_context={"x": 1})
        api.advance(cid)
        assert "x" not in api.get_data(cid)


class TestVisits:
    def test_a_blocked_turn_is_not_a_visit(self):
        api = _api(_waiting())
        cid, _ = api.start_conversation()
        for _ in range(2):
            step = api.advance(cid)
            assert step.transition_outcome is TransitionEvaluationResult.BLOCKED
        assert _visits(api, cid) == {"w": 1}
        api.update_context(cid, {"ready": True})
        api.advance(cid)
        assert _visits(api, cid) == {"w": 1, "done": 1}


class TestRollbackAndGuards:
    def _boom(self) -> FSMDefinition:
        return _definition(
            "a",
            _state("a", transitions=[_edge("b")]),
            _state(
                "b",
                set={"fine": 1, "bad": {"map": [{"var": "items"}, {"var": ""}]}},
            ),
        )

    def test_a_failing_set_expression_rolls_the_transition_back(self):
        api = _api(self._boom())
        cid, _ = api.start_conversation(initial_context={"items": list(range(1500))})
        before = copy.deepcopy(_raw(api, cid))
        history = api.get_conversation_history(cid)
        with pytest.raises(FSMError, match="set expression of 'bad'"):
            api.advance(cid)
        assert api.get_current_state(cid) == "a"
        data = _raw(api, cid)
        assert "fine" not in data and "bad" not in data  # nothing was written
        assert {k: v for k, v in data.items() if k != "_timestamp"} == {
            k: v for k, v in before.items() if k != "_timestamp"
        }
        assert api.get_conversation_history(cid) == history

    def test_a_failed_reply_rolls_the_arrival_and_its_visit_back_with_the_turn(self):
        definition = _definition(
            "a",
            _state("a", transitions=[_edge("b")]),
            _state("b", response_instructions="Speak.", set={"k": 1}),
        )
        api = _api(definition, ScriptedLLM())  # nothing scripted: the reply call fails
        cid, _ = api.start_conversation()
        assert _visits(api, cid) == {"a": 1}
        with pytest.raises(FSMError, match="nothing scripted"):
            api.advance(cid)
        assert api.get_current_state(cid) == "a"
        assert _visits(api, cid) == {"a": 1} and "k" not in _raw(api, cid)

    def test_a_failing_initial_arrival_ends_the_start_and_registers_nothing(self):
        definition = _definition(
            "b", _state("b", set={"bad": {"map": [{"var": "items"}, {"var": ""}]}})
        )
        api = _api(definition)
        with pytest.raises(FSMError):
            api.start_conversation(initial_context={"items": list(range(1500))})
        assert api.fsm_manager.instances == {}

    def test_a_clear_key_forged_after_load_cannot_drop_the_grant(self):
        api = _api(
            _definition(
                "a",
                _state("a", transitions=[_edge("b")]),
                _state("b", clear=["harmless"]),
            )
        )
        cid, _ = api.start_conversation(initial_context={"harmless": 1})
        _raw(api, cid)["_approval_granted"] = {"call": "x"}
        api.fsm_manager.get_fsm_definition(api.fsm_id).states["b"].clear = [
            "_approval_granted"
        ]
        with pytest.raises(FSMError, match="may not write or drop"):
            api.advance(cid)
        assert _raw(api, cid)["_approval_granted"] == {"call": "x"}

    def test_a_secret_looking_name_is_refused_at_load_and_at_run_time(self):
        with pytest.raises(ValueError, match="public key names"):
            _definition(
                "a",
                _state("a", transitions=[_edge("b")]),
                _state("b", set={"api_key": {"var": "raw"}}),
            )
        api = _api(
            _definition(
                "a",
                _state("a", transitions=[_edge("b")]),
                _state("b", set={"harmless": {"var": "raw"}}),
            )
        )
        cid, _ = api.start_conversation(
            initial_context={"raw": "sk-" + "a1B2c3D4e5F6g7H8i9J0" * 3}
        )
        # around the loader: the predicate the context uses everywhere decides here too
        api.fsm_manager.get_fsm_definition(api.fsm_id).states["b"].set = {
            "api_key": {"var": "raw"}
        }
        with pytest.raises(FSMError, match="may not write or drop"):
            api.advance(cid)
        assert "api_key" not in _raw(api, cid)


class TestTerminalResult:
    def test_a_terminal_state_with_no_result_reports_none(self):
        definition = _definition(
            "a", _state("a", transitions=[_edge("b")]), _state("b")
        )
        api = _api(definition)
        cid, _ = api.start_conversation()
        step = api.advance(cid)
        assert step.ended and step.result is None


class TestPersistence:
    def test_a_file_session_carries_the_counts_and_a_restore_adds_no_visit(
        self, tmp_path
    ):
        store = FileSessionStore(tmp_path)
        api = _api(_looping(), session_store=store)
        cid, _ = api.start_conversation()
        api.advance(cid)
        api.advance(cid)
        assert _visits(api, cid) == {"loop": 3}
        api.save_session(cid)
        saved = api.load_session(cid)
        assert saved is not None
        assert saved.metadata["completion_context"] == {"_visits": {"loop": 3}}
        # the ordinary `a` and `b` keys are public and travel as they always did
        other = _api(_looping(), session_store=FileSessionStore(tmp_path))
        restored = other.restore_session(cid)
        assert restored is not None
        new_id, _ = restored
        assert _visits(other, new_id) == {"loop": 3}  # not 4: a restore is no arrival
        assert other.get_data(new_id)["a"] == 3

    def test_the_log_carries_the_counts_through_fork_and_resume(self, log, after_crash):
        api = _api(_looping(), event_log=log)
        cid, _ = api.start_conversation()
        api.advance(cid)
        api.advance(cid)
        assert _visits(api, cid) == {"loop": 3}
        assert (
            "_visits"
            in state_blob(
                api.fsm_manager.instances[api._get_current_fsm_conversation_id(cid)],
                api.fsm_definition,
            )["internal"]
        )
        forked, _ = api.fork(cid, at_turn=1)
        assert _visits(api, forked) == {"loop": 2}  # the state at the end of turn 1
        again = after_crash()
        api2 = _api(_looping(), event_log=again)
        api2.resume(cid)
        assert _visits(api2, cid) == {"loop": 3}  # a resume adds no visit
        api2.advance(cid)
        assert _visits(api2, cid) == {"loop": 3, "end": 1}
