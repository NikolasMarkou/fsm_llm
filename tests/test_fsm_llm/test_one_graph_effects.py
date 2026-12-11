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
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import (
    FSMDefinition,
    FSMError,
    TransitionEvaluationResult,
)
from fsm_llm.core.definitions.arrival import (
    VisitCounts,
    checked_visits,
    definition_counts_visits,
    definition_reads_visits,
    visit_overlay,
)
from fsm_llm.core.verify import FSMValidator
from fsm_llm.engine.events import declared_internal_keys, state_blob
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
    def test_clear_runs_before_set_and_a_later_set_sees_an_earlier_one(self):
        definition = _definition(
            "a",
            _state("a", transitions=[_edge("b")]),
            _state(
                "b",
                clear=["tmp"],
                set={
                    "gone": {"missing": ["tmp"]},
                    "n": {"+": [{"var": "base"}, 1]},
                    "m": {"*": [{"var": "n"}, 2]},
                },
            ),
        )
        api = _api(definition)
        cid, _ = api.start_conversation(initial_context={"tmp": 1, "base": 4})
        api.advance(cid)
        data = api.get_data(cid)
        assert "tmp" not in data
        assert data["gone"] == ["tmp"]  # `set` ran on the data AFTER `clear`
        assert (data["n"], data["m"]) == (5, 10)  # the second saw the first

    def test_set_writes_a_copy_never_the_object_another_key_holds(self):
        definition = _definition(
            "a",
            _state("a", transitions=[_edge("b")]),
            _state("b", set={"copy": {"var": "src"}}),
        )
        api = _api(definition)
        cid, _ = api.start_conversation(initial_context={"src": [1, 2]})
        api.advance(cid)
        raw = _raw(api, cid)
        assert raw["copy"] == raw["src"] and raw["copy"] is not raw["src"]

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

    def test_the_initial_state_arrives_before_the_first_turn(self):
        definition = _definition(
            "a",
            _state(
                "a",
                clear=["old"],
                set={"seen": {"var": "seed"}, "first": {"+": [{"var": "visits.a"}, 1]}},
                transitions=[_edge("b")],
            ),
            _state("b"),
        )
        api = _api(definition)
        cid, _ = api.start_conversation(initial_context={"seed": 7, "old": 1})
        data = api.get_data(cid)
        assert data["seen"] == 7 and data["first"] == 1 and "old" not in data
        assert _visits(api, cid) == {"a": 1}

    def test_a_context_update_handler_sees_the_keys_an_arrival_wrote(self):
        watcher = _Watcher()
        definition = _definition(
            "a",
            _state("a", transitions=[_edge("b")]),
            _state("b", set={"k": 1}, clear=["z"]),
        )
        api = _api(definition)
        api.register_handler(watcher)
        cid, _ = api.start_conversation(initial_context={"z": 1})
        api.advance(cid)
        assert {"k", "z"} in watcher.seen


class TestVisits:
    def test_a_self_loop_counts_and_the_initial_state_is_visit_one(self):
        api = _api(_looping())
        cid, _ = api.start_conversation()
        assert _visits(api, cid) == {"loop": 1}
        steps = api.run_until_terminal(cid, max_steps=10)
        assert len(steps) == 3
        data = api.get_data(cid)
        # `visits.loop` is the count BEFORE the arrival that reads it: 2 on the third arrival
        assert (data["a"], data["b"]) == (3, 30)
        assert _visits(api, cid) == {"loop": 3, "end": 1}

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

    def test_a_gate_reads_zero_for_a_state_never_visited(self):
        definition = _definition(
            "a",
            _state(
                "a",
                transitions=[
                    _edge("never", 1, {">": [{"var": "visits.never"}, 0]}),
                    _edge("b", 2, {"==": [{"var": "visits.never"}, 0]}),
                ],
            ),
            _state("never"),
            _state("b"),
        )
        api = _api(definition)
        cid, _ = api.start_conversation()
        assert api.advance(cid).state_after == "b"

    def test_the_counter_is_never_shown(self):
        api = _api(_looping())
        cid, _ = api.start_conversation()
        api.run_until_terminal(cid, max_steps=10)
        assert "_visits" not in api.get_data(cid) and "visits" not in api.get_data(cid)
        assert "_visits" not in api.fsm_manager.get_conversation_data(
            api._get_current_fsm_conversation_id(cid)
        )

    def test_the_counter_is_not_in_a_prompt(self):
        llm = ScriptedLLM(default_response="ok")
        definition = _definition(
            "a",
            _state(
                "a",
                response_instructions="Greet the user.",
                set={"shown": 1},
                transitions=[_edge("b")],
            ),
            _state("b", response_instructions="Say bye."),
        )
        api = _api(definition, llm)
        cid, _ = api.start_conversation()
        api.advance(cid)
        prompts = [r.system_prompt for r in llm.calls("generate_response")]
        assert len(prompts) == 2 and all("shown" in p for p in prompts)
        assert not any("visits" in p for p in prompts)

    def test_a_definition_that_does_not_read_visits_writes_no_counter(self):
        definition = _definition(
            "a", _state("a", transitions=[_edge("b")]), _state("b")
        )
        assert definition_counts_visits(definition) is False
        api = _api(definition)
        cid, _ = api.start_conversation(initial_context={"k": 1})
        api.advance(cid)
        assert set(_raw(api, cid)) == {
            "k",
            "_conversation_id",
            "_conversation_start",
            "_timestamp",
            "_fsm_id",
            "_previous_state",
            "_current_state",
            "_transition_timestamp",
        }
        assert declared_internal_keys(api.fsm_definition) == ()
        assert "visits" not in api.fsm_manager.get_conversation_snapshot(
            api._get_current_fsm_conversation_id(cid)
        )

    def test_which_definitions_count(self, subtests):
        for fields, expected in [
            ({"set": {"x": 1}}, True),
            ({"clear": ["x"]}, True),
            ({"say": "hi"}, True),
            ({}, False),
        ]:
            with subtests.test(fields=fields, expected=expected):
                definition = _definition(
                    "a", _state("a", transitions=[_edge("b")], **fields), _state("b")
                )
                assert definition_counts_visits(definition) is expected

    def test_a_gate_that_reads_visits_turns_the_counter_on(self):
        definition = _definition(
            "a",
            _state("a", transitions=[_edge("b", 1, {"<": [{"var": "visits.a"}, 5]})]),
            _state("b"),
        )
        assert definition_counts_visits(definition) is True
        assert declared_internal_keys(definition) == ("_visits",)

    def test_which_definitions_read_the_counter(self, subtests):
        """Plan 9ee64bbc D-019: a definition READS the counter only through a gate, a ``set``
        expression or an input expression (a computed read name counts); ``set``, ``clear`` or
        ``say`` alone keep it and read nothing. Kills: the read answer taken from the count
        answer, a ``set`` counted by presence, a computed read not counted."""
        gate = {"<": [{"var": "visits.a"}, 5]}
        computed = {"==": [{"var": {"cat": ["vis", "its.a"]}}, 1]}
        for name, fields, edge_logic, counts, reads in [
            ("set literal", {"set": {"x": 1}}, None, True, False),
            (
                "set reads",
                {"set": {"x": {"+": [{"var": "visits.a"}, 1]}}},
                None,
                True,
                True,
            ),
            ("clear", {"clear": ["x"]}, None, True, False),
            ("say", {"say": "hi"}, None, True, False),
            ("say and a gate", {"say": "hi"}, gate, True, True),
            ("a gate", {}, gate, True, True),
            ("a computed read", {}, computed, True, True),
            ("nothing", {}, None, False, False),
        ]:
            with subtests.test(name):
                definition = _definition(
                    "a",
                    _state("a", transitions=[_edge("b", 1, edge_logic)], **fields),
                    _state("b"),
                )
                assert definition_counts_visits(definition) is counts
                assert definition_reads_visits(definition) is reads

    def test_the_overlay_and_the_file_rule(self):
        counts = visit_overlay({"_visits": {"a": 2, "b": True, "c": -1, 3: 1}})
        assert isinstance(counts, VisitCounts)
        assert counts["a"] == 2 and counts["zzz"] == 0 and "b" not in dict(counts)
        assert visit_overlay({}) == {} and visit_overlay({"_visits": "x"}) == {}
        assert checked_visits(
            {"a": 1, "x": 2, "b": 1.5, "c": True}, {"a", "b", "c"}
        ) == {"a": 1}
        assert checked_visits([1], {"a"}) == {}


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

    @pytest.mark.parametrize(
        "forged", [{"_approval_granted": True}, {"_visits": 1}, {"visits": 1}]
    )
    def test_a_set_key_forged_after_load_cannot_write_an_internal_or_reserved_key(
        self, forged
    ):
        api = _api(
            _definition(
                "a",
                _state("a", transitions=[_edge("b")]),
                _state("b", set={"harmless": 1}),
            )
        )
        cid, _ = api.start_conversation()
        # around the loader: a state mutated after it was judged
        api.fsm_manager.get_fsm_definition(api.fsm_id).states["b"].set = dict(forged)
        with pytest.raises(FSMError, match="may not write or drop"):
            api.advance(cid)
        assert "_approval_granted" not in _raw(api, cid)
        assert api.get_current_state(cid) == "a"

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


class TestSay:
    def test_the_greeting_and_a_step_say_their_text_with_no_model_call(self):
        llm = ScriptedLLM()
        definition = _definition(
            "s",
            _state("s", say="Hello there.", transitions=[_edge("t")]),
            _state("t", say="Second.", transitions=[_edge("u")]),
            _state("u", say="Goodbye."),
        )
        api = _api(definition, llm)
        cid, greeting = api.start_conversation()
        assert greeting == "Hello there."
        assert api.advance(cid).response == "Second."
        step = api.advance(cid)
        assert step.response == "Goodbye." and step.ended
        assert [e["system"] for e in api.get_conversation_history(cid)] == [
            "Hello there.",
            "Second.",
            "Goodbye.",
        ]
        assert llm.call_history == []
        llm.assert_exhausted()

    def test_a_message_turn_says_its_text_and_the_turn_makes_no_model_call(self):
        llm = ScriptedLLM()
        definition = _definition(
            "s",
            _state("s", transitions=[_edge("t")]),
            _state("t", say="Static."),
        )
        api = _api(definition, llm)
        cid, _ = api.start_conversation()
        assert api.converse("hi", cid) == "Static."
        assert api.get_conversation_history(cid)[-1] == {"system": "Static."}
        assert llm.call_history == []

    def test_the_stream_yields_the_text_as_one_chunk_and_stores_it(self):
        llm = ScriptedLLM()
        definition = _definition(
            "s",
            _state("s", transitions=[_edge("t")]),
            _state("t", say="Static."),
        )
        api = _api(definition, llm)
        cid, _ = api.start_conversation()
        assert list(api.converse_stream("hi", cid)) == ["Static."]
        assert api.get_conversation_history(cid)[-1] == {"system": "Static."}
        assert llm.call_history == []

    def test_the_step_stream_yields_the_text_too(self):
        llm = ScriptedLLM()
        definition = _definition(
            "s",
            _state("s", transitions=[_edge("t")]),
            _state("t", say="Static."),
        )
        api = _api(definition, llm)
        cid, _ = api.start_conversation()
        assert list(api.advance_stream(cid)) == ["Static."]
        assert llm.call_history == []

    def test_a_state_without_say_still_asks_the_model(self):
        llm = ScriptedLLM(default_response="generated")
        definition = _definition(
            "s",
            _state("s", response_instructions="Greet.", transitions=[_edge("t")]),
            _state("t"),
        )
        api = _api(definition, llm)
        _, greeting = api.start_conversation()
        assert greeting == "generated" and len(llm.calls("generate_response")) == 1

    @pytest.mark.parametrize("instructions", ["Say hi.", ""])
    def test_say_beside_response_instructions_is_refused_by_the_loader(
        self, instructions
    ):
        data = {
            "name": "X",
            "description": "d",
            "initial_state": "a",
            "states": {
                "a": {
                    "id": "a",
                    "description": "a",
                    "purpose": "p",
                    "say": "hi",
                    "response_instructions": instructions,
                }
            },
        }
        with pytest.raises(ValueError, match="two reply sources"):
            FSMDefinition(**data)
        assert not FSMValidator(data).validate().is_valid


class TestTerminalResult:
    def test_the_advance_result_carries_the_terminal_result(self):
        definition = _definition(
            "a",
            _state("a", transitions=[_edge("b")]),
            _state(
                "b",
                transitions=[_edge("c")],
            ),
            _state("c", result={"status": "failed", "reason": "unknown_target"}),
        )
        api = _api(definition)
        cid, _ = api.start_conversation()
        first = api.advance(cid)
        assert first.result is None and not first.ended
        last = api.advance(cid)
        assert last.ended
        assert last.result is not None
        assert last.result.status is Status.FAILED
        assert last.result.reason is Reason.UNKNOWN_TARGET

    def test_a_terminal_state_with_no_result_reports_none(self):
        definition = _definition(
            "a", _state("a", transitions=[_edge("b")]), _state("b")
        )
        api = _api(definition)
        cid, _ = api.start_conversation()
        step = api.advance(cid)
        assert step.ended and step.result is None

    def test_the_run_loop_reports_it_on_its_last_step(self):
        definition = _definition(
            "a",
            _state("a", transitions=[_edge("b")]),
            _state("b", result={"status": "ok"}),
        )
        api = _api(definition)
        cid, _ = api.start_conversation()
        steps = api.run_until_terminal(cid, max_steps=5)
        assert steps[-1].result is not None and steps[-1].result.status is Status.OK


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

    def test_a_snapshot_without_counts_restarts_them(self, tmp_path):
        store = FileSessionStore(tmp_path)
        api = _api(_looping(), session_store=store)
        cid, _ = api.start_conversation()
        api.advance(cid)
        api.save_session(cid)
        saved = api.load_session(cid)
        assert saved is not None
        saved.metadata.pop("completion_context")
        store.save(cid, saved)
        other = _api(_looping(), session_store=FileSessionStore(tmp_path))
        restored = other.restore_session(cid)
        assert restored is not None
        assert _visits(other, restored[0]) == {}  # restarted, never invented

    def test_a_forged_file_cannot_seed_a_count_for_a_state_that_does_not_exist(
        self, tmp_path
    ):
        store = FileSessionStore(tmp_path)
        api = _api(_looping(), session_store=store)
        cid, _ = api.start_conversation()
        api.save_session(cid)
        saved = api.load_session(cid)
        assert saved is not None
        saved.metadata["completion_context"] = {
            "_visits": {"loop": 2, "ghost": 9, "end": True},
            "_approval_granted": True,
        }
        store.save(cid, saved)
        other = _api(_looping(), session_store=FileSessionStore(tmp_path))
        restored = other.restore_session(cid)
        assert restored is not None
        assert _visits(other, restored[0]) == {"loop": 2}
        assert "_approval_granted" not in _raw(other, restored[0])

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
