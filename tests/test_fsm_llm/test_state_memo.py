"""The state blob of a turn filters a context entry once per change (``engine/events.StateMemo``).

A turn logs the state before it and after it. An entry that is the same both times, or the
same as in the turn before, takes its filtered form from the last blob; an entry that changed
passes ``filter_context`` again. Three layers: what "the same" means, the memo against the
plain filter, and a real conversation (the logged blobs equal a blob built with no memo, and
the secret filter runs for the changed entries only). Counts and values, never timing.
"""

from __future__ import annotations

import datetime
from typing import Any, ClassVar
from unittest.mock import patch

import pytest

from fsm_llm import API
from fsm_llm.core import redaction
from fsm_llm.core.redaction import REDACTED
from fsm_llm.engine.events import StateMemo, _same, state_blob
from fsm_llm.runtime import EventLog, EventType, filter_context, to_jsonable
from fsm_llm.testing import MockLLM2Interface
from tests.test_fsm_llm.support import _state

_FSM: dict[str, Any] = {
    "name": "Memo",
    "description": "One state that never leaves",
    "initial_state": "a",
    "states": {
        "a": _state(
            "a",
            response_instructions="Say hello",
            transitions=[
                {
                    "target_state": "b",
                    "description": "go",
                    "conditions": [
                        {"description": "go", "logic": {"==": [{"var": "go"}, 1]}}
                    ],
                }
            ],
        ),
        "b": _state("b", response_instructions="Say bye"),
    },
}


class TestSame:
    @pytest.mark.parametrize(
        "value",
        [
            "text",
            7,
            True,
            None,
            1.5,
            float("nan"),
            b"bytes",
            {"a": [1, {"b": (2, "c")}], "d": None},
            [],
        ],
    )
    def test_a_value_is_the_same_as_its_equal_of_the_same_types(self, value: Any):
        twin = to_jsonable(value) if isinstance(value, (dict, list)) else value
        if isinstance(value, dict):
            twin["a"][1]["b"] = tuple(twin["a"][1]["b"])  # to_jsonable made it a list
        assert _same(value, twin)

    @pytest.mark.parametrize(
        ("old", "new"),
        [
            (1, True),
            (True, 1),
            (1, 1.0),
            (0.0, -0.0),
            ("a", "b"),
            ([1], (1,)),
            (
                {"a": 1, "b": 2},
                {"b": 2, "a": 1},
            ),  # the order decides two keys of one name
            ({"a": [1]}, {"a": [True]}),
            ({1: "a"}, {1: "a"}),  # a key that is not text
            ({"a": 1}, {"a": 1, "b": 2}),
            ([1, 2], [1]),
        ],
    )
    def test_anything_else_is_not(self, old: Any, new: Any):
        assert not _same(old, new)

    def test_a_leaf_that_may_change_in_place_is_never_the_same(self):
        for leaf in ({1}, bytearray(b"x"), object(), datetime.datetime(2026, 1, 1)):
            assert not _same(leaf, leaf)
            assert not _same({"a": [leaf]}, {"a": [leaf]})

    def test_a_value_past_the_node_bound_is_not_the_same(self):
        wide = list(range(20_000))
        assert not _same(wide, list(wide))


class TestTheMemoAgainstTheFilter:
    _STEPS: ClassVar[list[dict[Any, Any]]] = [
        {"name": "Ann", "n": 1, "nested": {"k": [1, 2]}, "api_key": "sk-SECRET-0001"},
        {"name": "Ann", "n": 1, "nested": {"k": [1, 2]}, "api_key": "sk-SECRET-0001"},
        {"name": "Ann", "n": True, "nested": {"k": [1, 2, 3]}, "token": "t", "x": {1}},
        {"n": True, "name": "Bo", "x": {1}},
        {"n": True, "name": "Bo", 7: "a number key", "7": "its text twin"},
        {"n": True, "name": "Bo"},
        {},
        {"password": "p", "deep": {"password": "p", "_internal": 1, "ok": 1.0}},
        {"password": "p", "deep": {"password": "q", "_internal": 1, "ok": -0.0}},
    ]

    def test_every_step_gives_what_the_filter_gives(self):
        memo = StateMemo()
        for raw in self._STEPS:
            safe, plain = memo.filtered(dict(raw)), filter_context(raw)
            assert (safe, list(safe)) == (plain, list(plain))  # the order too

    def test_an_entry_that_is_the_same_is_not_filtered_again(self):
        memo = StateMemo()
        memo.filtered({"a": "x", "b": {"k": 1}, "api_key": "sk-SECRET-0001"})
        with patch.object(redaction, "is_forbidden_context_entry") as judge:
            judge.return_value = False
            again = memo.filtered(
                {"a": "x", "b": {"k": 1}, "api_key": "sk-SECRET-0001"}
            )
            assert judge.call_count == 0
            memo.filtered({"a": "y", "b": {"k": 1}, "api_key": "sk-SECRET-0001"})
            assert [call.args[0] for call in judge.call_args_list] == ["a"]
        assert again["api_key"] == REDACTED

    def test_a_secret_that_arrives_later_is_redacted(self):
        memo = StateMemo()
        memo.filtered({"note": "plain"})
        safe = memo.filtered({"note": "plain", "api_key": "sk-SECRET-0001"})
        assert safe == {"note": "plain", "api_key": REDACTED}
        renamed = memo.filtered({"note": "sk-ant-api03-" + "a" * 40})
        assert renamed == filter_context({"note": "sk-ant-api03-" + "a" * 40})


def _judged(seed: dict[str, Any]) -> tuple[API, str, Any]:
    api = API.from_definition(_FSM, llm_interface=MockLLM2Interface())
    conversation_id, _ = api.start_conversation(seed)
    return api, conversation_id, api.fsm_manager.instances[conversation_id]


class TestARealConversation:
    def test_every_logged_state_is_the_state_built_with_no_memo(self):
        with EventLog() as log:
            api = API.from_definition(
                _FSM, llm_interface=MockLLM2Interface(), event_log=log
            )
            conversation_id, _ = api.start_conversation({"name": "Ann", "n": 1})
            instance = api.fsm_manager.instances[conversation_id]
            expected = []
            for step, delta in enumerate(
                [
                    {},
                    {"api_key": "sk-SECRET-0001"},
                    {"n": True},
                    {"nested": {"a": [1, 2], "_hidden": 1}},
                    {"nested": {"a": [1, 2, 3]}, "name": None},
                    {},
                ]
            ):
                if delta:
                    api.update_context(conversation_id, delta)
                expected.append(to_jsonable(state_blob(instance, api.fsm_definition)))
                api.converse(f"message {step}", conversation_id)
                expected.append(to_jsonable(state_blob(instance, api.fsm_definition)))
            logged = [
                log.get_json(event["state_ref"])
                for event in log.read(conversation_id)
                if event["type"]
                in (EventType.TURN_START.value, EventType.TURN_END.value)
            ]
            assert logged == expected
            assert logged[-1]["context_data"]["api_key"] == REDACTED
            assert logged[-1]["context_data"]["n"] is True

    def test_a_turn_judges_the_entries_that_changed_only(self):
        seed = {f"seed_{n:03d}": f"value {n}" for n in range(200)}
        api, conversation_id, _ = _judged(seed)
        api.converse("one", conversation_id)
        real = redaction.is_forbidden_context_entry
        with patch.object(redaction, "is_forbidden_context_entry", wraps=real) as judge:
            api.converse("two", conversation_id)
            seeds = [c for c in judge.call_args_list if c.args[0] in seed]
            assert seeds == []
            api.update_context(conversation_id, {"seed_007": "changed"})
            judge.reset_mock()
            api.converse("three", conversation_id)
            judged = [c.args[0] for c in judge.call_args_list if c.args[0] in seed]
            assert judged == ["seed_007"]

    def test_the_memo_goes_with_the_conversation(self):
        api, conversation_id, _ = _judged({"a": 1})
        api.converse("one", conversation_id)
        assert conversation_id in api.fsm_manager._state_memos
        api.detach(conversation_id)
        assert api.fsm_manager._state_memos == {}
        api.resume(conversation_id)
        api.converse("two", conversation_id)
        api.end_conversation(conversation_id)
        assert api.fsm_manager._state_memos == {}

    def test_a_manager_no_api_drives_makes_no_memo(self):
        from fsm_llm.core.definitions import FSMDefinition
        from fsm_llm.engine.fsm.manager import FSMManager

        definition = FSMDefinition(**_FSM)
        manager = FSMManager(
            fsm_loader=lambda _id: definition, llm_interface=MockLLM2Interface()
        )
        conversation_id, _ = manager.start_conversation("f")
        manager.process_message(conversation_id, "hello")
        assert manager._state_memos == {}
