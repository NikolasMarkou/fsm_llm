"""A ``call`` state hands the PERSON to another graph and takes them back.

One ``api.converse`` reaches whoever is on top: the child asks its own questions over several
turns, gets only the inputs the call names, and the parent gets back only the returns it names.
"""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm import API
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.testing import ScriptedLLM

_REC = {"var": "rec.status"}


def _known(key: str) -> dict[str, Any]:
    return {"!=": [{"var": key}, None]}


def _state(
    state_id: str,
    *edges: tuple[str, str, Any],
    says: str | None = None,
    asks: str | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """*edges*: (target, required key, logic); *says*: the reply; *asks*: the key extracted."""
    state: dict[str, Any] = {"id": state_id, "description": state_id, **extra}
    if says is not None:
        state["conversation"] = {"purpose": says, "response_instructions": says}
        if asks is not None:
            state["conversation"]["extraction_instructions"] = f"Extract {asks}"
            state["conversation"]["required_context_keys"] = [asks]
    state["transitions"] = [
        {
            "target_state": target,
            "description": f"to {target}",
            "priority": n,
            "conditions": [
                {"description": key, "requires_context_keys": [key], "logic": logic}
            ],
        }
        for n, (target, key, logic) in enumerate(edges)
    ]
    return state


def _fsm(name: str, *states: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": name,
        "description": name,
        "initial_state": states[0]["id"],
        "states": {state["id"]: state for state in states},
    }


def _document(
    target: str, inputs: list[str], outputs: list[str], fsm: dict[str, Any]
) -> dict[str, Any]:
    return {
        "schema": "fsm-llm/executable",
        "schema_version": "2.0",
        "id": target,
        "name": fsm["name"],
        "description": fsm["description"],
        "lifecycle": "draft",
        "contract": {"inputs": inputs, "outputs": outputs},
        "body": {"fsm": fsm},
    }


def _hand_over(target: str, inputs: list[str], returns: list[str]) -> dict[str, Any]:
    return _state(
        "special",
        ("done", "rec", {"==": [_REC, "ok"]}),
        ("sorry", "rec", {"in": [_REC, ["failed", "aborted"]]}),
        call={
            "target": target,
            "inputs": inputs,
            "returns": {key: key for key in returns},
            "result_key": "rec",
            "on_failure": "sorry",
        },
    )


_SPECIALIST = _document(
    "shop.specialist",
    ["customer"],
    ["budget", "os_name"],
    _fsm(
        "Specialist",
        _state("ask", ("os", "budget", _known("budget")), says="ask", asks="budget"),
        _state("os", ("bye", "os_name", _known("os_name")), says="os", asks="os_name"),
        _state("bye", says="bye"),
    ),
)


def _main(target: str = "shop.specialist") -> dict[str, Any]:
    return _fsm(
        "Main",
        _state(
            "hi",
            ("special", "customer", _known("customer")),
            says="hi",
            asks="customer",
        ),
        _hand_over(target, ["customer"], ["budget", "os_name"]),
        _state("done", says="done"),
        _state("sorry", says="sorry"),
    )


class _Person(ScriptedLLM):
    """Extracts from the message under way: ``key=value``. The reply is the state's name."""

    def __init__(self) -> None:
        super().__init__(
            extraction_data={},
            responses={s: s for s in ("hi", "ask", "os", "bye", "done", "sorry")},
        )

    def hears(self, message: str) -> str:
        key, _, value = message.partition("=")
        self.extraction_data = {key: value} if value else {}
        return message


@pytest.fixture
def person() -> _Person:
    return _Person()


def _api(person: _Person, main: dict[str, Any], *documents: dict[str, Any]) -> API:
    registry = ExecutableRegistry()
    for document in documents:
        registry.add_document(document)
    return API.from_definition(main, llm_interface=person, targets=registry)


def _talk(api: API, person: _Person, cid: str, message: str) -> tuple[str, str, int]:
    reply = api.converse(person.hears(message), cid)
    return reply, api.get_current_state(cid), api.get_stack_depth(cid)


def test_the_person_talks_to_the_child_and_comes_back(person: _Person) -> None:
    api = _api(person, _main(), _SPECIALIST)
    cid, opening = api.start_conversation({"note": "the parent's own"})
    assert (opening, api.get_stack_depth(cid)) == ("hi", 1)

    assert _talk(api, person, cid, "customer=Al") == ("ask", "ask", 2)
    assert api.get_data(cid) == {"customer": "Al"}  # the named input, nothing else
    assert _talk(api, person, cid, "budget=1000") == ("os", "os", 2)
    api.update_context(cid, {"scratch": "the child's own"})
    assert _talk(api, person, cid, "os_name=linux") == ("bye", "special", 1)

    data = api.get_data(cid)
    record = data.pop("rec")
    assert (record["status"], record["target"]) == ("ok", "shop.specialist")
    assert data == {  # the named returns, nothing else
        "note": "the parent's own",
        "customer": "Al",
        "budget": "1000",
        "os_name": "linux",
    }
    assert _talk(api, person, cid, "thanks") == ("done", "done", 1)
    assert api.has_conversation_ended(cid)


def test_two_conversations_are_handed_over_apart(person: _Person) -> None:
    api = _api(person, _main(), _SPECIALIST)
    first, second = api.start_conversation()[0], api.start_conversation()[0]
    _talk(api, person, first, "customer=Al")
    _talk(api, person, second, "customer=Bo")
    assert _talk(api, person, first, "budget=1") == ("os", "os", 2)
    assert api.get_current_state(second) == "ask"
    assert api.get_data(second) == {"customer": "Bo"}


def test_a_child_hands_over_again_and_the_values_come_back_through_each(
    person: _Person,
) -> None:
    middle = _document(
        "shop.middle",
        ["customer"],
        ["budget", "os_name"],
        _fsm(
            "Middle",
            _hand_over("shop.specialist", ["customer"], ["budget", "os_name"]),
            _state("done"),
            _state("sorry", result={"status": "failed"}),
        ),
    )
    api = _api(person, _main("shop.middle"), _SPECIALIST, middle)
    cid, _ = api.start_conversation()
    _talk(api, person, cid, "customer=Al")
    api.run_until_terminal(cid, max_steps=4, stop_at_conversation=True)
    assert (api.get_current_state(cid), api.get_stack_depth(cid)) == ("ask", 3)
    _talk(api, person, cid, "budget=1000")
    _talk(api, person, cid, "os_name=linux")
    api.run_until_terminal(cid, max_steps=4, stop_at_conversation=True)
    assert (api.get_current_state(cid), api.get_stack_depth(cid)) == ("done", 1)
    assert api.get_data(cid)["os_name"] == "linux"
