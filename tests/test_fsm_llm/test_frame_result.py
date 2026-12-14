"""A popped child takes its call the status of its terminal ``result`` when that is a failure."""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm import API
from fsm_llm.core.definitions import FSMDefinition
from fsm_llm.engine.kinds.targets import ResolvedTarget
from fsm_llm.testing import MockLLM2Interface


def _leaf(name: str, **extra: Any) -> dict[str, Any]:
    return {
        "id": name,
        "description": name,
        "purpose": name,
        "response_instructions": "",
        **extra,
    }


def _edge(to: str, priority: int, *statuses: str) -> dict[str, Any]:
    return {
        "target_state": to,
        "description": to,
        "priority": priority,
        "conditions": [
            {
                "description": to,
                "logic": {"in": [{"var": "call_result.status"}, list(statuses)]},
            }
        ],
    }


def _child(result: dict[str, Any] | None) -> FSMDefinition:
    end = _leaf("end", **({} if result is None else {"result": result}))
    start = _leaf(
        "start",
        set={"found": "yes"},
        transitions=[{"target_state": "end", "description": "go", "priority": 100}],
    )
    return FSMDefinition(
        name="child",
        description="One silent step",
        initial_state="start",
        version="5.0",
        states={"start": start, "end": end},
    )


class _Resolver:
    def __init__(self, child: FSMDefinition) -> None:
        self.child = child

    def resolve_target(
        self, target_id: str, *, conversation_id: str | None = None
    ) -> ResolvedTarget:
        return ResolvedTarget(self.child, None, None)


_HOST = {
    "name": "host",
    "description": "One call",
    "initial_state": "ask",
    "version": "5.0",
    "states": {
        "ask": _leaf(
            "ask",
            call={
                "target": "child",
                "returns": {"got": "found"},
                "on_failure": "failed",
            },
            transitions=[
                _edge("done", 100, "ok"),
                _edge("failed", 200, "failed", "aborted"),
            ],
        ),
        "done": _leaf("done"),
        "failed": _leaf("failed"),
    },
}


@pytest.mark.parametrize(
    "result, status, reason, state, got",
    [
        (None, "ok", None, "done", "yes"),
        ({"status": "ok"}, "ok", None, "done", "yes"),
        ({"status": "failed"}, "failed", None, "failed", None),
        (
            {"status": "aborted", "reason": "budget_spent"},
            "aborted",
            "budget_spent",
            "failed",
            None,
        ),
    ],
)
def test_the_terminal_result_of_the_child_is_the_status_of_the_call(
    result: dict[str, Any] | None,
    status: str,
    reason: str | None,
    state: str,
    got: str | None,
) -> None:
    api = API.from_definition(
        _HOST, llm_interface=MockLLM2Interface(), targets=_Resolver(_child(result))
    )
    conversation_id, _ = api.start_conversation()
    api.run_until_terminal(conversation_id, max_steps=10)

    data = api.get_data(conversation_id)
    assert (data["call_result"]["status"], data["call_result"]["reason"]) == (
        status,
        reason,
    )
    assert api.get_current_state(conversation_id) == state
    assert data.get("got") == got
