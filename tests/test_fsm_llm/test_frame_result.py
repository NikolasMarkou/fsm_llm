"""A popped child takes its call the status of its terminal ``result`` when that is a failure."""

from __future__ import annotations

from typing import Any

from fsm_llm import API
from fsm_llm.core.definitions import FSMDefinition
from fsm_llm.engine.kinds.targets import ResolvedTarget
from fsm_llm.testing import MockLLM2Interface
from tests.state_shapes import raw_state


def _leaf(name: str, **extra: Any) -> dict[str, Any]:
    return raw_state(
        {
            "id": name,
            "description": name,
            "purpose": name,
            "response_instructions": "",
            **extra,
        }
    )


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
    "version": "6.0",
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


class _Declared(_Resolver):
    """A child that declares the key it keeps its answer in."""

    def __init__(self, child: FSMDefinition, answer_key: str | None) -> None:
        super().__init__(child)
        self.answer_key = answer_key

    def resolve_target(
        self, target_id: str, *, conversation_id: str | None = None
    ) -> ResolvedTarget:
        return ResolvedTarget(
            self.child, None, None, answer_key=self.answer_key, outputs=("out",)
        )


class _OnlyChild(_Resolver):
    def resolve_target(
        self, target_id: str, *, conversation_id: str | None = None
    ) -> ResolvedTarget | None:
        return super().resolve_target(target_id) if target_id == "child" else None


def test_a_failed_child_gives_its_call_the_reason_of_its_own_step() -> None:
    # the child fails at a call of its own; its one failed terminal state has no reason
    child = FSMDefinition(
        name="child",
        description="One failing call",
        initial_state="start",
        version="5.0",
        states={
            "start": _leaf(
                "start",
                call={"target": "nothing", "on_failure": "lost"},
                transitions=[_edge("lost", 100, "failed", "aborted")],
            ),
            "lost": _leaf("lost", result={"status": "failed"}),
        },
    )
    api = API.from_definition(
        _HOST, llm_interface=MockLLM2Interface(), targets=_OnlyChild(child)
    )
    conversation_id, _ = api.start_conversation()
    api.run_until_terminal(conversation_id, max_steps=10)

    result = api.get_data(conversation_id)["call_result"]
    assert (result["status"], result["reason"]) == ("failed", "unknown_target")


def test_the_failure_of_the_state_the_run_ended_on_is_preferred() -> None:
    from fsm_llm.core.codes import Reason
    from fsm_llm.core.definitions.results import last_failure_reason

    data = {
        "a_result": {"status": "failed", "state": "a", "reason": "unexpected_error"},
        "b_result": {"status": "failed", "state": "b", "reason": "return_keys_missing"},
    }

    assert last_failure_reason(data) is Reason.RETURN_KEYS_MISSING
    assert last_failure_reason(data, entered_from=["a"]) is Reason.UNEXPECTED_ERROR
    assert last_failure_reason(data, entered_from=["c"]) is Reason.RETURN_KEYS_MISSING
