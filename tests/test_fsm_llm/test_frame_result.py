"""A popped child takes its call the status of its terminal ``result`` when that is a failure."""

from __future__ import annotations

import json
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


@pytest.mark.parametrize(
    "answer_key, got",
    [
        ("out", "declared"),  # the declared answer wins over a key named `answer`
        (None, "shadow"),  # nothing declared: the key named `answer` is the answer
    ],
)
def test_the_declared_answer_of_a_child_wins_over_its_own_key_answer(
    answer_key: str | None, got: str
) -> None:
    child = _child(None).model_copy(deep=True)
    child.states["start"].set = {"answer": "shadow", "out": "declared"}
    host = {
        **_HOST,
        "states": {
            **_HOST["states"],
            "ask": {
                **_HOST["states"]["ask"],
                "call": {
                    "target": "child",
                    "returns": {"got": "answer"},
                    "on_failure": "failed",
                },
            },
        },
    }
    api = API.from_definition(
        host, llm_interface=MockLLM2Interface(), targets=_Declared(child, answer_key)
    )
    conversation_id, _ = api.start_conversation()
    api.run_until_terminal(conversation_id, max_steps=10)

    assert api.get_data(conversation_id).get("got") == got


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


def test_an_output_named_answer_is_the_answer_of_a_target(tmp_path: Any) -> None:
    from fsm_llm.run_cli import _registry

    (tmp_path / "executables").mkdir()
    document = {
        "schema": "fsm-llm/executable",
        "schema_version": "2.0",
        "id": "two_outputs",
        "name": "two_outputs",
        "description": "two outputs",
        "contract": {"inputs": [], "outputs": ["status_note", "answer"]},
        "requires": {"tools": "none"},
        "body": {
            "fsm": {
                "name": "two_outputs",
                "description": "two outputs",
                "version": "5.0",
                "initial_state": "a",
                "states": {
                    "a": {
                        "id": "a",
                        "description": "a",
                        "purpose": "a",
                        "response_instructions": "",
                        "set": {"status_note": "STATUS", "answer": "THE ANSWER"},
                        "transitions": [{"target_state": "b", "description": "b"}],
                    },
                    "b": {
                        "id": "b",
                        "description": "b",
                        "purpose": "b",
                        "response_instructions": "",
                        "result": {"status": "ok"},
                    },
                },
            }
        },
    }
    (tmp_path / "executables" / "two_outputs.json").write_text(
        json.dumps(document), encoding="utf-8"
    )

    resolved = _registry(tmp_path).resolve_target("two_outputs")

    assert resolved is not None and resolved.answer_key == "answer"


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
