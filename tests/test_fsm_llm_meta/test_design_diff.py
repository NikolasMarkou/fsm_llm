"""Tests for ``fsm_llm_design.diff``: no model call.

Every ``TestMutant*`` row names one change the diff must catch. Each asserts the exact
area, op, key and field of the change (not just "something differs"), so an implementation that
ignores that kind of change, reports it under the wrong name or reads the wrong side fails it.
"""

from __future__ import annotations

import pytest

from fsm_llm_design import ArtifactDiff, Change, diff_artifacts
from tests.state_shapes import raw_state


def _fsm() -> dict:
    return {
        "name": "Pizza",
        "description": "Orders a pizza",
        "persona": "friendly",
        "initial_state": "start",
        "version": "6.0",
        "states": {
            "start": {
                "id": "start",
                "description": "Greet the user",
                "conversation": {
                    "purpose": "Say hello",
                    "extraction_instructions": "none",
                    "response_instructions": "Greet them",
                    "required_context_keys": ["size"],
                },
                "transitions": [
                    {
                        "target_state": "ask",
                        "description": "Greeted",
                        "priority": 10,
                        "conditions": [
                            {
                                "description": "size is known",
                                "requires_context_keys": ["size"],
                                "logic": {"==": [{"var": "size"}, "large"]},
                            }
                        ],
                    }
                ],
            },
            "ask": {
                "id": "ask",
                "description": "Ask for toppings",
                "conversation": {
                    "purpose": "Learn toppings",
                    "response_instructions": "Ask for toppings",
                    "classification_extractions": [
                        {
                            "field_name": "intent",
                            "intents": [
                                {"name": "buy", "description": "wants to buy"},
                                {"name": "browse", "description": "just looking"},
                            ],
                            "fallback_intent": "browse",
                        }
                    ],
                },
                "transitions": [
                    {
                        "target_state": "done",
                        "description": "Toppings given",
                        "priority": 20,
                        "conditions": [],
                    }
                ],
            },
            "done": {
                "id": "done",
                "description": "Wrap up",
                "conversation": {
                    "purpose": "Say goodbye",
                    "response_instructions": "Say goodbye",
                },
            },
        },
    }


def _wf() -> dict:
    def state(sid: str, **extra: object) -> dict:
        return raw_state({"id": sid, "description": sid, "purpose": sid, **extra})

    call = {"target": "adapt", "inputs": {"task": {"var": "text"}}}
    return {
        "schema": "fsm-llm/executable",
        "schema_version": "2.0",
        "id": "wf",
        "name": "Wf",
        "description": "Handles complaints",
        "contract": {"inputs": ["text"], "outputs": ["draft"]},
        "body": {
            "fsm": {
                "name": "Wf",
                "description": "Handles complaints",
                "initial_state": "summarize",
                "states": {
                    "summarize": state(
                        "summarize",
                        call=call,
                        transitions=[{"target_state": "done", "priority": 100}],
                    ),
                    "done": state("done"),
                },
            }
        },
    }


def _agent() -> dict:
    return {
        "schema": "fsm-llm/executable",
        "schema_version": "2.0",
        "id": "planner",
        "name": "Planner",
        "description": "Plans a launch",
        "contract": {
            "inputs": ["task"],
            "input_templates": {"task": "Plan a launch for {{request}}."},
        },
        "body": {"extends": "plan_execute", "options": {"max_replans": 2}},
    }


def _one(diff: ArtifactDiff, area: str, op: str, key: str) -> Change:
    hits = [c for c in diff.changes if (c.area, c.op, c.key) == (area, op, key)]
    assert len(hits) == 1, f"expected one {op} {area} {key}, got {diff.changes}"
    return hits[0]


def _fields(change: Change) -> dict[str, str]:
    return {f.name: f.summary for f in change.fields}


class TestNoChange:
    def test_empty_documents_do_not_raise(self):
        assert diff_artifacts("fsm", {}, {}).render() == "No change."
        d = diff_artifacts("fsm", {}, _fsm())
        assert {c.key for c in d.changes if c.area == "state"} == {
            "start",
            "ask",
            "done",
        }

    def test_a_half_written_draft_does_not_raise(self):
        broken = {"states": {"a": "not a dict", "b": {"transitions": "nope"}}}
        diff_artifacts("fsm", broken, _fsm())
        diff_artifacts("workflow", {"body": "x"}, _wf())
        diff_artifacts("agent", {"contract": []}, _agent())

    def test_unknown_kind_and_non_mapping_are_refused(self):
        with pytest.raises(ValueError):
            diff_artifacts("pattern", {}, {})
        with pytest.raises(ValueError):
            diff_artifacts("fsm", [], {})  # type: ignore[arg-type]


class TestOrderAndBounds:
    def _big(self):
        a, b = _fsm(), _fsm()
        b["name"] = "Other"
        b["initial_state"] = "ask"
        b["states"]["new"] = {"id": "new"}
        del b["states"]["done"]
        b["states"]["ask"]["conversation"]["purpose"] = "changed"
        b["states"]["start"]["transitions"][0]["priority"] = 2
        return a, b


class TestHostileText:
    HOSTILE = "ok\x00\x1b[31mred\x1b[0m\x07‮\nnext line\n```\nbad fence\n```<b>x</b>[y]"


class TestWorkflow:
    """A workflow is diffed as its header and the FSM of its body: a step is a state."""
