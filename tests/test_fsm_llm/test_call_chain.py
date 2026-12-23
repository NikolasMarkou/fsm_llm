"""A chain of ``call`` states and the conversion of a saved ``workflow`` document to one."""

from __future__ import annotations

from typing import Any

from fsm_llm.core.definitions.call_chain import DONE, ChainStep, call_chain, edge
from fsm_llm.engine.executables import ExecutableRegistry
from tests import pattern_runs as runs


def _registry() -> ExecutableRegistry:
    registry = ExecutableRegistry()
    registry.load_sources()
    return registry


def test_an_empty_chain_is_done_at_once() -> None:
    assert list(call_chain([])["states"]) == [DONE]


def test_an_edge_is_described_by_its_target_or_by_its_own_text() -> None:
    assert edge("b", 2, text="go") == {
        "target_state": "b",
        "description": "go",
        "priority": 2,
    }
    gated = edge("b", 1, {"var": "x"}, requires=["x"])
    assert gated["description"] == "to b"
    assert gated["conditions"] == [
        {"description": "to b", "logic": {"var": "x"}, "requires_context_keys": ["x"]}
    ]


def _workflow_document(second: dict[str, Any]) -> dict[str, Any]:
    step = {
        "type": "ExecutableStep",
        "target": "self_consistency",
        "inputs": {"task": "text"},
        "returns": {},
        "error_step_id": None,
    }
    return {
        "schema": "fsm-llm/executable",
        "schema_version": "2.0",
        "id": "flow",
        "name": "Flow",
        "description": "Two steps",
        "contract": {"inputs": ["text"], "outputs": ["executable_two_answer"]},
        "requires": {"tools": "none", "executables": ["self_consistency"]},
        "body": {
            "initial_step_id": "one-a",
            "steps": {
                "one-a": {**step, "success_step_id": "two"},
                "two": {**step, "success_step_id": "done", **second},
                "done": {"type": "AutoStep", "next_step_id": ""},
            },
        },
    }


def test_a_failed_chain_reports_the_reason_of_its_step() -> None:
    from fsm_llm.core.codes import Reason, Status
    from fsm_llm.core.definitions.executable import parse_executable
    from fsm_llm.engine.context import RunContext
    from fsm_llm.engine.executables import GraphExecutable

    body = call_chain([ChainStep("only", "react", {"task": "text"}, {"a": "answer"})])
    envelope = parse_executable(
        {
            "schema": "fsm-llm/executable",
            "schema_version": "2.0",
            "id": "chain",
            "name": "chain",
            "description": "one step",
            "contract": {"inputs": ["text"], "outputs": ["a"]},
            "requires": {"tools": "none", "executables": ["react"]},
            "body": {"fsm": {"name": "chain", "description": "c", **body}},
        }
    )
    result = GraphExecutable(envelope).run(
        {"text": "hi"},
        context=RunContext(llm_interface=runs.ScriptedModel(), registry=_registry()),
    )

    # `react` is no frame: the step's own reason, not a missing declared output
    assert (result.status, result.reason) == (Status.FAILED, Reason.PUSH_FAILED)
    assert result.detail["missing"] == ["a"]
