"""A chain of ``call`` states and the conversion of a saved ``workflow`` document to one."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fsm_llm.core.definitions.call_chain import DONE, ChainStep, call_chain
from fsm_llm.core.verify.upgrade import upgrade_executable_file
from fsm_llm.engine.executables import ExecutableRegistry
from tests import pattern_runs as runs


def _registry() -> ExecutableRegistry:
    registry = ExecutableRegistry()
    registry.load_sources()
    return registry


def test_an_empty_chain_is_done_at_once() -> None:
    assert list(call_chain([])["states"]) == [DONE]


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


def test_a_workflow_of_host_functions_is_refused_and_left_as_it_was(
    tmp_path: Path,
) -> None:
    path = tmp_path / "flow.json"
    document = _workflow_document({"type": "ConditionStep", "condition": "is_big"})
    path.write_text(json.dumps(document), encoding="utf-8")
    before = path.read_bytes()

    outcome = upgrade_executable_file(str(path))

    assert not outcome.rewritten and "executable steps" in (outcome.refusal or "")
    assert path.read_bytes() == before


def _converted(tmp_path: Path, document: dict[str, Any]) -> Any:
    path = tmp_path / "flow.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    outcome = upgrade_executable_file(str(path))
    return outcome, path


def test_a_target_a_call_cannot_run_is_refused_per_step(tmp_path: Path) -> None:
    document = _workflow_document({"target": "reasoning.solve"})
    document["body"]["steps"]["one-a"]["target"] = "reasoning.simple_calculator"

    outcome, _ = _converted(tmp_path, document)

    assert not outcome.rewritten
    assert [
        line.split(":")[0].removeprefix("[schema] ") for line in outcome.report.errors
    ] == [
        "step 'one-a'",
        "step 'two'",
    ]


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
