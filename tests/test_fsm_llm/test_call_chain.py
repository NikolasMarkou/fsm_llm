"""A chain of ``call`` states and the conversion of a saved ``workflow`` document to one."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fsm_llm import API
from fsm_llm.core.definitions.call_chain import DONE, FAILED, ChainStep, call_chain
from fsm_llm.core.verify.upgrade import upgrade_executable_file
from fsm_llm.engine.executables import ExecutableRegistry
from tests import pattern_runs as runs


def _registry() -> ExecutableRegistry:
    registry = ExecutableRegistry()
    registry.load_sources()
    return registry


def test_a_chain_calls_each_target_and_reads_its_answer() -> None:
    body = call_chain(
        [
            ChainStep(
                "plan", "self_consistency", {"task": "text"}, {"first": "answer"}
            ),
            ChainStep(
                "read",
                "reasoning.analytical",
                {"problem_statement": [("Request", "text"), ("Plan", "first")]},
                {"second": "answer"},
            ),
        ]
    )
    model = runs.ScriptedModel()
    api = API.from_definition(
        {"name": "c", "description": "c", "version": "5.0", **body},
        llm_interface=model,
        targets=_registry(),
    )
    conversation_id, _ = api.start_conversation({"text": "hello"})
    api.run_until_terminal(conversation_id, max_steps=200, dwell_steps=None)

    data = api.get_data(conversation_id)
    assert api.get_current_state(conversation_id) == DONE
    # a pattern's answer and a strategy's solution, both under the output `answer`
    assert data["first"] == "Answer: ok" and data["second"]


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


def test_a_saved_workflow_of_executable_steps_is_converted(tmp_path: Path) -> None:
    path = tmp_path / "flow.json"
    parts = {"task": [{"label": "Request", "key": "text"}]}
    path.write_text(
        json.dumps(_workflow_document({"inputs": {}, "input_parts": parts})),
        encoding="utf-8",
    )

    outcome = upgrade_executable_file(str(path))

    assert outcome.rewritten and outcome.refusal is None
    states = json.loads(path.read_text(encoding="utf-8"))["body"]["fsm"]["states"]
    assert list(states) == ["one_a", "two", DONE, FAILED]
    assert states["two"]["call"]["inputs"]["task"]["cat"][1] == "Request:\n"
    assert states["one_a"]["call"]["returns"] == {"executable_one-a_answer": "answer"}
    assert not upgrade_executable_file(str(path)).rewritten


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
