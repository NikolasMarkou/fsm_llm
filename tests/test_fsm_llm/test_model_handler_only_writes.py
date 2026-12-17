"""A model-written state may not write a handler-only key through its form or a classification.

``set``, ``clear`` and ``call.returns`` were judged; the ``result_key`` of a ``call`` or ``llm``
state and the ``field_name`` of a classification write a key too, and all three model-origin
gates (V7, synthesis G5, the ``call.eval`` gate) let them replace a host-owned flag.
"""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm.core.definitions import FSMDefinition
from fsm_llm.core.verify.eval_gate import judge_eval_graph, read_graph_value
from fsm_llm.core.verify.executable import load_executable
from fsm_llm.synthesis.policy import SynthesisPolicy, check_policy

_HOST_KEY = "approval_granted"


def _edge(target: str, priority: int, logic: dict[str, Any] | None = None) -> dict:
    edge: dict[str, Any] = {
        "target_state": target,
        "description": "go",
        "priority": priority,
    }
    if logic is not None:
        edge["conditions"] = [{"description": "when", "logic": logic}]
    return edge


def _call(key: str | None) -> dict[str, Any]:
    read = {"var": f"{key or 'call_result'}.status"}
    config: dict[str, Any] = {"target": "t", "on_failure": "f"}
    if key is not None:
        config["result_key"] = key
    return {
        "call": config,
        "transitions": [
            _edge("f", 5, {"in": [read, ["failed", "aborted"]]}),
            _edge("b", 10, {"==": [read, "ok"]}),
        ],
    }


def _llm(key: str | None) -> dict[str, Any]:
    tool = {
        "type": "function",
        "function": {
            "name": "t",
            "description": "d",
            "parameters": {"type": "object", "properties": {}},
        },
    }
    config: dict[str, Any] = {"tools": [tool]}
    if key is not None:
        config["result_key"] = key
    return {"llm": config, "transitions": [_edge("b", 10)]}


def _classification(key: str) -> dict[str, Any]:
    return {
        "classification_extractions": [
            {
                "field_name": key,
                "intents": [
                    {"name": "yes", "description": "y"},
                    {"name": "no", "description": "n"},
                ],
                "fallback_intent": "no",
            }
        ],
        "transitions": [_edge("b", 10)],
    }


def _graph(start: dict[str, Any], handler_only: list[str]) -> dict[str, Any]:
    states = {
        "a": {"id": "a", "description": "a", "purpose": "p", **start},
        "b": {"id": "b", "description": "b", "purpose": "p", "say": "ok"},
    }
    if "call" in start:
        states["f"] = {"id": "f", "description": "f", "purpose": "p", "say": "no"}
    return {
        "name": "G",
        "description": "d",
        "initial_state": "a",
        "handler_only_keys": handler_only,
        "states": states,
    }


def _v7_errors(graph: dict[str, Any]) -> list[str]:
    document = {
        "schema": "fsm-llm/executable",
        "schema_version": "2.0",
        "id": "h",
        "requires": {"tools": ["t"], "executables": ["t"]}
        if "llm" in graph["states"]["a"]
        else {"executables": ["t"]},
        "body": {"fsm": graph},
    }
    _, result = load_executable(
        document, origin="model", allow={"tools": ["t"], "executables": ["t"]}
    )
    return [e for e in result.errors if "handler-only" in e]


def _eval_codes(graph: dict[str, Any]) -> tuple[str, ...]:
    value = read_graph_value(graph)
    assert not isinstance(value, str)
    return judge_eval_graph(value, allow={"t"}).codes


def _g5_codes(graph: dict[str, Any]) -> list[str]:
    policy = SynthesisPolicy(allowed_tools=frozenset({"t"}))
    return [finding.code for finding in check_policy(graph, policy)]


_WRITES = {
    "call-result-key": _call(_HOST_KEY),
    "llm-result-key": _llm(_HOST_KEY),
    "classification-field": _classification(_HOST_KEY),
}


@pytest.mark.parametrize("start", _WRITES.values(), ids=list(_WRITES))
class TestAHandlerOnlyKeyIsRefused:
    def test_the_document_loads_for_an_operator(self, start):
        assert FSMDefinition(**_graph(start, [_HOST_KEY]))

    def test_by_v7(self, start):
        errors = _v7_errors(_graph(start, [_HOST_KEY]))
        assert any(_HOST_KEY in e and e.startswith("[model]") for e in errors), errors

    def test_by_the_eval_gate(self, start):
        assert "handler-only-key" in _eval_codes(_graph(start, [_HOST_KEY]))

    def test_by_g5(self, start):
        assert "handler-only-key" in _g5_codes(_graph(start, [_HOST_KEY]))


@pytest.mark.parametrize("start", _WRITES.values(), ids=list(_WRITES))
class TestTheSameKeyUnlisted:
    def test_v7_does_not_call_it_handler_only(self, start):
        assert _v7_errors(_graph(start, [])) == []

    def test_the_eval_gate_does_not_call_it_handler_only(self, start):
        assert "handler-only-key" not in _eval_codes(_graph(start, []))

    def test_g5_does_not_call_it_handler_only(self, start):
        assert "handler-only-key" not in _g5_codes(_graph(start, []))


@pytest.mark.parametrize(
    ("start", "default"),
    [(_call(None), "call_result"), (_llm(None), "completion_result")],
    ids=["call", "llm"],
)
def test_a_default_result_key_is_judged_as_the_key_it_is(start, default):
    graph = _graph(start, [default])
    assert any(default in e for e in _v7_errors(graph))
    assert "handler-only-key" in _g5_codes(graph)
