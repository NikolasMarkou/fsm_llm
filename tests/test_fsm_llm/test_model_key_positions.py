"""The key names a model-written state may not use are refused at every position, by every gate.

V7, synthesis G5 and the ``call.eval`` gate walk a raw state with one walker
(``core/verify/key_positions.py``). G5 judged a condition by the first segment of a ``var`` path
while the eval gate judged every segment, so a procedure could be stored as verified and then
refused on every run; V7 did not judge extraction names, scope keys, required keys or condition
reads at all.
"""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm.core.definitions import FSMDefinition
from fsm_llm.core.verify.eval_gate import judge_eval_graph, read_graph_value
from fsm_llm.core.verify.executable import load_executable
from fsm_llm.synthesis.policy import SynthesisPolicy, check_policy


def _edge(*conditions: dict[str, Any]) -> dict[str, Any]:
    edge: dict[str, Any] = {"target_state": "b", "description": "go", "priority": 10}
    if conditions:
        edge["conditions"] = [{"description": "when", **c} for c in conditions]
    return edge


def _graph(start: dict[str, Any], handler_only: tuple[str, ...] = ()) -> dict[str, Any]:
    first = {"transitions": [_edge()], **start}
    return {
        "name": "G",
        "description": "d",
        "initial_state": "a",
        "handler_only_keys": list(handler_only),
        "states": {
            "a": {"id": "a", "description": "a", "purpose": "p", **first},
            "b": {"id": "b", "description": "b", "purpose": "p", "say": "ok"},
        },
    }


def _gate(logic: Any) -> dict[str, Any]:
    return {"transitions": [_edge({"logic": logic})]}


def _reads(path: str) -> dict[str, Any]:
    return _gate({"==": [{"var": path}, 1]})


def _in_lambda(path: str) -> dict[str, Any]:
    return _gate({"some": [{"var": "items"}, {"==": [{"var": path}, 1]}]})


def _v7_errors(start: dict[str, Any], handler_only: tuple[str, ...] = ()) -> list[str]:
    document = {
        "schema": "fsm-llm/executable",
        "schema_version": "2.0",
        "id": "h",
        "body": {"fsm": _graph(start, handler_only)},
    }
    _, result = load_executable(document, origin="model", allow={})
    return [e for e in result.errors if "a model may not use it" in e]


def _eval_codes(start: dict[str, Any]) -> tuple[str, ...]:
    value = read_graph_value(_graph(start))
    assert not isinstance(value, str)
    return judge_eval_graph(value, allow=()).codes


def _g5_codes(start: dict[str, Any]) -> set[str]:
    return {f.code for f in check_policy(_graph(start), SynthesisPolicy())}


# (the start state, the refusal code of the name it holds)
_EXPRESSIONS = {
    "condition-secret-segment": (_reads("cfg.api_key"), "secret-key"),
    "condition-internal-segment": (_reads("cfg._hidden"), "internal-key"),
    "condition-lambda-body": (_in_lambda("_hidden"), "internal-key"),
    "condition-deep-segment": (_reads("cfg.inner.system_flag"), "internal-key"),
    "set-internal-segment": ({"set": {"out": {"var": "cfg._hidden"}}}, "internal-key"),
}


@pytest.mark.parametrize(
    ("start", "code"), _EXPRESSIONS.values(), ids=list(_EXPRESSIONS)
)
class TestEverySegmentOfAVarPathIsJudged:
    def test_by_g5(self, start, code):
        assert code in _g5_codes(start)

    def test_by_the_eval_gate(self, start, code):
        assert code in _eval_codes(start)

    def test_by_v7(self, start, code):
        assert _v7_errors(start)


def _field(**entry: Any) -> dict[str, Any]:
    return {
        "field_extractions": [
            {
                "field_name": "city",
                "field_type": "str",
                "extraction_instructions": "x",
                **entry,
            }
        ]
    }


def _classification(**entry: Any) -> dict[str, Any]:
    return {
        "classification_extractions": [
            {
                "field_name": "intent",
                "intents": [
                    {"name": "yes", "description": "y"},
                    {"name": "no", "description": "n"},
                ],
                "fallback_intent": "no",
                **entry,
            }
        ]
    }


# (the start state, the name V7 must refuse)
_NAMED = {
    "field-name-secret": (_field(field_name="api_key"), "api_key"),
    "field-name-internal": (_field(field_name="_hidden"), "_hidden"),
    "field-context-keys": (_field(context_keys=["password"]), "password"),
    "classification-field": (_classification(field_name="password"), "password"),
    "classification-context-keys": (
        _classification(context_keys=["_hidden"]),
        "_hidden",
    ),
    "required-keys": ({"required_context_keys": ["password"]}, "password"),
    "scope-read": ({"context_scope": {"read_keys": ["password"]}}, "password"),
    "scope-write": ({"context_scope": {"write_keys": ["_hidden"]}}, "_hidden"),
    "condition-required": (
        {"transitions": [_edge({"requires_context_keys": ["api_key"]})]},
        "api_key",
    ),
    "condition-read": (_reads("_approval_granted"), "_approval_granted"),
    "condition-missing": (_gate({"missing": ["password"]}), "password"),
    "condition-reserved": (_reads("agent_trace"), "agent_trace"),
    "llm-result-key": ({"llm": {"plain": True, "result_key": "api_key"}}, "api_key"),
    "call-result-key": (
        {"call": {"target": "t", "on_failure": "b", "result_key": "password"}},
        "password",
    ),
}


@pytest.mark.parametrize(("start", "name"), _NAMED.values(), ids=list(_NAMED))
def test_v7_refuses_the_name_where_it_stands(start, name):
    errors = _v7_errors(start)
    assert any(
        e.startswith("[model]") and f"state 'a': key {name!r}" in e for e in errors
    ), errors


class TestWhatStaysAllowed:
    def test_v7_allows_a_condition_that_reads_the_visit_counter(self):
        assert _v7_errors(_gate({"<": [{"var": "visits.a"}, 3]})) == []

    def test_the_eval_gate_allows_a_condition_that_reads_the_visit_counter(self):
        codes = _eval_codes(_gate({"<": [{"var": "visits.a"}, 3]}))
        assert "reserved-key" not in codes

    def test_g5_still_refuses_the_visit_counter(self):
        assert "reserved-key" in _g5_codes(_gate({"<": [{"var": "visits.a"}, 3]}))

    def test_v7_still_refuses_the_visit_counter_in_a_set_expression(self):
        assert _v7_errors({"set": {"out": {"var": "visits.a"}}})

    def test_v7_allows_a_condition_that_reads_a_handler_only_key(self):
        start = _reads("approval_granted")
        assert _v7_errors(start, ("approval_granted",)) == []

    def test_v7_allows_a_condition_that_requires_a_handler_only_key(self):
        start = {"transitions": [_edge({"requires_context_keys": ["host_ready"]})]}
        assert _v7_errors(start, ("host_ready",)) == []

    @pytest.mark.parametrize(
        "start",
        [
            _field(context_keys=["country"]),
            _classification(),
            {"context_scope": {"read_keys": ["city"], "write_keys": ["country"]}},
            {"required_context_keys": ["city"]},
            _reads("order.total"),
            _in_lambda("price"),
        ],
        ids=["field", "classification", "scope", "required", "dotted", "lambda"],
    )
    def test_ordinary_names_pass_all_three(self, start):
        assert _v7_errors(start) == []
        refused = {"reserved-key", "internal-key", "secret-key"}
        assert not refused & _g5_codes(start)
        assert not refused & set(_eval_codes(start))

    def test_an_operator_document_is_not_judged(self):
        assert FSMDefinition(**_graph(_reads("cfg._hidden")))
