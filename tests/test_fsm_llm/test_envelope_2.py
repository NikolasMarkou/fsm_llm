"""Envelope 2.0: one envelope, one graph body, a label read off the shape, 1.x read by converting."""

from __future__ import annotations

from types import MappingProxyType
from typing import Any

import pytest

from fsm_llm.core.definitions import executable as ex
from fsm_llm.core.definitions import executable_instance as ei
from fsm_llm.core.verify.executable import load_executable, read_envelope

_FSM: dict[str, Any] = {
    "name": "mini",
    "description": "two states",
    "initial_state": "a",
    "states": {
        "a": {
            "id": "a",
            "description": "d",
            "purpose": "p",
            "response_instructions": "say hello",
            "transitions": [{"target_state": "b", "description": "go"}],
        },
        "b": {
            "id": "b",
            "description": "d",
            "purpose": "p",
            "response_instructions": "say bye",
        },
    },
}
_STEPS = {"one": {"type": "AutoStep", "name": "One", "next_step_id": ""}}
_DECL = {"aliases": ["m"], "solution_key": "answer"}


def _doc(body: dict[str, Any] | None = None, /, **over: Any) -> dict[str, Any]:
    document: dict[str, Any] = {
        "schema": "fsm-llm/executable",
        "schema_version": "2.0",
        "id": "mini",
        "body": {"fsm": _FSM} if body is None else body,
    }
    document.update(over)
    return document


def _old(kind: str, body: dict[str, Any], **over: Any) -> dict[str, Any]:
    document = _doc(body, **over)
    del document["schema_version"]
    return {**document, "kind": kind}


def _graph(**extra: Any) -> dict[str, Any]:
    return {"fsm": _FSM, **extra}


def _workflow(**over: Any) -> dict[str, Any]:
    return _doc({"initial_step_id": "one", "steps": _STEPS}, **over)


_OPTIONS = {"type": "object", "properties": {"n": {"type": "integer"}}}

#: (document, label). Every mark of the shape, and what declares nothing.
_LABELS = {
    "fsm": (_doc(), "fsm"),
    "strategy": (_doc(_graph(strategy=_DECL)), "strategy"),
    "procedure": (_doc(metadata={"provenance": {}}), "procedure"),
    "agent_empty": (_doc(_graph(agent={})), "pattern"),
    "options": (_doc(_graph(options_schema=_OPTIONS, options={"n": 1})), "pattern"),
    "variants": (_doc(_graph(variants={"v": []})), "pattern"),
    "preset": (_doc({"extends": "base"}), "pattern"),
    "empty_schema": (_doc(_graph(options_schema={"type": "object"})), "fsm"),
    "empty_variants": (_doc(_graph(variants={})), "fsm"),
    "pattern_beats_procedure": (
        _doc(_graph(agent={}), metadata={"provenance": {}}),
        "pattern",
    ),
    "strategy_beats_procedure": (
        _doc(_graph(strategy=_DECL), metadata={"provenance": {}}),
        "strategy",
    ),
    "workflow": (_workflow(), "workflow"),
    "workflow_beats_procedure": (
        _workflow(metadata={"provenance": {}}),
        "workflow",
    ),
}


def test_the_envelope_has_no_kind_and_reads_2_0() -> None:
    assert "kind" not in ex.ExecutableEnvelope.model_fields
    assert ex.ENVELOPE_SCHEMA_VERSION_DEFAULT == "2.0"
    assert ex.ENVELOPE_SCHEMA_VERSION_OLDEST == "2.0"


@pytest.mark.parametrize("case", _LABELS)
def test_the_label_is_the_shape_raw_parsed_and_after_a_round_trip(case: str) -> None:
    document, label = _LABELS[case]
    assert ex.adapter_label(document) == label
    envelope = ex.parse_executable(document)
    assert ex.adapter_label(envelope) == label
    # a full dump writes every default: it must not add a mark
    dumped = envelope.model_dump(mode="json", by_alias=True)
    assert ex.adapter_label(dumped) == label
    assert ex.adapter_label(ex.parse_executable(dumped)) == label


def test_an_empty_agent_block_is_part_of_the_template_identity() -> None:
    plain = ei.identity_of(ex.parse_executable(_doc())).template_identity
    marked = ei.identity_of(
        ex.parse_executable(_doc(_graph(agent={})))
    ).template_identity
    assert plain != marked


@pytest.mark.parametrize(
    ("body", "text"),
    [
        (_graph(strategy=_DECL, agent={}), "strategy declaration does not go with"),
        (_graph(strategy=_DECL, variants={"v": []}), "does not go with"),
        (
            _graph(strategy=_DECL, options_schema=_OPTIONS, options={"n": 1}),
            "does not go with",
        ),
        ({"extends": "base", "strategy": _DECL}, "does not go with"),
        ({"extends": "base", "agent": {}}, "a preset adds only options"),
        ({}, "exactly one of fsm and extends"),
        (_graph(run={}), "body.run: Extra inputs"),
        (_graph(agent={"agent_type": "mini"}), "body.agent.agent_type: Extra inputs"),
        (_graph(agent={"run_output_keys": []}), "run_output_keys: Extra inputs"),
        (_graph(agent={"seconds_exempt": []}), "seconds_exempt: Extra inputs"),
    ],
)
def test_a_body_2_0_cannot_say_is_refused(body: dict[str, Any], text: str) -> None:
    with pytest.raises(ex.ExecutableDocumentError) as raised:
        ex.parse_executable(_doc(body))
    assert text in str(raised.value)


def test_requires_has_no_handlers() -> None:
    with pytest.raises(ex.ExecutableDocumentError) as raised:
        ex.parse_executable(_doc(requires={"handlers": []}))
    assert "requires.handlers: Extra inputs" in str(raised.value)


def test_the_path_of_a_body_error_holds_no_union_tag() -> None:
    for document, path in [
        (_doc(_graph(nope=1)), "body.nope: "),
        (_workflow(body={"initial_step_id": "one", "steps": {}}), "body.steps: "),
    ]:
        with pytest.raises(ex.ExecutableDocumentError) as raised:
            ex.parse_executable(document)
        assert raised.value.problems[0].startswith(path), raised.value.problems


def test_a_workflow_takes_no_variables_and_has_no_graph() -> None:
    with pytest.raises(ex.ExecutableDocumentError, match="takes no variables"):
        ex.parse_executable(_workflow(variables=["tone"]))
    with pytest.raises(TypeError, match="has no graph"):
        _ = ex.parse_executable(_workflow()).graph


@pytest.mark.parametrize(
    ("kind", "body", "label"),
    [
        ("fsm", {"fsm": _FSM}, "fsm"),
        ("strategy", _graph(strategy=_DECL), "strategy"),
        ("procedure", {"fsm": _FSM, "provenance": {"by": "x"}}, "procedure"),
        ("pattern", {"fsm": _FSM}, "pattern"),
        ("pattern", _graph(options_schema={"type": "object"}), "pattern"),
        ("pattern", _graph(variants={}), "pattern"),
        ("workflow", {"initial_step_id": "one", "steps": _STEPS}, "workflow"),
    ],
)
def test_a_1_x_document_loads_and_keeps_its_label(
    kind: str, body: dict[str, Any], label: str
) -> None:
    envelope, report = load_executable(_old(kind, body))
    assert envelope is not None, report.errors
    assert ex.adapter_label(envelope) == label
    # the converter is the reader: the converted document has the same identity
    again = read_envelope(envelope.model_dump(mode="json", by_alias=True))
    assert ei.identity_of(again) == ei.identity_of(envelope)


@pytest.mark.parametrize("provenance", [{"n": 1}, {"n": ["a", 2]}, {"n": {}}, []])
def test_a_provenance_1_x_refused_is_still_refused(provenance: Any) -> None:
    document = _old("procedure", {"fsm": _FSM, "provenance": provenance})
    envelope, report = load_executable(document)
    assert envelope is None
    assert any("body.provenance" in line for line in report.errors)


def test_reading_a_1_x_document_never_raises_for_a_read_only_mapping() -> None:
    # not JSON, but a caller may hand over any mapping: it must stay a report
    document = _old("fsm", {"fsm": _FSM}, metadata=MappingProxyType({"a": 1}))
    envelope, report = load_executable(MappingProxyType(document))
    assert envelope is not None, report.errors
    assert envelope.metadata == {"a": 1}


def _model(body: dict[str, Any], **over: Any) -> list[str]:
    _, report = load_executable(_doc(body, **over), origin="model")
    return [line for line in report.errors if line.startswith("[model]")]


@pytest.mark.parametrize(
    "body",
    [
        _graph(agent={}),
        _graph(
            agent={
                "answer_keys": ["a"],
                "success_keys": ["a"],
                "evidence_keys": ["a"],
                "judged": True,
                "step_budget": 3,
            }
        ),
        _graph(strategy=_DECL),
    ],
)
def test_a_model_may_write_an_agent_block_and_a_strategy(body: dict[str, Any]) -> None:
    assert _model(body) == []


def test_a_model_may_not_seed_the_driver_through_the_agent_block() -> None:
    lines = _model(_graph(agent={"context_seed": {"a": 1}}))
    assert lines == [
        "[model] body.agent.context_seed is set: a seed reaches the driver"
    ]


@pytest.mark.parametrize(
    "body",
    [
        _graph(variants={"v": []}),
        _graph(options_schema=_OPTIONS, options={"n": 1}),
    ],
)
def test_a_model_may_not_write_template_features(body: dict[str, Any]) -> None:
    assert len(_model(body)) == 1


def test_the_template_rules_hold_for_a_pattern_and_not_for_an_fsm() -> None:
    fsm = {**_FSM, "persona": "{{nobody}}", "metadata": {"$other": 1}}
    envelope, report = load_executable(_doc({"fsm": fsm}))
    assert envelope is not None, report.errors
    assert any("not a declared variable" in w for w in report.warnings)
    _, report = load_executable(_doc({"fsm": fsm, "agent": {}}))
    assert any("only a declared variable" in e for e in report.errors)
    assert any("'$other'" in e for e in report.errors)


def test_options_are_refused_for_a_document_that_is_no_pattern() -> None:
    envelope = ex.parse_executable(_doc(_graph(strategy=_DECL)))
    with pytest.raises(ex.InstantiationError, match="only a pattern"):
        ei.instantiate_envelope(envelope, options={"n": 1})
    with pytest.raises(ex.InstantiationError, match="belong to a pattern"):
        ei.instantiate_body(envelope)
