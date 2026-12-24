"""Envelope 2.0: one envelope, one graph body, a label read off the shape."""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm.core.definitions import executable as ex
from fsm_llm.core.definitions import executable_instance as ei
from fsm_llm.core.verify.executable import load_executable

_FSM: dict[str, Any] = {
    "name": "mini",
    "description": "two states",
    "initial_state": "a",
    "states": {
        "a": {
            "id": "a",
            "description": "d",
            "conversation": {
                "purpose": "p",
                "response_instructions": "say hello",
            },
            "transitions": [{"target_state": "b", "description": "go"}],
        },
        "b": {
            "id": "b",
            "description": "d",
            "conversation": {
                "purpose": "p",
                "response_instructions": "say bye",
            },
        },
    },
}


def _doc(body: dict[str, Any] | None = None, /, **over: Any) -> dict[str, Any]:
    document: dict[str, Any] = {
        "schema": "fsm-llm/executable",
        "schema_version": "2.0",
        "id": "mini",
        "body": {"fsm": _FSM} if body is None else body,
    }
    document.update(over)
    return document


def _graph(**extra: Any) -> dict[str, Any]:
    return {"fsm": _FSM, **extra}


_DECL = {"aliases": ["m"], "solution_key": "answer"}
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
}


def test_an_empty_agent_block_is_part_of_the_template_identity() -> None:
    plain = ei.identity_of(ex.parse_executable(_doc())).template_identity
    marked = ei.identity_of(
        ex.parse_executable(_doc(_graph(agent={})))
    ).template_identity
    assert plain != marked


def test_the_path_of_a_body_error_starts_at_the_body() -> None:
    with pytest.raises(ex.ExecutableDocumentError) as raised:
        ex.parse_executable(_doc(_graph(nope=1)))
    assert raised.value.problems[0].startswith("body.nope: "), raised.value.problems


def test_an_older_document_is_refused_by_the_models() -> None:
    for old, line in (
        (_doc({"initial_step_id": "one", "steps": {}}), "body.initial_step_id: "),
        ({**_doc(), "kind": "fsm"}, "kind: "),
        ({**_doc(), "schema_version": "1.0"}, "schema_version: version '1.0'"),
    ):
        envelope, report = load_executable(old)
        assert envelope is None
        assert any(e.startswith(f"[schema] {line}") for e in report.errors), line


def _model(body: dict[str, Any], **over: Any) -> list[str]:
    _, report = load_executable(_doc(body, **over), origin="model")
    return [line for line in report.errors if line.startswith("[model]")]


def test_a_model_may_not_seed_the_driver_through_the_agent_block() -> None:
    lines = _model(_graph(agent={"context_seed": {"a": 1}}))
    assert lines == [
        "[model] body.agent.context_seed is set: a seed reaches the driver"
    ]


def test_options_are_refused_for_a_document_that_is_no_pattern() -> None:
    envelope = ex.parse_executable(_doc(_graph(strategy=_DECL)))
    with pytest.raises(ex.InstantiationError, match="only a pattern"):
        ei.instantiate_envelope(envelope, options={"n": 1})
    with pytest.raises(ex.InstantiationError, match="belong to a pattern"):
        ei.instantiate_body(envelope)
