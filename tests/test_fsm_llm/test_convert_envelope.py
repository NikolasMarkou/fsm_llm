"""``convert_envelope``: a 1.x executable document to envelope 2.0, as a pure function.

A conversion moves only what 2.0 moved and never rewrites ``body.fsm``; what 2.0 cannot say
with the same meaning is one refusal line per name. The shipped documents are read in the
format 1.x they had before they were restamped (``tests/fixtures/envelope_1x``), and each
restamped file is held to be the converter's output with the same template identity.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from fsm_llm.core.definitions.executable import (
    ExecutableDocumentError,
    adapter_label,
    is_envelope_1x,
)
from fsm_llm.core.verify.upgrade import convert_envelope

_ROOT = Path(__file__).resolve().parents[2]
#: Shipped files that were written as envelope 2.0 and never had a 1.x form.
_BORN_2_0 = frozenset({"src/fsm_llm/agents/patterns/swarm.json"})
_SHIPPED = sorted(
    {
        path.relative_to(_ROOT).as_posix()
        for folder in ("agents/patterns", "reasoning/strategies")
        for path in (_ROOT / "src" / "fsm_llm" / folder).glob("*.json")
    }
    - _BORN_2_0
)
_FROZEN = Path(__file__).resolve().parents[1] / "fixtures" / "envelope_1x"


def _frozen(group: str) -> dict[str, dict[str, Any]]:
    """repository path -> the document as format 1.x wrote it."""
    return json.loads((_FROZEN / f"{group}.json").read_text(encoding="utf-8"))


_SHIPPED_1X = {
    path: document
    for group in ("patterns", "strategies")
    for path, document in _frozen(group).items()
}
#: The retired leaf: ``$`` plus the word, spelled apart so a grep for it finds no user
_RETIRED = "$" + "hole"
_EXPRESSION = '{"$": {"var": "options.%s"}}'


def _as_1x(document: dict[str, Any]) -> dict[str, Any]:
    """A corpus envelope as format 1.x wrote it: a ``kind`` and no ``schema_version``."""
    body = document["body"]
    kind = "strategy" if "strategy" in body else "fsm"
    old = {k: v for k, v in document.items() if k != "schema_version"}
    return {**old, "kind": "workflow" if "initial_step_id" in body else kind}


def _doc(kind: str = "fsm", body: Any = None, **header: Any) -> dict[str, Any]:
    return {
        "schema": "fsm-llm/executable",
        "kind": kind,
        "id": "mini",
        "body": {"fsm": {"name": "m"}} if body is None else body,
        **header,
    }


def _pattern(run: dict[str, Any] | None = None, **body: Any) -> dict[str, Any]:
    body.setdefault("fsm", {"name": "m"})
    if run is not None:
        body["run"] = run
    return _doc("pattern", body)


def _refused(document: object) -> tuple[str, ...]:
    before = copy.deepcopy(document)
    with pytest.raises(ExecutableDocumentError) as caught:
        convert_envelope(document)
    assert document == before
    lines = caught.value.problems
    assert lines and lines[0] in str(caught.value)
    return lines


def _checked(document: dict[str, Any]) -> dict[str, Any]:
    """Convert and hold what every conversion holds."""
    before = json.dumps(document)
    converted = convert_envelope(document)

    assert json.dumps(document) == before
    assert json.dumps(convert_envelope(document)) == json.dumps(converted)
    assert "kind" not in converted and converted["schema_version"] == "2.0"
    assert list(converted)[:2] == ["schema", "schema_version"]
    assert not is_envelope_1x(converted)
    assert json.dumps(converted["body"].get("fsm")) == json.dumps(
        document["body"].get("fsm")
    )
    assert adapter_label(converted) == adapter_label(document)
    return converted


def _check_real(document: dict[str, Any]) -> None:
    """A document of the repository: nothing but ``kind`` and the run block moves."""
    converted = _checked(document)

    expected = copy.deepcopy(document)
    del expected["kind"]
    expected["schema_version"] = "2.0"
    if "handlers" in expected.get("requires", {}):
        assert expected["requires"].pop("handlers") == []
    body = expected["body"]
    if "run" in body:
        agent = body.pop("run")
        assert agent.pop("agent_type", document["id"]) == document["id"]
        body["agent"] = agent
    assert converted == expected


class TestTheMoves:
    def test_the_result_shares_nothing_with_the_input(self):
        document = _pattern({"context_seed": {"k": []}})

        converted = convert_envelope(document)
        converted["body"]["fsm"]["name"] = "other"
        converted["body"]["agent"]["context_seed"]["k"].append(1)

        assert document == _pattern({"context_seed": {"k": []}})


def _hooks(*names: str) -> dict[str, Any]:
    return {"hooks": [{"hook": name, "at": "after_run"} for name in names]}


_TEMPLATED = {"template": {"id": "mini"}, "name": "m"}

#: id -> (document, one substring per expected line, in order)
_REFUSALS: dict[str, tuple[object, list[str]]] = {
    "hooks": (
        _pattern(_hooks("agents.verify_retry", "agents.periodic_reflection")),
        [
            "body.run.hooks binds 'agents.verify_retry'",
            "body.run.hooks binds 'agents.periodic_reflection'",
        ],
    ),
    "hooks_of_a_preset": (
        _doc("pattern", {"extends": "react", "run": _hooks("agents.memory_recall")}),
        ["body.run.hooks binds 'agents.memory_recall'"],
    ),
    "handlers": (
        _doc(requires={"handlers": ["a.one", "a.two"]}),
        ["requires.handlers names 'a.one'", "requires.handlers names 'a.two'"],
    ),
    "handlers_no_list": (
        _doc(requires={"handlers": None}),
        ["requires.handlers names 'None'"],
    ),
    "holes": (
        _pattern(
            fsm={
                **_TEMPLATED,
                "a": {_RETIRED: "tools"},
                "b": [{_RETIRED: "keys"}, {_RETIRED: "tools"}],
            }
        ),
        [_EXPRESSION % "tools", _EXPRESSION % "keys"],
    ),
    "hole_with_no_header": (
        _pattern(fsm={"a": {_RETIRED: "tools"}}),
        [_EXPRESSION % "tools"],
    ),
    "hole_in_a_variant": (
        _pattern(variants={"v": [{"op": "add", "value": {_RETIRED: "tools"}}]}),
        ["in variant 'v'"],
    ),
    "run_output_keys": (
        _pattern({"run_output_keys": ["x", "y"]}),
        ["run_output_keys names 'x'", "run_output_keys names 'y'"],
    ),
    "seconds_exempt": (
        _pattern({"seconds_exempt": ["s"]}),
        ["body.run.seconds_exempt names 's'"],
    ),
    "preset_with_a_run_field": (
        _doc("pattern", {"extends": "react", "run": {"agent_type": "mini"}}),
        ["a preset adds only options"],
    ),
    "run_no_object": (
        _doc("pattern", {"fsm": {}, "run": []}),
        ["body.run: must be"],
    ),
    "unknown_kind": (_doc("graph"), ["kind: unknown kind 'graph'"]),
    "kind_no_text": (_doc(["fsm"]), ["kind: unknown kind"]),
    "no_kind": (
        {"schema": "fsm-llm/executable", "schema_version": "1.0", "body": {}},
        ["kind: unknown kind 'None'"],
    ),
    "already_2": (
        {"schema": "fsm-llm/executable", "schema_version": "2.0", "body": {}},
        ["already format 2.0"],
    ),
    "already_2_no_version": (
        {"schema": "fsm-llm/executable", "body": {}},
        ["already format 2.0"],
    ),
    "two_with_a_kind": (_doc(schema_version="2.0"), ["a 2.0 document has no `kind`"]),
    "version_3": (_doc(schema_version="3.0"), ["schema_version: '3.0'"]),
    "version_no_minor": (_doc(schema_version="1"), ["schema_version: '1'"]),
    "version_null": (_doc(schema_version=None), ["schema_version: 'None'"]),
    "plain_fsm": ({"name": "m", "kind": "fsm"}, ["not an executable document"]),
    "no_mapping": ([1], ["must be a JSON object"]),
    "body_no_object": (_doc(body=[]), ["each must be a JSON object"]),
    "metadata_no_object": (_doc(metadata=1), ["each must be a JSON object"]),
    "requires_no_object": (_doc(requires=[]), ["each must be a JSON object"]),
    "strategy_in_an_fsm": (
        _doc(body={"fsm": {}, "strategy": {"solution_key": "s"}}),
        ["a fsm body has no key 'strategy'"],
    ),
    "options_in_an_fsm": (
        _doc(body={"fsm": {}, "options_schema": {}}),
        ["a fsm body has no key 'options_schema'"],
    ),
    "agent_already": (
        _pattern({"judged": True}, agent={}),
        ["a pattern body has no key 'agent'"],
    ),
    "graph_keys_in_a_workflow": (
        _doc("workflow", {"fsm": {}}),
        ["a workflow body has no key 'fsm'"],
    ),
    "strategy_with_no_declaration": (
        _doc("strategy", {"fsm": {}, "strategy": None}),
        ["a strategy document declares it"],
    ),
    "fsm_marked_as_procedure": (
        _doc(metadata={"provenance": {}}),
        ["metadata.provenance"],
    ),
    "procedure_with_two_provenances": (
        _doc("procedure", {"fsm": {}}, metadata={"provenance": {}}),
        ["metadata.provenance"],
    ),
    "provenance_no_object": (
        _doc("procedure", {"fsm": {}, "provenance": []}),
        ["body.provenance: must be"],
    ),
    "provenance_number": (
        _doc("procedure", {"fsm": {}, "provenance": {"n": 1}}),
        ["body.provenance: must be"],
    ),
    "provenance_mixed_list": (
        _doc("procedure", {"fsm": {}, "provenance": {"n": ["a", 2]}}),
        ["body.provenance: must be"],
    ),
    "provenance_nested_object": (
        _doc("procedure", {"fsm": {}, "provenance": {"n": {}}}),
        ["body.provenance: must be"],
    ),
}


_PLAIN = {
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


class TestTheRefusals:
    def test_every_refusal_of_a_document_is_reported_at_once(self):
        document = _pattern(
            {**_hooks("h"), "run_output_keys": ["x"], "seconds_exempt": ["s"]},
            fsm={"a": {_RETIRED: "tools"}},
        )
        document["requires"] = {"handlers": ["h"]}

        assert len(_refused(document)) == 5

    def test_a_deep_document_is_refused_and_no_recursion_error_escapes(self):
        node: dict[str, Any] = {}
        for _ in range(5_000):
            node = {"a": node}

        with pytest.raises(ExecutableDocumentError, match="nests deeper"):
            convert_envelope(_doc(body={"fsm": node}))
