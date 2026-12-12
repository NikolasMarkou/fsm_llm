"""``convert_envelope``: a 1.x executable document to envelope 2.0, as a pure function.

A conversion moves only what 2.0 moved and never rewrites ``body.fsm``; what 2.0 cannot say
with the same meaning is one refusal line per name. The shipped documents are read as they
are written today (format 1.x).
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
)
from fsm_llm.core.verify.upgrade import convert_envelope, is_envelope_1x
from tests import executables_corpus as corpus

_SRC = Path(__file__).resolve().parents[2] / "src" / "fsm_llm"
_SHIPPED = sorted(
    path
    for folder in ("agents/patterns", "reasoning/strategies", "monitor/workflows")
    for path in (_SRC / folder).glob("*.json")
)
_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "design"
#: The retired leaf: ``$`` plus the word, spelled apart so a grep for it finds no user
_RETIRED = "$" + "hole"
_EXPRESSION = '{"$": {"var": "options.%s"}}'


def _label(converted: dict[str, Any]) -> str:
    """The label rule of a 2.0 document: by the keys the body and the metadata carry."""
    body = converted["body"]
    if "initial_step_id" in body:
        return "workflow"
    if {"extends", "options_schema", "variants", "agent"} & set(body):
        return "pattern"
    if "strategy" in body:
        return "strategy"
    if "provenance" in converted.get("metadata", {}):
        return "procedure"
    return "fsm"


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
    assert not is_envelope_1x(converted)
    assert json.dumps(converted["body"].get("fsm")) == json.dumps(
        document["body"].get("fsm")
    )
    assert _label(converted) == adapter_label(document)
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


class TestTheDocumentsOfTheRepository:
    def test_every_shipped_document_is_read(self):
        assert len(_SHIPPED) == 31

    @pytest.mark.parametrize("path", _SHIPPED, ids=lambda p: p.stem)
    def test_a_shipped_document(self, path):
        _check_real(json.loads(path.read_text(encoding="utf-8")))

    @pytest.mark.parametrize("name", ["agent", "wf"])
    def test_a_built_document(self, name):
        _check_real(json.loads((_FIXTURES / f"{name}.json").read_text("utf-8")))

    def test_every_corpus_envelope(self):
        cases = corpus.fsm_cases()
        for case, raw in cases.items():
            _check_real(corpus.wrap(case, raw))
        for document in corpus.workflow_documents().values():
            _check_real(document)
        assert cases


class TestTheMoves:
    @pytest.mark.parametrize("version", [None, "1.0", "1.7"])
    def test_an_fsm_keeps_its_body_and_is_stamped(self, version):
        document = _doc(contract={"inputs": ["a"]}, metadata={"k": 1})
        if version:
            document["schema_version"] = version

        assert _checked(document) == {
            "schema": "fsm-llm/executable",
            "id": "mini",
            "body": {"fsm": {"name": "m"}},
            "contract": {"inputs": ["a"]},
            "metadata": {"k": 1},
            "schema_version": "2.0",
        }

    def test_a_strategy_keeps_its_declaration_in_the_body(self):
        body = {"fsm": {"name": "m"}, "strategy": {"solution_key": "s"}}
        document = _doc("strategy", body, metadata={"provenance": {}})

        assert _checked(document)["body"] == body

    @pytest.mark.parametrize("provenance", [{"goal": "g", "gates": ["G1"]}, {}, None])
    def test_a_procedure_moves_its_provenance_to_the_metadata(self, provenance):
        body: dict[str, Any] = {"fsm": {"name": "m"}}
        if provenance is not None:
            body["provenance"] = provenance
        converted = _checked(_doc("procedure", body, metadata={"k": 1}))

        assert converted["body"] == {"fsm": {"name": "m"}}
        assert converted["metadata"] == {"k": 1, "provenance": provenance or {}}

    def test_a_pattern_renames_run_to_agent_and_drops_what_states_nothing(self):
        run = {
            "agent_type": "mini",
            "answer_keys": ["a"],
            "success_keys": ["s"],
            "evidence_keys": ["e"],
            "judged": True,
            "context_seed": {"k": []},
            "step_budget": 3,
            "hooks": [],
            "run_output_keys": [],
            "seconds_exempt": [],
        }
        converted = _checked(_pattern(run))

        assert converted["body"] == {
            "fsm": {"name": "m"},
            "agent": {
                "answer_keys": ["a"],
                "success_keys": ["s"],
                "evidence_keys": ["e"],
                "judged": True,
                "context_seed": {"k": []},
                "step_budget": 3,
            },
        }

    @pytest.mark.parametrize(
        ("body", "agent"),
        [
            ({}, {}),
            ({"variants": {}, "options_schema": {}}, {}),
            ({"options_schema": {"properties": {}}}, None),
            ({"variants": {"v": []}}, None),
        ],
    )
    def test_a_template_with_no_run_block_stays_a_pattern(self, body, agent):
        converted = _checked(_pattern(**body))

        assert converted["body"].get("agent") == agent

    @pytest.mark.parametrize("run", [None, {}, {"hooks": []}])
    def test_a_preset_keeps_its_options_and_gets_no_agent_block(self, run):
        body: dict[str, Any] = {"extends": "react", "options": {"n": 2}}
        if run is not None:
            body["run"] = run
        templates = {"task": "Do {{request}}."}
        document = _doc(
            "pattern",
            body,
            contract={"inputs": ["task"], "input_templates": templates},
            requires={"tools": "none", "handlers": []},
        )
        converted = _checked(document)

        assert converted["body"] == {"extends": "react", "options": {"n": 2}}
        assert converted["contract"]["input_templates"] == templates
        assert converted["requires"] == {"tools": "none"}

    def test_a_workflow_is_restamped_only(self):
        body = {"initial_step_id": "a", "steps": {"a": {"type": "AutoStep"}}}
        converted = _checked(_doc("workflow", body))

        assert converted["body"] == body

    @pytest.mark.parametrize("variants", [[1], {"v": 2}, {"v": [1, "x", None]}])
    def test_a_malformed_variant_is_left_to_the_loader(self, variants):
        converted = _checked(_pattern(variants=variants))

        assert converted["body"]["variants"] == variants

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
    "agent_type": (
        _pattern({"agent_type": "swarm"}),
        ["body.run.agent_type is 'swarm'"],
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
}


class TestTheRefusals:
    @pytest.mark.parametrize("case", sorted(_REFUSALS))
    def test_one_line_per_name(self, case):
        document, expected = _REFUSALS[case]

        lines = _refused(document)

        assert len(lines) == len(expected), lines
        for line, part in zip(lines, expected, strict=True):
            assert part in line

    def test_every_refusal_of_a_document_is_reported_at_once(self):
        document = _pattern(
            {**_hooks("h"), "agent_type": "x", "seconds_exempt": ["s"]},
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

    def test_a_long_name_is_cut_in_its_line(self):
        (line,) = _refused(_doc("k" * 5_000 + "\x1b[2J"))

        assert len(line) < 100 and "\x1b" not in line


class TestTheDetection:
    @pytest.mark.parametrize(
        ("document", "old"),
        [
            (_doc(), True),
            (_doc("graph"), True),
            ({"schema": "fsm-llm/executable", "schema_version": "1.2"}, True),
            ({"schema": "fsm-llm/executable", "schema_version": "2.0"}, False),
            ({"schema": "fsm-llm/executable"}, False),
            ({"name": "m", "kind": "fsm"}, False),
            ([], False),
            (None, False),
        ],
    )
    def test_a_1x_document_has_a_kind_or_a_major_1_version(self, document, old):
        assert is_envelope_1x(document) is old
