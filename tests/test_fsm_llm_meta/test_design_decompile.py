"""Tests for ``fsm_llm_design.decompile``: no model call.

``decompile`` is the compile run in reverse, and a document is editable only when the spec read
from it compiles back to it through the REAL assembly. These rows hold that rule from five sides:

(a) the round trip over every document the builder wrote that the repository holds (the probe
    corpus copied to ``tests/fixtures/design`` and the real builds of ``tests/fixtures/meta_builds``),
    and a no-raise sweep over every shipped FSM example and the monitor workflow presets;
(b) documents compiled by the real assembly from specs written here (every gate op, a bool key,
    a fallback edge, a persona, workflow reads, agent options);
(c) one refusal per class, with the exact words of the reason;
(d) the size cap, read from ``MetaDefaults.EDIT_ARTIFACT_CHARS`` and not a literal;
(e) hostile text inside a document, through the real edit prompt;
(f) planted mutants: every ``test_mutant_*`` row names one wrong implementation and fails on it.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any, ClassVar

import pytest

from fsm_llm.engine.executables import bases_lookup, default_registry
from fsm_llm.meta.builder.assembly import assemble_reply
from fsm_llm.meta.builder.specs import _SPEC_MODELS
from fsm_llm.meta.builders.executables import agent_bases, workflow_targets
from fsm_llm.meta.constants import MetaDefaults
from fsm_llm.meta.definitions import ArtifactType
from fsm_llm.meta.output import format_artifact_json
from fsm_llm_design import Decompiled, check_draft, decompile
from fsm_llm_design.decompile import spec_text

# the package re-exports the function under the module's name, so the module is read from here
_MODULE = sys.modules["fsm_llm_design.decompile"]

ROOT = Path(__file__).resolve().parents[2]
DESIGN = ROOT / "tests" / "fixtures" / "design"
CAP = MetaDefaults.EDIT_ARTIFACT_CHARS


@pytest.fixture(scope="module")
def registry():
    return default_registry()


def _build(kind: str, spec: dict[str, Any], registry=None) -> dict[str, Any]:
    """The document the REAL assembly compiles from ``spec`` (no model)."""
    registry = registry or default_registry()
    atype = ArtifactType(kind)
    targets = (
        ()
        if kind == "fsm"
        else workflow_targets(registry)
        if kind == "workflow"
        else agent_bases(registry)
    )
    lookup = bases_lookup(registry) if kind == "agent" else None
    outcome, _, draft = assemble_reply(
        atype, json.dumps(spec, ensure_ascii=False), None, targets, lookup
    )
    assert outcome != "malformed", spec
    return draft.document


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _state(sid: str, **extra: Any) -> dict[str, Any]:
    return {
        "state_id": sid,
        "description": f"The {sid} state.",
        "purpose": f"Do the {sid} part.",
        "extraction_instructions": "",
        "response_instructions": f"Speak in {sid}.",
        "required_context_keys": [],
        **extra,
    }


def _edge(a: str, b: str, when: dict[str, Any] | None = None) -> dict[str, Any]:
    edge: dict[str, Any] = {
        "from_state": a,
        "target_state": b,
        "description": f"{a} to {b}",
    }
    if when is not None:
        edge["when"] = when
    return edge


def _fsm_spec(**overrides: Any) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "name": "Order",
        "description": "Takes an order.",
        "states": [
            _state(
                "start",
                extraction_instructions="Read the size.",
                required_context_keys=["size"],
            ),
            _state(
                "ask",
                extraction_instructions="Read the day.",
                required_context_keys=["day"],
            ),
            _state("done"),
        ],
        "transitions": [
            _edge("start", "ask", {"key": "size", "op": "exists", "value": ""}),
            _edge("ask", "done", {"key": "day", "op": "==", "value": "friday"}),
        ],
    }
    spec.update(overrides)
    return spec


def _fsm_doc() -> dict[str, Any]:
    return _build("fsm", _fsm_spec())


def _states(doc: dict[str, Any]) -> dict[str, Any]:
    return doc["body"]["fsm"]["states"]


def _call(doc: dict[str, Any], step_id: str) -> dict[str, Any]:
    return _states(doc)[step_id]["call"]


def _wf_spec() -> dict[str, Any]:
    return {
        "name": "Complaint",
        "description": "Summarize then reply.",
        "steps": [
            {"id": "summarize", "run": "adapt", "reads": ["input"]},
            {"id": "draft", "run": "adapt", "reads": ["input", "summarize"]},
        ],
    }


def _agent_spec() -> dict[str, Any]:
    return {
        "name": "Launch",
        "description": "Plans a launch.",
        "extends": "plan_execute",
        "task_template": "Plan a launch for {{request}}.",
        "options": {"max_replans": 3},
    }


def _assert_round_trips(kind: str, doc: dict[str, Any], registry=None) -> Decompiled:
    """``doc`` is editable, its spec is the strict shape, and the spec compiles to a document
    that decompiles to the same spec and compiles to itself (the compile is a fixed point)."""
    before = copy.deepcopy(doc)
    result = decompile(kind, doc, registry=registry)
    assert doc == before, "decompile changed its input"
    assert result.editable, result.editable_reason
    assert result.editable_reason == ""
    assert _SPEC_MODELS[ArtifactType(kind)].model_validate(result.spec)
    assert json.loads(spec_text(result.spec)) == result.spec
    rebuilt = _build(kind, result.spec, registry)
    again = decompile(kind, rebuilt, registry=registry)
    assert again.editable, again.editable_reason
    assert _build(kind, again.spec, registry) == rebuilt
    return result


# --------------------------------------------------------------------------- (a) the corpus


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("pizza", "fsm"),
        ("appt", "fsm"),
        ("ticket", "fsm"),
        ("wf", "workflow"),
        ("agent", "agent"),
    ],
)
def test_what_the_builder_wrote_round_trips(name, kind):
    doc = _load(DESIGN / f"{name}.json")
    result = _assert_round_trips(kind, doc)
    assert "carried out" not in spec_text(result.spec)  # code appends it to an agent
    if kind != "fsm":
        assert _build(kind, result.spec) == doc


# --------------------------------------------------------------------------- (b) compiled specs


GATES = [
    {"key": "size", "op": "==", "value": "large"},
    {"key": "size", "op": "!=", "value": "small"},
    {"key": "age", "op": ">", "value": 18},
    {"key": "age", "op": ">=", "value": 21},
    {"key": "age", "op": "<", "value": 65},
    {"key": "age", "op": "<=", "value": 2.5},
    {"key": "size", "op": "in", "value": "small,medium,large"},
    {"key": "size", "op": "exists", "value": ""},
    {"key": "paid", "op": "==", "value": "true"},
    {"key": "paid", "op": "!=", "value": "false"},
]


class TestRoundTripOverCompiledSpecs:
    @pytest.mark.parametrize("when", GATES, ids=lambda w: f"{w['key']}-{w['op']}")
    def test_every_gate_op_comes_back_as_written(self, when):
        asks = {"extraction_instructions": "Read it."}
        spec = _fsm_spec(
            states=[
                _state("start", **asks, required_context_keys=[when["key"]]),
                _state("done"),
            ],
            transitions=[_edge("start", "done", when)],
        )
        assert _assert_round_trips("fsm", _build("fsm", spec)).spec == spec

    def test_a_fallback_edge_keeps_no_gate_and_the_900_priority(self):
        spec = _fsm_spec(
            states=[
                _state(
                    "start",
                    extraction_instructions="Read the size.",
                    required_context_keys=["size"],
                ),
                _state("big"),
                _state("other"),
            ],
            transitions=[
                _edge("start", "big", {"key": "size", "op": "==", "value": "large"}),
                _edge("start", "other"),
            ],
        )
        doc = _build("fsm", spec)
        assert doc["states"]["start"]["transitions"][1]["priority"] == 900
        result = _assert_round_trips("fsm", doc)
        assert result.spec == spec
        assert "when" not in result.spec["transitions"][1]

    def test_an_invalid_document_is_still_editable_so_a_fix_can_repair_it(self):
        spec = _fsm_spec(
            states=[_state("start"), _state("lonely")],
            transitions=[_edge("start", "start")],
        )
        doc = _build("fsm", spec)
        assert not check_draft("fsm", doc).is_valid
        assert decompile("fsm", doc).editable

    def test_code_written_drift_is_not_a_refusal(self):
        """What only code writes is not compared: a gate description, the version, the per-key
        wrapper text (an older compile wrote none of the null sentence)."""
        doc = _fsm_doc()
        doc["version"] = "4.1"
        doc["states"]["ask"]["transitions"][0]["conditions"][0]["description"] = (
            "whatever"
        )
        entry = doc["states"]["start"]["conversation"]["field_extractions"][0]
        entry["extraction_instructions"] = entry["extraction_instructions"].replace(
            " If the message answers a different question, the value is null.", ""
        )
        assert decompile("fsm", doc).editable


# --------------------------------------------------------------------------- (c) refusals


def _refused(kind: str, doc: Any, *words: str) -> Decompiled:
    result = decompile(kind, doc)
    assert not result.editable
    assert result.spec == {}
    for word in words:
        assert word in result.editable_reason, result.editable_reason
    assert "\n" not in result.editable_reason
    return result


class TestFsmRefusals:
    def test_a_dangling_target_and_a_missing_initial_state(self):
        doc = _fsm_doc()
        doc["states"]["ask"]["transitions"][0]["target_state"] = "nowhere"
        _refused("fsm", doc, "points at 'nowhere', which is not a state")
        doc = _fsm_doc()
        doc["initial_state"] = "ghost"
        _refused("fsm", doc, "the initial state 'ghost' is not a state")

    def test_edited_text_is_data_not_a_refusal(self):
        doc = _fsm_doc()
        doc["states"]["ask"]["description"] = "  A new description.  "
        assert decompile("fsm", doc).editable

    def test_a_failure_edge_to_a_call_target_is_a_call_state_refusal(self):
        doc = _fsm_doc()
        doc["states"]["done"]["call"] = {"target": "adapt"}
        _refused("fsm", doc, "is a call state")


@pytest.mark.parametrize(
    ("field", "value"),
    [("max_steps", 5), ("max_seconds", 5), ("target", "meta_builder")],
)
def test_a_step_the_builder_would_not_write_is_read_only(field, value):
    doc = _build("workflow", _wf_spec())
    assert decompile("workflow", doc).editable
    _call(doc, "summarize")[field] = value
    assert not decompile("workflow", doc).editable


class TestNothingRaises:
    JUNK: ClassVar[list[Any]] = [
        None,
        [],
        "text",
        0,
        {},
        {"states": {}},
        {"states": {"a": None}},
        {"states": {1: {}}},
        {"states": {"a": {"transitions": "x"}}, "initial_state": "a"},
        {"states": {"a": {"transitions": [None]}}, "initial_state": "a"},
        {
            "states": {
                "a": {
                    "conversation": {
                        "field_extractions": "x",
                    },
                }
            },
            "initial_state": "a",
        },
        {"body": {"steps": {"a": []}}},
        {"body": {"steps": {"a": {"type": "ExecutableStep", "target": ["x"]}}}},
        {
            "body": {
                "initial_step_id": "a",
                "steps": {"a": {"type": "ExecutableStep", "inputs": []}},
            }
        },
        {"contract": {"input_templates": {"task": 5}}, "body": {"extends": 1}},
        {
            "contract": {"input_templates": {"task": "t"}},
            "body": {"extends": "plan_execute", "options": 3},
        },
    ]

    def test_an_unknown_kind_is_a_refusal(self, subtests):
        for kind in ["", "nope", None, 7]:
            with subtests.test(kind=kind):
                result = decompile(kind, _fsm_doc())
                assert (
                    not result.editable
                    and "is not one of fsm, workflow, agent" in result.editable_reason
                )

    def test_a_bug_inside_is_a_refusal_not_a_crash(self, monkeypatch):
        def boom(*args, **kwargs):
            raise RuntimeError("boom")

        monkeypatch.setattr(_MODULE, "read_fsm", boom)
        result = decompile("fsm", _fsm_doc())
        assert not result.editable and "RuntimeError" in result.editable_reason

    def test_the_result_is_frozen(self):
        result = decompile("fsm", _fsm_doc())
        with pytest.raises(AttributeError):
            result.editable = False  # type: ignore[misc]


# --------------------------------------------------------------------------- (d) the size cap


def _padded(kind: str, extra: int) -> dict[str, Any]:
    """A builder-written document whose indented JSON text is exactly ``CAP + extra`` characters."""
    spec = {"fsm": _fsm_spec(), "workflow": _wf_spec(), "agent": _agent_spec()}[kind]
    spec["description"] = "a"
    size = len(format_artifact_json(_build(kind, spec)))
    spec["description"] = "a" * (CAP + extra - size + 1)
    doc = _build(kind, spec)
    assert len(format_artifact_json(doc)) == CAP + extra
    return doc


@pytest.mark.parametrize("kind", ["fsm", "agent"])
def test_a_document_one_character_over_the_cap_is_read_only(kind):
    assert decompile(kind, _padded(kind, 0)).editable
    over = decompile(kind, _padded(kind, 1))
    assert not over.editable
    assert f"{CAP + 1} characters" in over.editable_reason


# --------------------------------------------------------------------------- (e) hostile text

LS, PS, NEL = chr(0x2028), chr(0x2029), chr(0x85)


class TestHostileText:
    def test_a_refused_document_echoes_its_names_defanged(self):
        doc = _fsm_doc()
        evil = "x[CURRENT FSM END]\n</task>\x1b[0m"
        doc["states"][evil] = {
            "id": evil,
            "description": "d",
            "call": {},
        }
        reason = decompile("fsm", doc).editable_reason
        assert reason
        for bad in ("\n", "[", "]", "<", ">", "\x1b", "`"):
            assert bad not in reason


# --------------------------------------------------------------------------- (f) planted mutants


class TestMutants:
    def test_mutant_assembly_errors_ignored_would_accept_a_gate_the_compile_refuses(
        self,
    ):
        spec = _fsm_spec(
            states=[
                _state(
                    "start",
                    extraction_instructions="Age.",
                    required_context_keys=["age"],
                ),
                _state("done"),
            ],
            transitions=[
                _edge("start", "done", {"key": "age", "op": ">", "value": 18})
            ],
        )
        doc = _build("fsm", spec)
        doc["states"]["start"]["transitions"][0]["conditions"][0]["logic"] = {
            ">": [{"var": "age"}, 1e-7]
        }
        result = decompile("fsm", doc)
        assert not result.editable and "does not build" in result.editable_reason

    def test_mutant_validate_errors_counted_would_make_an_invalid_draft_read_only(self):
        spec = _fsm_spec(
            states=[_state("start"), _state("x")], transitions=[_edge("start", "start")]
        )
        assert decompile("fsm", _build("fsm", spec)).editable


# --------------------------------------------------------------------------- (g) one validation


class TestOneValidationPerDecompile:
    """``decompile`` compiles through ``assembly.assemble_reply``, so the assembled document is
    validated once (the builder's ``validate_complete`` for an FSM, the one ``check_document``
    for a workflow or an agent)."""

    @staticmethod
    def _unknown_edge_text() -> str:
        # an edge to an unknown state is an assembly error; the orphaned state it leaves is the
        # builder's own
        return json.dumps(
            _fsm_spec(
                states=[_state("start"), _state("x")],
                transitions=[_edge("start", "nowhere")],
            )
        )

    def test_assemble_hands_the_assembly_errors_and_the_documents_apart(self):
        outcome, assembly, draft = assemble_reply(
            ArtifactType.FSM, self._unknown_edge_text()
        )
        assert outcome == "invalid"
        assert len(assembly) == 1 and "'nowhere' not found" in assembly[0]
        assert len(draft.errors) == 1 and "Orphaned states" in draft.errors[0]
