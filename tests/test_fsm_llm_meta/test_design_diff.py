"""Tests for ``fsm_llm.agents.meta_design.diff``: no model call.

Every ``TestMutant*`` row names one change the diff must catch. Each asserts the exact
area, op, key and field of the change (not just "something differs"), so an implementation that
ignores that kind of change, reports it under the wrong name or reads the wrong side fails it.
"""

from __future__ import annotations

import copy
import json

import pytest

from fsm_llm.agents.meta_design import ArtifactDiff, Change, diff_artifacts
from fsm_llm.agents.meta_design.diff import MAX_RENDER_CHARS, NO_CHANGE_TEXT


def _fsm() -> dict:
    return {
        "name": "Pizza",
        "description": "Orders a pizza",
        "persona": "friendly",
        "initial_state": "start",
        "version": "5.0",
        "states": {
            "start": {
                "id": "start",
                "description": "Greet the user",
                "purpose": "Say hello",
                "extraction_instructions": "none",
                "response_instructions": "Greet them",
                "required_context_keys": ["size"],
                "transitions": [
                    {
                        "target_state": "ask",
                        "description": "Greeted",
                        "priority": 10,
                        "conditions": [
                            {
                                "description": "size is known",
                                "requires_context_keys": ["size"],
                                "logic": {"==": [{"var": "size"}, "large"]},
                            }
                        ],
                    }
                ],
            },
            "ask": {
                "id": "ask",
                "description": "Ask for toppings",
                "purpose": "Learn toppings",
                "response_instructions": "Ask for toppings",
                "classification_extractions": [
                    {
                        "field_name": "intent",
                        "intents": [
                            {"name": "buy", "description": "wants to buy"},
                            {"name": "browse", "description": "just looking"},
                        ],
                        "fallback_intent": "browse",
                    }
                ],
                "transitions": [
                    {
                        "target_state": "done",
                        "description": "Toppings given",
                        "priority": 20,
                        "conditions": [],
                    }
                ],
            },
            "done": {
                "id": "done",
                "description": "Wrap up",
                "purpose": "Say goodbye",
                "response_instructions": "Say goodbye",
            },
        },
    }


def _wf() -> dict:
    def state(sid: str, **extra: object) -> dict:
        return {"id": sid, "description": sid, "purpose": sid, **extra}

    call = {"target": "adapt", "inputs": {"task": {"var": "text"}}}
    return {
        "schema": "fsm-llm/executable",
        "schema_version": "2.0",
        "id": "wf",
        "name": "Wf",
        "description": "Handles complaints",
        "contract": {"inputs": ["text"], "outputs": ["draft"]},
        "body": {
            "fsm": {
                "name": "Wf",
                "description": "Handles complaints",
                "initial_state": "summarize",
                "states": {
                    "summarize": state(
                        "summarize",
                        call=call,
                        transitions=[{"target_state": "done", "priority": 100}],
                    ),
                    "done": state("done"),
                },
            }
        },
    }


def _agent() -> dict:
    return {
        "schema": "fsm-llm/executable",
        "schema_version": "2.0",
        "id": "planner",
        "name": "Planner",
        "description": "Plans a launch",
        "contract": {
            "inputs": ["task"],
            "input_templates": {"task": "Plan a launch for {{request}}."},
        },
        "body": {"extends": "plan_execute", "options": {"max_replans": 2}},
    }


def _one(diff: ArtifactDiff, area: str, op: str, key: str) -> Change:
    hits = [c for c in diff.changes if (c.area, c.op, c.key) == (area, op, key)]
    assert len(hits) == 1, f"expected one {op} {area} {key}, got {diff.changes}"
    return hits[0]


def _fields(change: Change) -> dict[str, str]:
    return {f.name: f.summary for f in change.fields}


class TestNoChange:
    def test_an_unchanged_pair_reads_no_change(self, subtests):
        for kind, make in [("fsm", _fsm), ("workflow", _wf), ("agent", _agent)]:
            with subtests.test(kind=kind, make=make):
                d = diff_artifacts(kind, make(), make())
                assert d.is_empty
                assert d.changes == ()
                assert d.render() == "No change."
                assert d.render() == NO_CHANGE_TEXT

    def test_key_order_is_not_a_change(self):
        a = _fsm()
        b = json.loads(json.dumps(a, sort_keys=True))
        b["states"] = dict(reversed(list(b["states"].items())))
        assert diff_artifacts("fsm", a, b).render() == "No change."

    def test_inputs_are_not_changed(self):
        a, b = _fsm(), _fsm()
        b["states"]["ask"]["description"] = "different"
        ka, kb = copy.deepcopy(a), copy.deepcopy(b)
        diff_artifacts("fsm", a, b)
        assert a == ka and b == kb

    def test_empty_documents_do_not_raise(self):
        assert diff_artifacts("fsm", {}, {}).render() == "No change."
        d = diff_artifacts("fsm", {}, _fsm())
        assert {c.key for c in d.changes if c.area == "state"} == {
            "start",
            "ask",
            "done",
        }

    def test_a_half_written_draft_does_not_raise(self):
        broken = {"states": {"a": "not a dict", "b": {"transitions": "nope"}}}
        diff_artifacts("fsm", broken, _fsm())
        diff_artifacts("workflow", {"body": "x"}, _wf())
        diff_artifacts("agent", {"contract": []}, _agent())

    def test_unknown_kind_and_non_mapping_are_refused(self):
        with pytest.raises(ValueError):
            diff_artifacts("pattern", {}, {})
        with pytest.raises(ValueError):
            diff_artifacts("fsm", [], {})  # type: ignore[arg-type]


class TestMutantStates:
    def test_added_state(self):
        a, b = _fsm(), _fsm()
        b["states"]["extra"] = {"id": "extra", "description": "new", "purpose": "p"}
        d = diff_artifacts("fsm", a, b)
        _one(d, "state", "added", "extra")
        assert len(d.changes) == 1
        assert "+ state extra" in d.render()

    def test_removed_state(self):
        a, b = _fsm(), _fsm()
        del b["states"]["done"]
        d = diff_artifacts("fsm", a, b)
        _one(d, "state", "removed", "done")
        assert len(d.changes) == 1
        assert "- state done" in d.render()

    def test_direction_matters(self):
        a, b = _fsm(), _fsm()
        b["states"]["extra"] = {"id": "extra"}
        assert [c.op for c in diff_artifacts("fsm", a, b).changes] == ["added"]
        assert [c.op for c in diff_artifacts("fsm", b, a).changes] == ["removed"]

    def test_changed_state_text_field_is_named(self, subtests):
        for field in [
            "description",
            "purpose",
            "extraction_instructions",
            "response_instructions",
        ]:
            with subtests.test(field=field):
                a, b = _fsm(), _fsm()
                b["states"]["start"][field] = "NEWTEXT"
                d = diff_artifacts("fsm", a, b)
                change = _one(d, "state", "changed", "start")
                assert list(_fields(change)) == [field]
                assert "NEWTEXT" in _fields(change)[field]
                assert len(d.changes) == 1

    def test_only_the_changed_field_is_named(self):
        a, b = _fsm(), _fsm()
        b["states"]["start"]["purpose"] = "NEWTEXT"
        change = _one(diff_artifacts("fsm", a, b), "state", "changed", "start")
        assert set(_fields(change)) == {"purpose"}

    def test_changed_required_context_keys(self):
        a, b = _fsm(), _fsm()
        b["states"]["start"]["required_context_keys"] = ["size", "crust"]
        change = _one(diff_artifacts("fsm", a, b), "state", "changed", "start")
        assert "required_context_keys" in _fields(change)
        assert "crust" in _fields(change)["required_context_keys"]

    def test_changed_classification_extraction(self):
        a, b = _fsm(), _fsm()
        b["states"]["ask"]["classification_extractions"][0]["fallback_intent"] = "buy"
        change = _one(diff_artifacts("fsm", a, b), "state", "changed", "ask")
        assert set(_fields(change)) == {"classification_extractions"}
        assert "intent" in _fields(change)["classification_extractions"]

    def test_added_classification_extraction_is_named(self):
        a, b = _fsm(), _fsm()
        b["states"]["ask"]["classification_extractions"].append(
            {
                "field_name": "mood",
                "intents": [{"name": "x", "description": "d"}] * 2,
                "fallback_intent": "x",
            }
        )
        change = _one(diff_artifacts("fsm", a, b), "state", "changed", "ask")
        assert "+mood" in _fields(change)["classification_extractions"]

    def test_a_field_added_to_a_state_is_a_change(self):
        a, b = _fsm(), _fsm()
        b["states"]["done"]["extraction_instructions"] = "grab the tip"
        change = _one(diff_artifacts("fsm", a, b), "state", "changed", "done")
        assert "extraction_instructions" in _fields(change)
        assert _fields(change)["extraction_instructions"].startswith("added")

    def test_a_transition_change_is_not_a_state_field_change(self):
        a, b = _fsm(), _fsm()
        b["states"]["start"]["transitions"][0]["priority"] = 1
        d = diff_artifacts("fsm", a, b)
        assert [c.area for c in d.changes] == ["edge"]


class TestMutantEdges:
    def test_added_edge(self):
        a, b = _fsm(), _fsm()
        b["states"]["start"]["transitions"].append(
            {"target_state": "done", "description": "skip", "priority": 50}
        )
        d = diff_artifacts("fsm", a, b)
        change = _one(d, "edge", "added", "start -> done")
        assert _fields(change) == {"priority": "50"}
        assert len(d.changes) == 1

    def test_removed_edge(self):
        a, b = _fsm(), _fsm()
        b["states"]["ask"]["transitions"] = []
        d = diff_artifacts("fsm", a, b)
        _one(d, "edge", "removed", "ask -> done")
        assert len(d.changes) == 1

    def test_changed_edge_priority(self):
        a, b = _fsm(), _fsm()
        b["states"]["start"]["transitions"][0]["priority"] = 3
        d = diff_artifacts("fsm", a, b)
        change = _one(d, "edge", "changed", "start -> ask")
        assert _fields(change) == {"priority": "10 -> 3"}

    def test_changed_edge_gate_logic(self):
        a, b = _fsm(), _fsm()
        b["states"]["start"]["transitions"][0]["conditions"][0]["logic"] = {
            "==": [{"var": "size"}, "small"]
        }
        d = diff_artifacts("fsm", a, b)
        change = _one(d, "edge", "changed", "start -> ask")
        assert set(_fields(change)) == {"gate"}
        assert "small" in _fields(change)["gate"]
        assert "large" in _fields(change)["gate"]

    def test_changed_edge_gate_required_keys(self):
        a, b = _fsm(), _fsm()
        b["states"]["start"]["transitions"][0]["conditions"][0][
            "requires_context_keys"
        ] = ["size", "crust"]
        change = _one(diff_artifacts("fsm", a, b), "edge", "changed", "start -> ask")
        assert set(_fields(change)) == {"gate"}

    def test_removed_gate_is_a_change(self):
        a, b = _fsm(), _fsm()
        b["states"]["start"]["transitions"][0]["conditions"] = []
        change = _one(diff_artifacts("fsm", a, b), "edge", "changed", "start -> ask")
        assert "gate" in _fields(change)

    def test_changed_edge_description(self):
        a, b = _fsm(), _fsm()
        b["states"]["start"]["transitions"][0]["description"] = "NEWDESC"
        change = _one(diff_artifacts("fsm", a, b), "edge", "changed", "start -> ask")
        assert set(_fields(change)) == {"description"}
        assert "NEWDESC" in _fields(change)["description"]

    def test_changed_condition_text(self):
        a, b = _fsm(), _fsm()
        b["states"]["start"]["transitions"][0]["conditions"][0]["description"] = "z"
        change = _one(diff_artifacts("fsm", a, b), "edge", "changed", "start -> ask")
        assert set(_fields(change)) == {"condition_text"}

    def test_retargeted_edge_is_one_removed_and_one_added(self):
        a, b = _fsm(), _fsm()
        b["states"]["ask"]["transitions"][0]["target_state"] = "start"
        d = diff_artifacts("fsm", a, b)
        _one(d, "edge", "removed", "ask -> done")
        _one(d, "edge", "added", "ask -> start")
        assert len(d.changes) == 2

    def test_two_edges_to_one_target_are_both_compared(self):
        a, b = _fsm(), _fsm()
        for doc in (a, b):
            doc["states"]["start"]["transitions"].append(
                {"target_state": "ask", "description": "second", "priority": 30}
            )
        b["states"]["start"]["transitions"][1]["priority"] = 31
        d = diff_artifacts("fsm", a, b)
        change = _one(d, "edge", "changed", "start -> ask")
        assert _fields(change) == {"priority": "30 -> 31"}


class TestMutantInitialAndHeader:
    def test_changed_initial_state(self):
        a, b = _fsm(), _fsm()
        b["initial_state"] = "ask"
        d = diff_artifacts("fsm", a, b)
        change = _one(d, "initial", "changed", "initial_state")
        assert _fields(change) == {"initial_state": "'start' -> 'ask'"}
        assert len(d.changes) == 1
        assert "'start' -> 'ask'" in d.render()

    def test_changed_header_field(self, subtests):
        for field in ["name", "description", "persona"]:
            with subtests.test(field=field):
                a, b = _fsm(), _fsm()
                b[field] = "NEWVALUE"
                d = diff_artifacts("fsm", a, b)
                change = _one(d, "header", "changed", "document")
                assert set(_fields(change)) == {field}
                assert "NEWVALUE" in _fields(change)[field]
                assert len(d.changes) == 1


class TestOrderAndBounds:
    def _big(self):
        a, b = _fsm(), _fsm()
        b["name"] = "Other"
        b["initial_state"] = "ask"
        b["states"]["new"] = {"id": "new"}
        del b["states"]["done"]
        b["states"]["ask"]["purpose"] = "changed"
        b["states"]["start"]["transitions"][0]["priority"] = 2
        return a, b

    def test_changes_come_in_a_fixed_order(self):
        a, b = self._big()
        d = diff_artifacts("fsm", a, b)
        assert [(c.area, c.op) for c in d.changes] == [
            ("header", "changed"),
            ("initial", "changed"),
            ("state", "added"),
            ("state", "removed"),
            ("state", "changed"),
            ("edge", "changed"),
        ]

    def test_render_is_stable(self):
        a, b = self._big()
        assert (
            diff_artifacts("fsm", a, b).render() == diff_artifacts("fsm", a, b).render()
        )

    def test_render_text_is_exact_for_one_change(self):
        a, b = _fsm(), _fsm()
        b["states"]["start"]["transitions"][0]["priority"] = 3
        assert diff_artifacts("fsm", a, b).render() == (
            "1 change\n~ edge start -> ask\n    priority: 10 -> 3"
        )

    def test_render_is_capped_with_a_count_of_the_rest(self):
        a, b = _fsm(), _fsm()
        for i in range(600):
            b["states"][f"s{i:04d}"] = {"id": f"s{i:04d}"}
        d = diff_artifacts("fsm", a, b)
        assert len(d.changes) == 600
        text = d.render()
        assert len(text) <= MAX_RENDER_CHARS
        last = text.splitlines()[-1]
        assert last.startswith("... ") and last.endswith(" more changes")
        shown = sum(1 for line in text.splitlines() if line.startswith("+ state"))
        assert int(last.split()[1]) == 600 - shown
        assert shown > 50

    def test_render_cap_is_a_parameter(self):
        a, b = _fsm(), _fsm()
        for i in range(30):
            b["states"][f"s{i}"] = {"id": f"s{i}"}
        text = diff_artifacts("fsm", a, b).render(max_chars=200)
        assert len(text) <= 200
        assert "more changes" in text

    def test_fields_of_one_change_are_capped(self):
        a, b = _fsm(), _fsm()
        for i in range(20):
            b["states"]["start"][f"extra_{i:02d}"] = i
        text = diff_artifacts("fsm", a, b).render()
        assert "... 12 more fields" in text

    def test_long_values_are_cut(self):
        a, b = _fsm(), _fsm()
        b["states"]["start"]["description"] = "w" * 5000
        text = diff_artifacts("fsm", a, b).render()
        assert len(text) < 600 and "..." in text

    def test_as_dict_carries_the_same_changes(self):
        a, b = _fsm(), _fsm()
        b["states"]["start"]["transitions"][0]["priority"] = 3
        data = diff_artifacts("fsm", a, b).as_dict()
        assert data == {
            "kind": "fsm",
            "changes": [
                {
                    "area": "edge",
                    "op": "changed",
                    "key": "start -> ask",
                    "fields": [{"name": "priority", "summary": "10 -> 3"}],
                }
            ],
        }
        json.dumps(data)


class TestHostileText:
    HOSTILE = "ok\x00\x1b[31mred\x1b[0m\x07‮\nnext line\n```\nbad fence\n```<b>x</b>[y]"

    def test_state_description_is_defanged_in_render(self):
        a, b = _fsm(), _fsm()
        b["states"]["start"]["description"] = self.HOSTILE
        text = diff_artifacts("fsm", a, b).render()
        assert "ok" in text and "bad fence" in text
        for bad in ("\x00", "\x1b", "\x07", "‮"):
            assert bad not in text
        assert "```" not in text
        assert "<" not in text and ">" not in text.replace(" -> ", "")
        assert "[" not in text and "]" not in text
        # no echoed line breaks: the echo is one line, the render keeps its own structure
        assert text.count("\n") == 2

    def test_state_and_edge_names_are_defanged_too(self):
        a, b = _fsm(), _fsm()
        b["states"]["<i>evil\x1b[2J```"] = {"id": "x"}
        b["states"]["start"]["transitions"].append(
            {"target_state": "[t]\n```", "priority": 1}
        )
        d = diff_artifacts("fsm", a, b)
        text = d.render()
        data = json.dumps(d.as_dict())
        for blob in (text, data):
            assert "\x1b" not in blob and "```" not in blob
            assert "<i>" not in blob and "[t]" not in blob

    def test_workflow_and_agent_text_are_defanged(self):
        a, b = _wf(), _wf()
        b["body"]["fsm"]["states"]["summarize"]["call"]["target"] = self.HOSTILE
        text = diff_artifacts("workflow", a, b).render()
        assert "```" not in text and "\x1b" not in text and "<" not in text
        a, b = _agent(), _agent()
        b["contract"]["input_templates"]["task"] = self.HOSTILE
        text = diff_artifacts("agent", a, b).render()
        assert "```" not in text and "\x1b" not in text and "<" not in text


class TestWorkflow:
    """A workflow is diffed as its header and the FSM of its body: a step is a state."""

    def test_added_step(self):
        a, b = _wf(), _wf()
        b["body"]["fsm"]["states"]["extra"] = {"id": "extra"}
        d = diff_artifacts("workflow", a, b)
        _one(d, "state", "added", "extra")
        assert len(d.changes) == 1

    def test_removed_step(self):
        a, b = _wf(), _wf()
        del b["body"]["fsm"]["states"]["done"]
        d = diff_artifacts("workflow", a, b)
        _one(d, "state", "removed", "done")
        assert len(d.changes) == 1

    @pytest.mark.parametrize(
        ("field", "value", "shown"),
        [
            ("target", "reasoning.analytical", "reasoning.analytical"),
            ("inputs", {"task": {"var": "other_key"}}, "task"),
        ],
    )
    def test_changed_target_and_reads(self, field, value, shown):
        a, b = _wf(), _wf()
        b["body"]["fsm"]["states"]["summarize"]["call"][field] = value
        change = _one(diff_artifacts("workflow", a, b), "state", "changed", "summarize")
        assert shown in _fields(change)[field]

    def test_changed_routing(self):
        a, b = _wf(), _wf()
        edge = b["body"]["fsm"]["states"]["summarize"]["transitions"][0]
        edge["target_state"] = "summarize"
        d = diff_artifacts("workflow", a, b)
        _one(d, "edge", "added", "summarize -> summarize")
        _one(d, "edge", "removed", "summarize -> done")

    def test_changed_initial_step(self):
        a, b = _wf(), _wf()
        b["body"]["fsm"]["initial_state"] = "done"
        d = diff_artifacts("workflow", a, b)
        _one(d, "initial", "changed", "initial_state")
        assert len(d.changes) == 1

    def test_changed_header(self):
        a, b = _wf(), _wf()
        b["contract"]["outputs"] = ["summary"]
        change = _one(diff_artifacts("workflow", a, b), "header", "changed", "document")
        assert "contract" in _fields(change)

    def test_a_rename_is_reported_once(self):
        a, b = _wf(), _wf()
        b["name"] = b["body"]["fsm"]["name"] = "Other"
        d = diff_artifacts("workflow", a, b)
        _one(d, "header", "changed", "document")
        assert len(d.changes) == 1


class TestAgent:
    def test_changed_base(self):
        a, b = _agent(), _agent()
        b["body"]["extends"] = "react"
        d = diff_artifacts("agent", a, b)
        change = _one(d, "base", "changed", "extends")
        assert _fields(change) == {"extends": "'plan_execute' -> 'react'"}
        assert len(d.changes) == 1

    def test_changed_task_template(self):
        a, b = _agent(), _agent()
        b["contract"]["input_templates"]["task"] = "Do NEWTASK for {{request}}."
        d = diff_artifacts("agent", a, b)
        change = _one(d, "task", "changed", "task")
        assert "NEWTASK" in _fields(change)["text"]
        assert "Plan a launch" in _fields(change)["text"]
        assert len(d.changes) == 1

    def test_added_option(self):
        a, b = _agent(), _agent()
        b["body"]["options"]["max_steps"] = 9
        d = diff_artifacts("agent", a, b)
        change = _one(d, "option", "added", "max_steps")
        assert _fields(change) == {"value": "9"}
        assert len(d.changes) == 1

    def test_removed_option(self):
        a, b = _agent(), _agent()
        del b["body"]["options"]["max_replans"]
        d = diff_artifacts("agent", a, b)
        change = _one(d, "option", "removed", "max_replans")
        assert _fields(change) == {"value": "2"}
        assert len(d.changes) == 1

    def test_changed_option(self):
        a, b = _agent(), _agent()
        b["body"]["options"]["max_replans"] = 5
        d = diff_artifacts("agent", a, b)
        change = _one(d, "option", "changed", "max_replans")
        assert _fields(change) == {"value": "2 -> 5"}
        assert len(d.changes) == 1

    def test_changed_description_is_a_header_change(self):
        a, b = _agent(), _agent()
        b["description"] = "NEWDESC"
        d = diff_artifacts("agent", a, b)
        change = _one(d, "header", "changed", "document")
        assert set(_fields(change)) == {"description"}
        assert len(d.changes) == 1

    def test_task_template_change_is_not_also_a_header_change(self):
        a, b = _agent(), _agent()
        b["contract"]["input_templates"]["task"] = "different"
        assert [c.area for c in diff_artifacts("agent", a, b).changes] == ["task"]
