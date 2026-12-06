"""The graph twins of ``react`` and ``reflexion`` against the handler path and against their own golden (plans 31d45e86 and 984b4c50).

``tests/fixtures/graphs/<name>.json`` are patterns written as plain graphs: kind ``fsm``, no handler, no
hook, no callable, only the forms of the one graph (``set``, ``visits``, ``call`` of a primitive,
``obj``, ``result``). ``pattern_runs.run_graph_row`` runs a row through ``FsmBodyExecutable(approver=)``
and returns the shape of ``run_case``, so a row compares the SAME scripted model, tools and approver on
both paths: the sha256 of every request the model received, the full normalised requests, and the outcome.

Three things are pinned here (D-002 of plan 984b4c50):

1. The graph form's OWN golden, ``tests/fixtures/executables/pattern_graph_request_bytes.json``, written
   by ``python -m tests.executables_corpus --write``: every row of ``pattern_runs.GRAPH_ROWS`` sends
   exactly the recorded requests and ends with the recorded outcome.
2. The rows that are still byte equal to the handler path, held by strict equality with the handler run
   (not with the golden of the handler path, which is the parent's and is never regenerated).
3. For every other row, the exact enumerated differences from the handler path: ``graph_differences.
   explain_run`` names the kinds of difference of each request that differs, and the table below is the
   whole list. A difference outside it (a kind not listed for that row and request, or any text
   ``explain`` cannot attribute to a kind) fails the row.

The enumerated differences (what the model sees, never what the run does: the outcome of every row is
equal to the handler path):

- ``trace_timestamp``: an ``agent_trace`` entry of the graph has no ``timestamp`` (an expression has no clock).
- ``memory_timestamp``: the same for an ``episodic_memory`` entry of reflexion (the episode is built by ``obj``).
- ``call_result_visible``: the uniform record of the ``call`` state shows in the reply prompt.
- ``timeout_sentence``: a timed-out tool is one fixed sentence, not the registry's failure text.
- ``context_key_order``: the refusal keys of a denied call are in another place of the context.
"""

from __future__ import annotations

import functools
import json
from typing import Any

import pytest

from fsm_llm.core.verify.check import check_fsm
from tests import graph_differences as diff
from tests import pattern_runs as runs
from tests.executables_corpus import GRAPH_REQUEST_BYTES_PATH

_GRAPHS = ("react", "react_approval", "reflexion", "reflexion_approval")
_GOLDEN = json.loads(GRAPH_REQUEST_BYTES_PATH.read_text(encoding="utf-8"))

_ROWS = tuple(runs.GRAPH_ROWS)

#: rows byte equal to the handler path on every request
_EQUAL = ("react_stall", "react_unknown_tool")

_TRACE = {"trace_timestamp", "call_result_visible"}
_MEMORY = {"memory_timestamp"}
_LAST_MEMORY = {"memory_timestamp", *_TRACE}
#: the three extraction requests of the think turn after the first reflection (they show the memory)
_THINK_AFTER = {8: _MEMORY, 9: _MEMORY, 10: _MEMORY}
#: ... and of a second and a third reflection (the stall and the unknown tool run two)
_STALLED = {**_THINK_AFTER, **{i: _MEMORY for i in range(14, 20)}}
#: row -> request index -> the kinds of difference of that request (the whole list, D-002)
_DIFFERENCES: dict[str, dict[int, set[str]]] = {
    "react": {6: _TRACE},
    "react_approval": {6: _TRACE},
    "react_denied": {15: {"call_result_visible", "context_key_order"}},
    "react_forced_stop": {9: _TRACE},
    "react_empty_input": {6: _TRACE},
    "react_timed_out_tool": {
        3: {"timeout_sentence"},
        4: {"timeout_sentence"},
        5: {"timeout_sentence"},
        6: {"timeout_sentence", "call_result_visible", "trace_timestamp"},
    },
    # reflexion: the memory entry of a reflection has no timestamp in the prompts that show it
    "reflexion": {**_THINK_AFTER, 11: _LAST_MEMORY},
    "reflexion_approval": {**_THINK_AFTER, 11: _LAST_MEMORY},
    "reflexion_denied": {15: {"call_result_visible", "context_key_order"}},
    "reflexion_stall": _STALLED,
    "reflexion_forced_stop": {**_THINK_AFTER, 14: _LAST_MEMORY},
    "reflexion_unknown_tool": _STALLED,
    "reflexion_empty_input": {**_THINK_AFTER, 11: _LAST_MEMORY},
    "reflexion_timed_out_tool": {
        **{i: {"timeout_sentence"} for i in range(3, 8)},
        **{i: {"timeout_sentence", *_MEMORY} for i in (8, 9, 10)},
        11: {"timeout_sentence", *_LAST_MEMORY},
    },
}


@functools.cache
def _handler(name: str) -> dict[str, Any]:
    return runs.run_case(name)


@functools.cache
def _graph(name: str) -> dict[str, Any]:
    return runs.run_graph_row(name)


class TestTheGraphDocuments:
    @pytest.mark.parametrize("name", _GRAPHS)
    def test_a_document_binds_no_handler_hook_or_callable(self, name):
        document = json.loads(runs.graph_doc(name).read_text(encoding="utf-8"))
        assert document["kind"] == "fsm"
        assert set(document["body"]) == {"fsm"}
        assert set(document.get("requires", {})) <= {"tools"}
        assert document["lifecycle"] == "draft"
        body = json.dumps(document["body"])
        for binding in ('"handlers"', '"hooks"', '"callables"', '"registry"'):
            assert binding not in body

    @pytest.mark.parametrize("name", _GRAPHS)
    def test_a_document_loads_under_the_current_loader(self, name):
        from fsm_llm.core.verify.executable import load_executable
        from fsm_llm.engine.executables.namespaces import namespace_resolver

        document = json.loads(runs.graph_doc(name).read_text(encoding="utf-8"))
        assert document["body"]["fsm"]["version"] == "5.0"
        _envelope, report = load_executable(document, resolver=namespace_resolver())
        assert report.is_valid, report.errors

    @pytest.mark.parametrize("name", _GRAPHS)
    def test_a_document_passes_the_loader_and_validator_of_check_fsm(self, name):
        document = json.loads(runs.graph_doc(name).read_text(encoding="utf-8"))
        body = document["body"]["fsm"]
        report = check_fsm(body, inputs=document["contract"]["inputs"])
        assert report.load_errors == []
        # the data-flow analysis is conservative about a handler-only key read with no default
        # (`forced_stop_reason`) or set on some paths only; nothing else is an error
        errors = [f for f in report.findings if f.severity == "error"]
        assert all(
            any(f"'{key}'" in f.message for key in body["handler_only_keys"])
            for f in errors
        )

    @pytest.mark.parametrize("name", _GRAPHS)
    def test_a_document_builds_its_trace_entries_with_obj_and_no_clock(self, name):
        text = runs.graph_doc(name).read_text(encoding="utf-8")
        document = json.loads(text)
        states = document["body"]["fsm"]["states"]
        for state in ("recorded_ok", "recorded_failed"):
            entry = states[state]["set"]["agent_trace"]["merge"][1]["obj"]
            assert entry[0::2] == [
                "iteration",
                "thought",
                "action",
                "observation",
                "tool_input",
                "tool_status",
            ]
        assert "timestamp" not in text

    @pytest.mark.parametrize("family", ["react", "reflexion"])
    def test_the_approval_twin_differs_from_the_plain_one_in_nothing_but_its_gate(
        self, family
    ):
        plain = json.loads(runs.graph_doc(family).read_text(encoding="utf-8"))
        approval = json.loads(
            runs.graph_doc(f"{family}_approval").read_text(encoding="utf-8")
        )
        assert set(plain["body"]["fsm"]["states"]) == set(
            approval["body"]["fsm"]["states"]
        )
        changed = {
            state
            for state, body in plain["body"]["fsm"]["states"].items()
            if body != approval["body"]["fsm"]["states"][state]
        }
        assert changed == {"run_tool", "conclude"}

    def test_the_reflexion_graph_keeps_its_memory_in_a_capped_array_of_obj_entries(
        self,
    ):
        document = json.loads(runs.graph_doc("reflexion").read_text(encoding="utf-8"))
        states = document["body"]["fsm"]["states"]
        remember = states["remember"]["set"]
        entry = remember["episodic_memory"]["merge"][1]["obj"]
        assert entry[0::2] == [
            "episode",
            "task_summary",
            "outcome",
            "reflection",
            "lessons",
        ]
        assert "timestamp" not in json.dumps(states)
        # the cap is the document variable, the count is the visit counter of the reflect state
        assert "{{max_reflections}}" in json.dumps(remember)
        assert remember["reflection_count"] == {"var": "visits.reflect"}
        assert set(states["reflect"]["clear"]) == {"reflection", "lessons"}
        assert set(states["evaluate"]["clear"]) == {
            "evaluation_passed",
            "evaluation_score",
            "evaluation_feedback",
        }


class TestTheGraphGolden:
    """Part 1: the graph form's own golden (``pattern_graph_request_bytes.json``)."""

    def test_the_golden_has_a_row_for_every_graph_row(self):
        assert set(_GOLDEN) == set(runs.GRAPH_ROWS)

    def test_every_recorded_request_is_a_hash_of_a_known_call(self):
        for name, row in _GOLDEN.items():
            assert row["requests"], name
            for request in row["requests"]:
                assert request["call"] in {
                    "extract_field",
                    "extract_bulk_data",
                    "generate_response",
                }
                assert len(request["sha256"]) == 64

    @pytest.mark.parametrize("name", _ROWS)
    def test_the_graph_run_equals_the_graph_golden(self, name):
        run, want = _graph(name), _GOLDEN[name]
        assert run["requests"] == want["requests"], (
            f"{name}: {_first_difference(run['requests'], want['requests'])}"
        )
        assert run["outcome"] == want["outcome"], f"{name}: the outcome moved"

    def test_the_golden_is_a_file_of_its_own_and_the_handler_golden_is_not_it(self):
        from tests.executables_corpus import REQUEST_BYTES_PATH

        assert GRAPH_REQUEST_BYTES_PATH != REQUEST_BYTES_PATH
        handler = json.loads(REQUEST_BYTES_PATH.read_text(encoding="utf-8"))
        # the rows that differ from the handler path are not the handler golden's bytes
        assert _GOLDEN["react"]["requests"][-1] != handler["react"]["requests"][-1], (
            "the graph golden of a differing row must not be a copy of the handler golden"
        )


class TestTheRowsEqualToTheHandlerPath:
    """Part 2: rows byte equal to the handler path stay under strict equality."""

    @pytest.mark.parametrize("name", _EQUAL)
    def test_every_request_and_the_outcome_are_equal(self, name):
        graph, handler = _graph(name), _handler(name)
        assert len(graph["requests"]) == len(handler["requests"]) == 10
        assert graph["requests"] == handler["requests"]
        assert graph["outcome"] == handler["outcome"]

    def test_the_stall_row_really_stalled_and_the_unknown_tool_ran_nothing(self):
        for name in _EQUAL:
            outcome = _graph(name)["outcome"]
            assert (outcome["status"], outcome["stop_reason"]) == ("failed", "stalled")
            assert outcome["tools"] == []

    def test_a_row_with_no_listed_difference_is_one_of_these(self):
        assert set(_ROWS) == set(_EQUAL) | set(_DIFFERENCES)


class TestTheEnumeratedDifferences:
    """Part 3: every other row differs from the handler path by exactly the listed kinds."""

    @pytest.mark.parametrize("name", sorted(_DIFFERENCES))
    def test_the_row_differs_by_exactly_the_enumerated_kinds(self, name):
        found = diff.explain_run(_handler(name), _graph(name))
        assert found == {i: frozenset(k) for i, k in _DIFFERENCES[name].items()}, (
            f"{name}: the differences moved (a kind 'unexplained' is a difference outside the list)"
        )

    @pytest.mark.parametrize("name", sorted(_DIFFERENCES))
    def test_a_differing_row_is_the_same_run_with_the_same_outcome(self, name):
        graph, handler = _graph(name), _handler(name)
        assert len(graph["requests"]) == len(handler["requests"])
        assert [r["label"] for r in graph["requests"]] == [
            r["label"] for r in handler["requests"]
        ]
        assert graph["outcome"] == handler["outcome"]

    def test_no_row_lists_a_kind_outside_the_vocabulary(self):
        listed = set().union(
            *(k for row in _DIFFERENCES.values() for k in row.values())
        )
        assert listed <= diff.KINDS
        assert "unexplained" not in listed

    def test_the_empty_input_call_is_the_same_call_on_both_paths(self):
        """The recovered input is what the tool receives AND what the observation prints."""
        from fsm_llm.tools import ToolRegistry

        seen: list[list[tuple[str, dict[str, Any]]]] = []
        original = ToolRegistry.execute

        def spy(self, tool_call, **kwargs):
            seen[-1].append((tool_call.tool_name, dict(tool_call.parameters)))
            return original(self, tool_call, **kwargs)

        ToolRegistry.execute = spy  # type: ignore[method-assign]
        try:
            seen.append([])
            runs.run_case("react_empty_input")
            seen.append([])
            uncached = runs.run_graph_case(
                runs.graph_doc("react"), script={"tool_input": {}}
            )
        finally:
            ToolRegistry.execute = original  # type: ignore[method-assign]
        assert seen[0] == seen[1] == [("search", {"x": runs._TASK})]
        assert uncached["outcome"]["tools"] == [["search", {"x": runs._TASK}]]

    @pytest.mark.parametrize("family", ["react", "reflexion"])
    def test_the_timed_out_row_ends_ok_on_both_paths(self, family):
        for run in (_graph, _handler):
            outcome = run(f"{family}_timed_out_tool")["outcome"]
            assert (outcome["status"], outcome["stop_reason"]) == ("ok", "answered")

    def test_the_reflexion_rows_reflected_where_the_handler_path_did(self):
        """The shape of a reflexion run: evaluate, reflect, then think again (the rows' labels)."""
        for name in ("reflexion", "reflexion_stall", "reflexion_forced_stop"):
            labels = [r["label"] for r in _graph(name)["requests"]]
            assert labels[3:8] == [
                "field:evaluation_passed",
                "field:evaluation_score",
                "field:evaluation_feedback",
                "field:reflection",
                "field:lessons",
            ]


_NEVER: dict[str, Any] = {"terminate_at": None, "pass_at": None}


@functools.cache
def _cap_runs() -> tuple[dict[str, Any], dict[str, Any]]:
    """The handler run and the graph run of reflexion that never passes and never terminates (max 10)."""
    case = runs.Case(runs._react("reflexion", max_iterations=10), script=_NEVER)
    return runs._run(case), runs.run_graph_case(
        runs.graph_doc("reflexion"), script=_NEVER, max_iterations=10
    )


class TestTheReflectionCap:
    """The cap on reflections is not a corpus row: it is run here against the handler path."""

    def test_the_third_reflection_forces_the_stop_on_the_same_requests(self):
        handler, graph = _cap_runs()
        assert len(graph["requests"]) == len(handler["requests"]) == 27
        assert [r["label"] for r in graph["requests"]] == [
            r["label"] for r in handler["requests"]
        ]
        # think does not ask should_terminate again: the cap set it (2 fields, not 3)
        assert [r["label"] for r in graph["requests"]][-3:] == [
            "field:tool_name",
            "field:tool_input",
            "reply",
        ]

    def test_the_cap_ends_failed_on_both_paths(self):
        handler, graph = _cap_runs()
        assert handler["outcome"]["stop_reason"] == "forced_pass"
        assert graph["outcome"]["status"] == handler["outcome"]["status"] == "failed"
        assert graph["outcome"]["tools"] == handler["outcome"]["tools"]

    def test_the_differences_are_the_listed_kinds_and_one_key_order(self):
        handler, graph = _cap_runs()
        found = diff.explain_run(handler, graph)
        assert set().union(*found.values()) <= diff.KINDS
        assert found[26] == {
            "call_result_visible",
            "trace_timestamp",
            "memory_timestamp",
            "context_key_order",
        }


class TestTheDifferenceVocabularyCatchesWhatItDoesNotList:
    """``explain`` is the gate of part 3: a planted difference outside the list must not pass."""

    @staticmethod
    def _request(context: dict[str, Any], tail: str = "") -> dict[str, Any]:
        text = json.dumps(context, indent=1)
        return {
            "system_prompt": f"head\n<current_context><![CDATA[\n{text}\n]]></current_context>\n{tail}",
            "response_format": None,
        }

    def test_equal_requests_have_no_difference(self):
        request = self._request({"a": 1})
        assert diff.explain(request, request) == frozenset()

    def test_the_listed_kinds_are_recognised_alone(self):
        entry = {"iteration": 1, "timestamp": "<ts>"}
        base = {"task": "t", "agent_trace": [entry]}
        bare = {"task": "t", "agent_trace": [{"iteration": 1}]}
        assert diff.explain(self._request(base), self._request(bare)) == {
            "trace_timestamp"
        }
        record = {**bare, "call_result": {"status": "ok"}}
        assert diff.explain(self._request(bare), self._request(record)) == {
            "call_result_visible"
        }
        assert diff.explain(
            self._request({"a": 1, "b": 2}), self._request({"b": 2, "a": 1})
        ) == {"context_key_order"}
        slow = (
            "timed out after 0.05 s; its outcome is unknown: it may still be running and its "
            "side effects may still happen. Do not assume it did not run"
        )
        assert diff.explain(
            self._request({"o": f"x {slow}"}),
            self._request({"o": "x stopped waiting; its outcome is unknown"}),
        ) == {"timeout_sentence"}

    def test_a_memory_timestamp_is_recognised_in_all_three_places_it_shows(self):
        entry = {"episode": 1, "task_summary": "t"}
        stamped = {**entry, "timestamp": "<ts>"}
        # the reply context
        assert diff.explain(
            self._request({"episodic_memory": [stamped]}),
            self._request({"episodic_memory": [entry]}),
        ) == {"memory_timestamp"}

        def extraction(memory: dict[str, Any]) -> dict[str, Any]:
            shown = {"episodic_memory": [memory], "task": "t"}
            return {
                "context": shown,
                "system_prompt": "Already extracted: " + json.dumps(shown),
            }

        # the context an extraction request carries (a dict) and the `Already extracted:` JSON text
        assert diff.explain(extraction(stamped), extraction(entry)) == {
            "memory_timestamp"
        }
        # any other difference in the same entry is not hidden by it
        other = {**entry, "episode": 2}
        assert "unexplained" in diff.explain(extraction(stamped), extraction(other))

    @pytest.mark.parametrize(
        "mutant",
        [
            {"task": "other", "agent_trace": [{"iteration": 1}]},
            {"task": "t", "agent_trace": [{"iteration": 2}]},
            {"task": "t", "agent_trace": [{"iteration": 1}], "extra": 1},
            {"task": "t", "agent_trace": [{"iteration": 1, "thought": "x"}]},
            {"task": "t"},
        ],
    )
    def test_a_difference_outside_the_list_is_unexplained(self, mutant):
        want = self._request(
            {"task": "t", "agent_trace": [{"iteration": 1, "timestamp": "<ts>"}]}
        )
        found = diff.explain(want, self._request(mutant))
        assert "unexplained" in found

    def test_a_listed_kind_cannot_hide_a_second_difference(self):
        want = self._request({"task": "t", "agent_trace": [{"iteration": 1}]})
        got = self._request(
            {"task": "u", "agent_trace": [{"iteration": 1}], "call_result": {}}
        )
        assert diff.explain(want, got) == {"call_result_visible", "unexplained"}

    def test_a_difference_outside_the_context_block_is_unexplained(self):
        a = self._request({"a": 1}, tail="one")
        b = self._request({"a": 1}, tail="two")
        assert diff.explain(a, b) == {"unexplained"}

    def test_a_reorder_that_also_changes_a_nested_key_order_is_unexplained(self):
        a = self._request({"a": {"x": 1, "y": 2}, "b": 2})
        b = self._request({"b": 2, "a": {"y": 2, "x": 1}})
        assert "unexplained" in diff.explain(a, b)


def _first_difference(got: list[dict], want: list[dict]) -> str:
    for index, (a, b) in enumerate(zip(got, want, strict=False)):
        if a != b:
            return f"request {index} ({a['label']} vs {b['label']}) differs"
    return f"{len(got)} requests against {len(want)} recorded"
