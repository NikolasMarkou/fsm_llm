"""The graph twins of ``react`` and ``react_approval`` against the handler path (plan 31d45e86, step 10).

``tests/fixtures/graphs/react.json`` and ``react_approval.json`` are the two patterns written as plain
graphs: kind ``fsm``, no handler, no hook, no callable, only the forms of the one graph (``set``, ``visits``,
``call`` of a primitive, ``result``). ``pattern_runs.run_graph_case`` runs one through
``FsmBodyExecutable(approver=)`` and returns the shape of ``run_case``, so a row compares the SAME scripted
model, tools and approver on both paths: the sha256 of every request the model received and the outcome.

What is pinned here is the Phase 1 verdict, row by row (D-022):

- EQUAL, byte for byte on every request and in the outcome: ``react_stall``, ``react_unknown_tool``.
- NOT EQUAL, each a strict xfail naming the gap, so the day a gap closes the row turns into a failure to
  fix here, not a silent pass: ``react``, ``react_approval``, ``react_denied``, ``react_forced_stop``,
  ``react_empty_input``, ``react_timed_out_tool``.

The gaps (``test_the_rows_differ_first_at`` pins WHERE each row first differs, so an xfail cannot hide a
second, unnamed difference):

(a) ``agent_trace`` entries are objects with a wall-clock ``timestamp``. A graph cannot build one:
    JsonLogic has no object constructor and, by the laws of the language, no clock. The reply prompt
    shows the trace, so the last request of every row that ran a tool differs.
(b) A ``call`` writes its uniform record (``call_result``) under a result key that ``set`` and ``clear``
    may not touch, so the record shows in the reply prompt and the golden has no such key.
(c) ``react_empty_input``: the handler path RECOVERS an empty ``tool_input`` from the task and records the
    recovered call in its observation (``Input: {'x': '<task>'}``); the graph runs the same call (the
    tool receives the same parameters on both paths, held below) but its observation prints
    ``tool_input`` as extracted (``Input: {}``), because printing the recovered object needs an object
    constructor (the gap of (a)). The outcome differs too: a graph reads the tool calls back from its
    observations. The first difference is request 3, the extraction after the first observation.
(d) ``react_timed_out_tool``: the handler path writes the registry's own failure text (``timed out after
    0.05 s ... it may still be running``); the graph holds only the closed reason ``tool_timeout`` of the
    record, so its observation is a fixed sentence that cannot carry the timeout value of the tool, which
    no expression can read. The first difference is request 3, the extraction after the first observation.

``react_denied`` differs at its last request through (b) and through the position of the refusal keys
(``approval_required``, ``approval_granted``, ``refused_actions``) in the context, which the graph and the
handler path write at different points of the turn.

Not started: the reflexion graph. The shipped handler rows and their goldens stay as they are
(``pattern_request_bytes.json`` is the parent's and is never regenerated to make a row here pass).
"""

from __future__ import annotations

import functools
import json
from typing import Any

import pytest

from fsm_llm.core.verify.check import check_fsm
from tests import pattern_runs as runs

_GRAPHS = ("react", "react_approval")

#: row -> (graph document, tools factory, approver factory, max_iterations)
_ROWS: dict[str, tuple[str, Any, Any, int]] = {
    "react": ("react", lambda: runs._tools(many=True), lambda: None, 5),
    "react_approval": (
        "react_approval",
        lambda: runs._tools(flagged=True),
        runs._hitl,
        5,
    ),
    "react_denied": (
        "react_approval",
        lambda: runs._tools(flagged=True),
        runs._denying,
        5,
    ),
    "react_stall": ("react", runs._tools, lambda: None, 5),
    "react_forced_stop": ("react", runs._tools, lambda: None, 3),
    "react_unknown_tool": ("react", runs._tools, lambda: None, 5),
    "react_empty_input": ("react", runs._tools, lambda: None, 5),
    "react_timed_out_tool": ("react", runs._slow_tools, lambda: None, 5),
}

_GAP_A = (
    "gap (a): agent_trace entries are objects with a wall-clock timestamp; JsonLogic has no object "
    "constructor and no clock, so the last (reply) request shows an empty trace"
)
_GAP_B = (
    "gap (b): the uniform call_result record sits under a result key set/clear may not touch, so it "
    "appears in the reply prompt and the golden has no such key"
)
_GAP_AB = f"{_GAP_A}; {_GAP_B}"
_GAP_DENIED = (
    f"{_GAP_B}; the refusal keys (approval_required, approval_granted, refused_actions) sit in a "
    "different position of the context"
)
_GAP_EMPTY = (
    "gap (c): the handler path records the RECOVERED call ({'x': <task>}) in the observation; the graph "
    "runs the same call but prints tool_input as extracted ({}), and printing the recovered object "
    "needs an object constructor (the gap of (a)); the first difference is request 3"
)
_GAP_TIMED_OUT = (
    "gap (d): the handler path writes the registry's failure text ('timed out after 0.05 s ...'); the "
    "graph holds only the closed reason tool_timeout of the record and cannot read the timeout value "
    "of the tool, so its observation is a fixed sentence; the first difference is request 3"
)

#: the rows whose requests are equal (the others carry the xfail of their gap)
_EQUAL = ("react_stall", "react_unknown_tool")
_REQUEST_GAPS = {
    "react": _GAP_AB,
    "react_approval": _GAP_AB,
    "react_denied": _GAP_DENIED,
    "react_forced_stop": _GAP_AB,
    "react_empty_input": _GAP_EMPTY,
    "react_timed_out_tool": _GAP_TIMED_OUT,
}
#: the index of the first request that differs, per row (None: none does)
_FIRST_DIFFERENCE = {
    "react": 6,
    "react_approval": 6,
    "react_denied": 15,
    "react_forced_stop": 9,
    "react_empty_input": 3,
    "react_timed_out_tool": 3,
    "react_stall": None,
    "react_unknown_tool": None,
}


@functools.cache
def _handler(name: str) -> dict[str, Any]:
    return runs.run_case(name)


@functools.cache
def _graph(name: str) -> dict[str, Any]:
    document, tools, approver, max_iterations = _ROWS[name]
    case = runs.CASES()[name]
    return runs.run_graph_case(
        runs.graph_doc(document),
        tools=tools,
        approver=approver,
        task=case.task,
        tool=case.tool,
        script=case.script,
        max_iterations=max_iterations,
    )


def _differs_at(name: str) -> int | None:
    got, want = _graph(name)["requests"], _handler(name)["requests"]
    for index, (a, b) in enumerate(zip(got, want, strict=False)):
        if a != b:
            return index
    return None if len(got) == len(want) else min(len(got), len(want))


def _gap(name: str) -> Any:
    return pytest.param(
        name,
        marks=pytest.mark.xfail(strict=True, reason=_REQUEST_GAPS[name]),
        id=name,
    )


_REQUEST_ROWS = [pytest.param(name, id=name) for name in _EQUAL] + [
    _gap(name) for name in _REQUEST_GAPS
]
_OUTCOME_ROWS = [
    pytest.param(name, id=name) for name in _ROWS if name != "react_empty_input"
] + [
    pytest.param(
        "react_empty_input",
        marks=pytest.mark.xfail(strict=True, reason=_GAP_EMPTY),
        id="react_empty_input",
    )
]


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

    def test_the_approval_twin_differs_from_react_in_nothing_but_its_gate(self):
        react = json.loads(runs.graph_doc("react").read_text(encoding="utf-8"))
        approval = json.loads(
            runs.graph_doc("react_approval").read_text(encoding="utf-8")
        )
        assert set(react["body"]["fsm"]["states"]) == set(
            approval["body"]["fsm"]["states"]
        )


class TestTheRowsThatAreEqual:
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


class TestTheRowsThatAreNot:
    """Each row is held by a strict xfail naming its gap (see the module docstring)."""

    @pytest.mark.parametrize("name", _REQUEST_ROWS)
    def test_the_requests_are_equal(self, name):
        assert _graph(name)["requests"] == _handler(name)["requests"]

    @pytest.mark.parametrize("name", _OUTCOME_ROWS)
    def test_the_outcome_is_equal(self, name):
        assert _graph(name)["outcome"] == _handler(name)["outcome"]

    @pytest.mark.parametrize("name", sorted(_FIRST_DIFFERENCE))
    def test_the_rows_differ_first_at(self, name):
        """Where a row first differs: an xfail above cannot hide a second, unnamed difference."""
        assert len(_graph(name)["requests"]) == len(_handler(name)["requests"])
        assert _differs_at(name) == _FIRST_DIFFERENCE[name]

    def test_the_empty_input_call_is_the_same_call_on_both_paths(self):
        """Gap (c) is a difference of the RECORD of the call: the tool got the same parameters."""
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
            _graph_uncached = runs.run_graph_case(
                runs.graph_doc("react"), script={"tool_input": {}}
            )
        finally:
            ToolRegistry.execute = original  # type: ignore[method-assign]
        assert seen[0] == seen[1] == [("search", {"x": runs._TASK})]
        assert _graph_uncached["outcome"]["tools"] == [["search", {}]]

    def test_the_timed_out_row_ends_ok_on_both_paths(self):
        for run in (_graph, _handler):
            outcome = run("react_timed_out_tool")["outcome"]
            assert (outcome["status"], outcome["stop_reason"]) == ("ok", "answered")
