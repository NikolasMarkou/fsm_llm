"""The shipped graph templates of ``react`` and ``reflexion`` against their own golden and against the RECORDED handler path (plans 31d45e86, 984b4c50 and b6b24aef).

``agents/patterns/react.json`` and ``reflexion.json`` are patterns written as graph TEMPLATES: kind
``pattern``, ``body.fsm`` carries a ``template`` header, no handler, no hook, no callable, only the forms of
the one graph (``set``, ``visits``, ``call`` of a primitive, ``obj``, ``result``) and ``$each`` over the
``tools`` option, which generates one ``call`` state per tool of the run. ``react_approval`` and
``reflexion_approval`` are the same documents run with the ``approval`` variant. ``pattern_runs.run_graph_row``
expands a row (options from the tools, ``agents.pattern_tools.tool_options``) and returns the shape of
``run_case``: the sha256 of every request the model received, the full normalised requests, and the outcome.

Until plan b6b24aef step 5 these rows were also run on the handler react and reflexion, request for request.
That path is deleted: what it did on each row is the recorded fixture
``tests/fixtures/executables/graph_mode_expected.json`` (``tests/handler_frozen.py``, section ``rows``),
frozen from commit 63e19c04. Three things are pinned here (D-002 of plan 984b4c50):

1. The graph form's OWN golden, ``tests/fixtures/executables/pattern_graph_request_bytes.json``, written
   by ``python -m tests.executables_corpus --write``: every row of ``pattern_runs.GRAPH_ROWS`` sends
   exactly the recorded requests and ends with the recorded outcome.
2. The rows that were byte equal to the handler path: the graph sends the recorded handler requests.
3. For every other row, the exact enumerated differences from the recorded handler requests (the
   ``explain`` column of the record, made with ``graph_differences.explain_run`` when the handler path
   still existed): the table below is the whole list, and the record must say exactly that.

The enumerated differences (what the model sees, never what the run does: the outcome of every row is
equal to the handler path, with the tool inputs read as key names, D-001 of plan b6b24aef):

- ``trace_timestamp``: an ``agent_trace`` entry of the graph has no ``timestamp`` (an expression has no clock).
- ``memory_timestamp``: the same for an ``episodic_memory`` entry of reflexion (the episode is built by ``obj``).
- ``call_result_visible``: the uniform record of the ``call`` state shows in the reply prompt.
- ``timeout_sentence``: a timed-out tool is one fixed sentence, not the registry's failure text.
- ``context_key_order``: the refusal keys of a denied call are in another place of the context.
- ``input_values_dropped``: an observation, a trace entry and a refusal text name the key names of a tool
  input, never its values.
- ``counter_visible`` and ``approval_flag`` (step 4): the graph's ``no_tool_streak`` and the value of
  ``approval_required`` in a prompt that lists the whole context (``test_graph_mode_variants.py`` reaches
  them; no row of the 16 shows either).
"""

from __future__ import annotations

import functools
import json
import re
from typing import Any

import pytest

from fsm_llm.core.verify.check import check_fsm
from tests import graph_differences as diff
from tests import handler_frozen as hf
from tests import pattern_runs as runs
from tests.executables_corpus import GRAPH_REQUEST_BYTES_PATH

_DOCUMENTS = ("react", "reflexion")
_GRAPHS = ("react", "react_approval", "reflexion", "reflexion_approval")
_GOLDEN = json.loads(GRAPH_REQUEST_BYTES_PATH.read_text(encoding="utf-8"))

_ROWS = tuple(runs.GRAPH_ROWS)

#: rows byte equal to the handler path on every request
_EQUAL = ("react_stall", "react_unknown_tool")

_DROP = {"input_values_dropped"}


def _observed(keys: str, *, tool: str = "s", step: int = 1, result: str = "r") -> str:
    """One observation line as a graph writes it."""
    return (
        f"[Step {step}] Tool: {tool} | Input: your earlier tool_input (keys {keys}, "
        f"values not repeated here) | Result: {result}"
    )


_TRACE = {"trace_timestamp", "call_result_visible", *_DROP}
_MEMORY = {"memory_timestamp"}
_LAST_MEMORY = {"memory_timestamp", *_TRACE}
#: the extraction and reply requests after the tool ran (they show the observation or the refusal)
_AFTER_TOOL = {i: _DROP for i in range(3, 8)}
#: the three extraction requests of the think turn after the first reflection (they show the memory)
_THINK_AFTER = {i: {*_DROP, *_MEMORY} for i in (8, 9, 10)}
#: ... and of a second and a third reflection (the stall and the unknown tool run two): no tool ran
_STALLED = {i: _MEMORY for i in (8, 9, 10, 14, 15, 16, 17, 18, 19)}
_DENIED = {
    **{i: _DROP for i in range(3, 15)},
    15: {"call_result_visible", "context_key_order", *_DROP},
}
_SLOW = {"timeout_sentence", *_DROP}
#: row -> request index -> the kinds of difference of that request (the whole list, D-002)
_DIFFERENCES: dict[str, dict[int, set[str]]] = {
    "react": {3: _DROP, 4: _DROP, 5: _DROP, 6: _TRACE},
    "react_approval": {3: _DROP, 4: _DROP, 5: _DROP, 6: _TRACE},
    "react_denied": _DENIED,
    "react_forced_stop": {**{i: _DROP for i in range(3, 9)}, 9: _TRACE},
    "react_empty_input": {3: _DROP, 4: _DROP, 5: _DROP, 6: _TRACE},
    "react_timed_out_tool": {
        3: _SLOW,
        4: _SLOW,
        5: _SLOW,
        6: {*_SLOW, "call_result_visible", "trace_timestamp"},
    },
    # reflexion: the memory entry of a reflection has no timestamp in the prompts that show it
    "reflexion": {**_AFTER_TOOL, **_THINK_AFTER, 11: _LAST_MEMORY},
    "reflexion_approval": {**_AFTER_TOOL, **_THINK_AFTER, 11: _LAST_MEMORY},
    "reflexion_denied": _DENIED,
    "reflexion_stall": _STALLED,
    "reflexion_forced_stop": {
        **_AFTER_TOOL,
        **_THINK_AFTER,
        **{i: _DROP for i in (11, 12, 13)},
        14: _LAST_MEMORY,
    },
    "reflexion_unknown_tool": _STALLED,
    "reflexion_empty_input": {**_AFTER_TOOL, **_THINK_AFTER, 11: _LAST_MEMORY},
    "reflexion_timed_out_tool": {
        **{i: _SLOW for i in range(3, 8)},
        **{i: {*_SLOW, *_MEMORY} for i in (8, 9, 10)},
        11: {*_SLOW, *_LAST_MEMORY},
    },
}


def _keys_only(outcome: dict[str, Any]) -> dict[str, Any]:
    """*outcome* of the handler path with each tool's parameters read as key names (D-001)."""
    return {
        **outcome,
        "tools": [[name, list(params)] for name, params in outcome["tools"]],
    }


def _handler(name: str) -> dict[str, Any]:
    """The RECORDED handler run of row *name*: ``{"requests", "outcome", "explain"}``."""
    return hf.cell("rows", name)  # type: ignore[no-any-return]


@functools.cache
def _graph(name: str) -> dict[str, Any]:
    return runs.run_graph_row(name)


def _template(name: str) -> dict[str, Any]:
    return json.loads(runs.graph_doc(name).read_text(encoding="utf-8"))


def _instance(name: str, tools: Any = None, **options: Any) -> Any:
    """The expanded definition of document *name* (``*_approval`` selects the variant) for *tools*."""
    from fsm_llm.agents.pattern_tools import tool_options
    from fsm_llm.core.definitions.executable_instance import instantiate_envelope
    from fsm_llm.core.verify.executable import load_executable
    from fsm_llm.engine.executables.namespaces import namespace_resolver

    envelope, report = load_executable(_template(name), resolver=namespace_resolver())
    assert report.is_valid, report.errors
    values = {
        "tools": tool_options(tools or runs._tools(many=True)),
        "max_iterations": 5,
        **options,
    }
    declared = envelope.body.options_schema.properties
    definition, _record = instantiate_envelope(
        envelope,
        options={k: v for k, v in values.items() if k in declared},
        variables={
            "think_instructions": "T",
            "context_names": "C",
            "tool_names": "search, calc",
        },
        variants=runs.graph_variants(name),
    )
    return definition


class TestTheGraphDocuments:
    @pytest.mark.parametrize("name", _DOCUMENTS)
    def test_a_document_binds_no_handler_hook_or_callable(self, name):
        document = _template(name)
        assert document["kind"] == "pattern"
        assert set(document["body"]) == {
            "fsm",
            "options_schema",
            "options",
            "variants",
        }
        # the tools are a host object (`callables: [tools]`, as the handler files claimed), nothing else is
        requires = document.get("requires", {})
        assert set(requires) <= {"tools", "callables"}
        assert requires.get("callables", ["tools"]) == ["tools"]
        assert document["lifecycle"] == "builtin"
        body = json.dumps(document["body"])
        for binding in ('"hooks"', '"callables"', '"registry"', '"run"'):
            assert binding not in body

    @pytest.mark.parametrize("name", _DOCUMENTS)
    def test_a_document_is_a_template_with_a_header_of_its_id_alone(self, name):
        document = _template(name)
        fsm = document["body"]["fsm"]
        assert fsm["template"] == {"id": f"{document['id']}_graph"}
        assert fsm["version"] == "5.0"
        states = runs.template_states(fsm)
        assert states["run_tool"]["call"]["inputs"] == "tool_input"
        assert set(document["body"]["options_schema"]["properties"]) == {
            "tools",
            "max_iterations",
            "context_keys",
            *(("max_reflections",) if name == "reflexion" else ()),
            # step 4 of plan b6b24aef: the react twin of use_classification and of output_schema
            *(
                ("classification", "schema_field_names", "tool_intents")
                if name == "react"
                else ()
            ),
        }

    @pytest.mark.parametrize("name", _DOCUMENTS)
    def test_a_document_loads_under_the_current_loader(self, name):
        from fsm_llm.core.verify.executable import load_executable
        from fsm_llm.engine.executables.namespaces import namespace_resolver

        _envelope, report = load_executable(
            _template(name), resolver=namespace_resolver()
        )
        assert report.is_valid, report.errors

    @pytest.mark.parametrize("name", _GRAPHS)
    def test_an_expanded_document_passes_the_loader_and_validator_of_check_fsm(
        self, name
    ):
        definition = _instance(name)
        body = definition.model_dump(mode="json", exclude_none=True)
        # the agent seeds ``agent_trace`` itself, so for the analysis it is an input beside the contract's
        report = check_fsm(
            body, inputs=[*_template(name)["contract"]["inputs"], "agent_trace"]
        )
        assert report.load_errors == []
        # the data-flow analysis is conservative about a handler-only key read with no default
        # (`forced_stop_reason`) or set on some paths only; nothing else is an error
        errors = [f for f in report.findings if f.severity == "error"]
        assert all(
            any(f"'{key}'" in f.message for key in body["handler_only_keys"])
            for f in errors
        )

    @pytest.mark.parametrize("name", _GRAPHS)
    def test_an_expanded_document_builds_its_trace_entries_with_obj_and_no_clock(
        self, name
    ):
        text = runs.graph_doc(name).read_text(encoding="utf-8")
        states = runs.template_states(_template(name)["body"]["fsm"])
        entry = states["recorded"]["set"]["agent_trace"]["merge"][1]["obj"]
        # D-001 of plan b6b24aef: the key names of the input, never its values
        assert entry[0::2] == [
            "iteration",
            "thought",
            "action",
            "observation",
            "tool_input_keys",
            "tool_status",
        ]
        assert "timestamp" not in text

    @pytest.mark.parametrize("family", ["react", "reflexion"])
    def test_the_approval_variant_differs_from_the_plain_run_in_nothing_but_its_gate(
        self, family
    ):
        plain = _instance(family).states
        approval = _instance(f"{family}_approval").states
        assert set(plain) == set(approval)
        changed = {s for s in plain if plain[s] != approval[s]}
        assert changed == {"run_tool", "conclude"}
        assert approval["run_tool"].set == {
            **plain["run_tool"].set,
            "approval_required": True,
        }

    def test_the_reflexion_graph_keeps_its_memory_in_a_capped_array_of_obj_entries(
        self,
    ):
        fsm = _template("reflexion")["body"]["fsm"]
        states = runs.template_states(fsm)
        remember = states["remember"]["set"]
        entry = remember["episodic_memory"]["merge"][1]["obj"]
        assert entry[0::2] == [
            "episode",
            "task_summary",
            "outcome",
            "reflection",
            "lessons",
        ]
        assert "timestamp" not in json.dumps(fsm)
        # the cap is the option, the count is the visit counter of the reflect state
        assert "options.max_reflections" in json.dumps(remember)
        assert remember["reflection_count"] == {"var": "visits.reflect"}
        assert set(states["reflect"]["clear"]) == {"reflection", "lessons"}
        assert set(states["evaluate"]["clear"]) == {
            "evaluation_passed",
            "evaluation_score",
            "evaluation_feedback",
        }


class TestTheGraphGolden:
    """Part 1: the graph form's own golden (``pattern_graph_request_bytes.json``)."""

    def test_the_golden_has_a_row_for_every_graph_row_preset_and_converted_pattern(
        self,
    ):
        # the seven preset rows (plan 791517ca step 3) are held by ``test_preset_graphs.py``
        assert set(_GOLDEN) == set(runs.GRAPH_ROWS) | set(runs.PRESET_ROWS) | set(
            runs.CONVERTED_ROWS
        )

    @pytest.mark.parametrize("name", runs.CONVERTED_ROWS)
    def test_a_converted_pattern_run_equals_its_golden(self, name):
        run, want = runs.run_case(name), _GOLDEN[name]
        # the run's own two handlers only: no pattern handler (a run that starts sub-runs, ``adapt``,
        # builds one ``API`` per run: one handler list each)
        handlers = run["handlers"]
        for each in handlers if isinstance(handlers[0][0], list) else [handlers]:
            assert [h[0] for h in each] == ["AgentError", "AgentContextCompactor"]
        assert run["requests"] == want["requests"], (
            f"{name}: {_first_difference(run['requests'], want['requests'])}"
        )
        assert run["outcome"] == want["outcome"], f"{name}: the outcome moved"

    @pytest.mark.parametrize("name", sorted(runs.agent_cases()))
    def test_a_converted_pattern_run_on_agent_equals_its_golden(self, name):
        # the same rows through ``Agent`` (plan f2de25c6 steps 3.1 to 3.4): the very recorded requests and
        # outcome, no fixture rewritten (a stream has no row: ``Agent`` has no ``run_stream``, D-007)
        run, want = runs.run_agent_case(name), _GOLDEN[name]
        assert run["requests"] == want["requests"], (
            f"{name}: {_first_difference(run['requests'], want['requests'])}"
        )
        assert run["outcome"] == want["outcome"], f"{name}: the outcome moved"

    def test_every_converted_pattern_that_is_no_stream_has_a_row_on_agent(self):
        served = {
            "maker_checker",
            "evaluator_optimizer",
            "rewoo",
            "debate",
            "prompt_chain",
            "plan_execute",
            "orchestrator",
            "adapt",
            "self_consistency",
        }
        rows = {n for n in runs.CONVERTED_ROWS if not n.endswith("_stream")}
        stem = re.compile(r"_(semantic|personas|empty|ungated|one_level)$")
        assert {n for n in rows if stem.sub("", n) in served} == set(runs.agent_cases())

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

    def test_the_golden_is_a_file_of_its_own_and_not_a_copy_of_the_recorded_handler_rows(
        self,
    ):
        from tests.executables_corpus import REQUEST_BYTES_PATH

        assert GRAPH_REQUEST_BYTES_PATH != REQUEST_BYTES_PATH
        # the rows that differ from the handler path are not the handler's bytes
        assert _GOLDEN["react"]["requests"][-1] != _handler("react")["requests"][-1], (
            "the graph golden of a differing row must not be a copy of the handler record"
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
        recorded = _handler(name)["explain"]
        assert recorded == {
            str(i): sorted(k) for i, k in sorted(_DIFFERENCES[name].items())
        }, (
            f"{name}: the differences moved (a kind 'unexplained' is a difference outside the list)"
        )

    @pytest.mark.parametrize("name", sorted(_DIFFERENCES))
    def test_a_differing_row_is_the_same_run_with_the_same_outcome(self, name):
        graph, handler = _graph(name), _handler(name)
        assert len(graph["requests"]) == len(handler["requests"])
        assert [r["label"] for r in graph["requests"]] == [
            r["label"] for r in handler["requests"]
        ]
        assert graph["outcome"] == _keys_only(handler["outcome"])
        # the recorded explanation holds only for the graph requests it was made against
        for index, differing in _DIFFERENCES[name].items():
            assert differing  # a listed index is a request that really differed
            assert graph["requests"][index] != handler["requests"][index], (name, index)

    def test_no_row_lists_a_kind_outside_the_vocabulary(self):
        listed = set().union(
            *(k for row in _DIFFERENCES.values() for k in row.values())
        )
        assert listed <= diff.KINDS
        assert "unexplained" not in listed

    def test_the_empty_input_call_is_the_same_call_as_the_handler_paths(self):
        """The recovered input is what the tool receives AND what the observation prints."""
        from fsm_llm.tools import ToolRegistry

        seen: list[tuple[str, dict[str, Any]]] = []
        original = ToolRegistry.execute

        def spy(self, tool_call, **kwargs):
            seen.append((tool_call.tool_name, dict(tool_call.parameters)))
            return original(self, tool_call, **kwargs)

        ToolRegistry.execute = spy  # type: ignore[method-assign]
        try:
            uncached = runs.run_graph_case(
                runs.graph_doc("react"), script={"tool_input": {}}
            )
        finally:
            ToolRegistry.execute = original  # type: ignore[method-assign]
        # the handler path recovered the task text as the one string parameter, and so does the graph
        assert seen == [("search", {"x": runs._TASK})]
        assert _handler("react_empty_input")["outcome"]["tools"] == [
            ["search", {"x": runs._TASK}]
        ]
        # the observation names the key the call passed, never the task text it recovered (D-001)
        assert uncached["outcome"]["tools"] == [["search", ["x"]]]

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
    """The RECORDED handler run and the live graph run of reflexion that never passes and never
    terminates (max 10)."""
    graph = runs.run_graph_case(
        runs.graph_doc("reflexion"), script=_NEVER, max_iterations=10
    )
    return hf.section("cap"), graph


class TestTheReflectionCap:
    """The cap on reflections is not a corpus row: it is run here against the recorded handler path."""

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
        assert graph["outcome"]["tools"] == _keys_only(handler["outcome"])["tools"]

    def test_the_differences_are_the_listed_kinds_and_one_key_order(self):
        handler, _graph_run = _cap_runs()
        found = {int(i): set(k) for i, k in handler["explain"].items()}
        assert set().union(*found.values()) <= diff.KINDS
        assert found[26] == {
            "call_result_visible",
            "trace_timestamp",
            "memory_timestamp",
            "context_key_order",
            "input_values_dropped",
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

    def test_the_dropped_input_values_are_recognised_in_every_place_they_show(self):
        handler = {
            "task": "t",
            "observations": [
                "[Step 1] Tool: s | Input: {'x': '1', 'n': 2} | Result: r"
            ],
            "agent_trace": [
                {
                    "iteration": 1,
                    "action": "s({'x': '1', 'n': 2})",
                    "tool_input": {"x": "1", "n": 2},
                    "tool_status": "success",
                }
            ],
            "agent_feedback": "The human reviewer denied the call s({'x': '1'}). "
            "Do not repeat it; choose another tool or approach.",
            "refused_actions": [
                "s({'x': '1'}): was refused by the human approver and was not performed."
            ],
        }
        graph = {
            "task": "t",
            "observations": [_observed("['x', 'n']")],
            "agent_trace": [
                {
                    "iteration": 1,
                    "action": "s(['x', 'n'])",
                    "tool_input_keys": ["x", "n"],
                    "tool_status": "success",
                }
            ],
            "agent_feedback": "The human reviewer denied the call s(['x']) made with your "
            "earlier tool_input. Do not repeat that same call: it counts as your tool selection "
            "and is closed. Choose none, unless another tool or different arguments are needed.",
            "refused_actions": [
                "s(['x']): was refused by the human approver and was not performed."
            ],
        }
        assert diff.explain(self._request(handler), self._request(graph)) == {
            "input_values_dropped"
        }

        # the flat text of an extraction request (a dict in `context`, the same text in the prompt)
        def shown(c: dict[str, Any]) -> dict[str, Any]:
            text = {k: v for k, v in c.items() if k != "agent_trace"}
            return {"context": text, "system_prompt": json.dumps(text)}

        assert diff.explain(shown(handler), shown(graph)) == {"input_values_dropped"}
        # a trace entry in a dumped request (compact, keys sorted), an empty input included
        for values, keys in (({"x": "1"}, ["x"]), ({}, [])):
            old = {
                "context": {"agent_trace": [{"tool_input": values, "tool_status": "s"}]}
            }
            new = {
                "context": {
                    "agent_trace": [{"tool_input_keys": keys, "tool_status": "s"}]
                }
            }
            assert diff.explain(old, new) == {"input_values_dropped"}

    @pytest.mark.parametrize(
        "mutant",
        [
            # the graph still writes a value under the new label
            {"observations": [_observed("{'x': '1'}")]},
            # another key list, another tool, another step
            {"observations": [_observed("['y']")]},
            {"observations": [_observed("['x']", tool="t")]},
            {"observations": [_observed("['x']", step=2)]},
            # the result is not part of the difference
            {"observations": [_observed("['x']", result="other")]},
            # the older graph line, which names the keys alone
            {"observations": ["[Step 1] Tool: s | Input keys: ['x'] | Result: r"]},
        ],
    )
    def test_a_dropped_input_cannot_hide_another_difference(self, mutant):
        want = self._request(
            {"observations": ["[Step 1] Tool: s | Input: {'x': '1'} | Result: r"]}
        )
        assert "unexplained" in diff.explain(want, self._request(mutant))

    def test_a_trace_entry_that_keeps_its_input_values_is_unexplained(self):
        want = self._request(
            {"agent_trace": [{"tool_input": {"x": "1"}, "tool_status": "success"}]}
        )
        kept = self._request(
            {
                "agent_trace": [
                    {
                        "tool_input": {"x": "1"},
                        "tool_input_keys": ["x"],
                        "tool_status": "success",
                    }
                ]
            }
        )
        assert "unexplained" in diff.explain(want, kept)
        other = self._request(
            {"agent_trace": [{"tool_input_keys": ["y"], "tool_status": "success"}]}
        )
        assert "unexplained" in diff.explain(want, other)

    def test_an_input_with_nested_braces_or_an_escape_is_not_read(self):
        nested = "[Step 1] Tool: s | Input: {'x': {'y': 1}} | Result: r"
        dropped = _observed("['x']")
        assert "unexplained" in diff.explain(
            self._request({"observations": [nested]}),
            self._request({"observations": [dropped]}),
        )
        quoted = "[Step 1] Tool: s | Input: {'x': 'say \"hi\"'} | Result: r"
        assert "unexplained" in diff.explain(
            self._request({"observations": [quoted]}),
            self._request({"observations": [dropped]}),
        )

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
