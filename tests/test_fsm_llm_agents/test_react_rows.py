"""What the recorded rows of ``react`` and ``reflexion`` say beyond their bytes.

``test_request_bytes.py`` holds every request and outcome of these rows equal to the
recorded ones. These tests say in words what a re-recorded golden must still show.
"""

from __future__ import annotations

import functools
import json
from typing import Any

from fsm_llm.tools import ToolRegistry
from tests import pattern_runs as runs


@functools.cache
def _graph(name: str) -> dict[str, Any]:
    return runs.run_graph_row(name)


def _template(name: str) -> dict[str, Any]:
    return json.loads(runs.graph_doc(name).read_text(encoding="utf-8"))


class TestTheReflexionVariant:
    def test_the_reflexion_graph_keeps_its_memory_in_a_capped_array_of_obj_entries(
        self,
    ):
        # the reflexion graph is the `reflexion` variant of the react document: its ops add the three states
        ops = _template("react")["body"]["variants"]["reflexion"]
        states = {op["path"].rsplit("/", 1)[-1]: op["value"] for op in ops}
        remember = states["remember"]["set"]
        entry = remember["episodic_memory"]["merge"][1]["obj"]
        assert entry[0::2] == [
            "episode",
            "task_summary",
            "outcome",
            "reflection",
            "lessons",
        ]
        assert "timestamp" not in json.dumps(ops)
        # the cap is the option, the count is the visit counter of the reflect state
        assert "options.max_reflections" in json.dumps(remember)
        assert remember["reflection_count"] == {"var": "visits.reflect"}
        assert set(states["reflect"]["clear"]) == {"reflection", "lessons"}
        assert set(states["evaluate"]["clear"]) == {
            "evaluation_passed",
            "evaluation_score",
            "evaluation_feedback",
        }

    def test_a_reflexion_evaluates_and_reflects_before_it_thinks_again(self):
        for name in ("reflexion", "reflexion_stall", "reflexion_forced_stop"):
            labels = [r["label"] for r in _graph(name)["requests"]]
            assert labels[3:8] == [
                "field:evaluation_passed",
                "field:evaluation_score",
                "field:evaluation_feedback",
                "field:reflection",
                "field:lessons",
            ]

    def test_the_third_reflection_forces_the_stop(self):
        run = runs.run_graph_case(
            runs.graph_doc("reflexion"),
            script={"terminate_at": None, "pass_at": None},
            max_iterations=10,
        )
        labels = [r["label"] for r in run["requests"]]
        # think does not ask should_terminate again: the cap set it (2 fields, not 3)
        assert len(labels) == 27
        assert labels[-3:] == ["field:tool_name", "field:tool_input", "reply"]
        assert labels.count("field:reflection") == 3
        assert run["outcome"]["status"] == "failed"
        assert run["outcome"]["stop_reason"] == "forced_pass"


class TestTheReactRows:
    def test_a_stall_and_an_unknown_tool_run_nothing(self):
        for name in ("react_stall", "react_unknown_tool"):
            outcome = _graph(name)["outcome"]
            assert (outcome["status"], outcome["stop_reason"]) == ("failed", "stalled")
            assert outcome["tools"] == []

    def test_an_empty_input_is_the_task_and_the_trace_names_the_key_only(
        self, monkeypatch
    ):
        seen: list[tuple[str, dict[str, Any]]] = []
        original = ToolRegistry.execute

        def spy(self, tool_call, **kwargs):
            seen.append((tool_call.tool_name, dict(tool_call.parameters)))
            return original(self, tool_call, **kwargs)

        monkeypatch.setattr(ToolRegistry, "execute", spy)
        run = runs.run_graph_case(runs.graph_doc("react"), script={"tool_input": {}})
        assert seen == [("search", {"x": runs._TASK})]
        assert run["outcome"]["tools"] == [["search", ["x"]]]
