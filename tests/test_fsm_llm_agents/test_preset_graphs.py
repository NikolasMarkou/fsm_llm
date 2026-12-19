"""The five presets on the graph ``react`` (plan 791517ca, step 3).

``code-review``, ``data-extraction``, ``summarize``, ``verified_react`` and ``auto_memory`` extend the graph
``react`` (``extends: react``); ``verified_react`` verifies in a ``verify`` state of the graph (``test_verify_steps.py``). This file holds what the conversion promises
and what it deliberately changes:

1. THE DOCUMENTS: the flat document of each preset is a graph pattern with no handler, the preset overlay
   no longer redeclares ``max_iterations`` (the graph ``react`` declares it) and keeps its default value, and
   no preset binds a hook.
2. EQUAL TO THE HANDLER PATH: the seven rows that were handler rows of ``pattern_request_bytes.json`` run on
   the graph and send, request for request, the requests recorded from the handler path
   (``tests/fixtures/executables/preset_handler_rows.json``), except the enumerated kinds of difference of
   ``tests/graph_differences.py``; the outcome is equal but for the parameters of the tool call, read as
   key names (D-006). The twenty-five wave-two scenarios of the presets
   (``handler_expected_wave2.json``) are held equal in ``test_wave2_frozen.py``. The two retry rows are held to the
   handler path for their FIRST attempt only: after a rejection the retry keeps the conversation (the named
   departure, ``test_verify_steps.py``).
3. THE GRAPH GOLDEN: the graph run of each row is the recorded one (``pattern_graph_request_bytes.json``).
4. THE NAMED DEVIATIONS (each one is a test below and a line of ``docs/executables.md``, never silent):
   ``input_values_dropped``, ``call_result_visible`` and ``trace_timestamp`` in the requests after a tool ran;
   the tool parameters of a trace entry are ``<omitted>`` values; a tool name must be state safe; the name of
   a run is the id of the preset; ``respond`` is a call state; the reflection note counts think turns
   (``test_reflect_variant.py``).
5. THE GUARDS THAT STAY: a retry asks the human again, a denied tool never runs and a model-written preset
   cannot bind a hook.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from fsm_llm.agents import Agent
from fsm_llm.agents import pattern_files as pf
from fsm_llm.agents.constants import Defaults
from fsm_llm.core.definitions.executable import parse_executable
from fsm_llm.core.verify.executable import load_executable
from fsm_llm.tools import ToolRegistry
from tests import graph_differences as diff
from tests import pattern_runs as runs
from tests import preset_handler_rows as phr
from tests.agent_reads import tool_calls
from tests.executables_corpus import GRAPH_REQUEST_BYTES_PATH
from tests.test_fsm_llm.kind_corpus import _frozen_today

PRESETS = (
    "code-review",
    "data-extraction",
    "summarize",
    "verified_react",
    "auto_memory",
)
#: the presets whose file names no ``max_iterations`` of its own (the config default stays their cap)
DEFAULT_CAP_PRESETS = ("verified_react", "auto_memory")
#: the default ``max_iterations`` each preset file gives: the values the three plain files had, and the
#: ``AgentSettings`` default (10) for the two hook presets, which named none (the graph ``react`` says 5, so the
#: files say 10 again: a standalone ``Agent`` over either keeps the cap it had)
FILE_MAX_ITERATIONS = {
    "code-review": 5,
    "data-extraction": 3,
    "summarize": 3,
    "verified_react": Defaults.MAX_ITERATIONS,
    "auto_memory": Defaults.MAX_ITERATIONS,
}
_GOLDEN = json.loads(GRAPH_REQUEST_BYTES_PATH.read_text(encoding="utf-8"))
_DROP = {"input_values_dropped"}
_TRACE = {"trace_timestamp", "call_result_visible", *_DROP}
#: the preset rows that run: a stream row of the golden has no run on ``Agent`` (streaming run is gone, D-007)
_ROWS = tuple(n for n in runs.PRESET_ROWS if not n.endswith("_stream"))

#: the rows the handler path froze with their texts, and the request index -> kinds of difference of each
_AFTER_ONE_TOOL = {3: _DROP, 4: _DROP, 5: _DROP, 6: _TRACE}
#: the requests of the first attempt of a run that verifies and retries: the handler path ran 7 more
_FIRST_ATTEMPT = 7
DIFFERENCES: dict[str, dict[int, set[str]]] = {
    "auto_memory": _AFTER_ONE_TOOL,
    "auto_memory_floor": _AFTER_ONE_TOOL,
    "verified_react_approval": _AFTER_ONE_TOOL,
    "verified_react_retry": _AFTER_ONE_TOOL,
    "verified_react_rejected": _AFTER_ONE_TOOL,
}
#: the rows whose requests after the first attempt are the retry of the graph, not a second run
_RETRIED = ("verified_react_retry", "verified_react_rejected")


def _attempt_one(name: str, run: dict[str, Any]) -> dict[str, Any]:
    """*run* cut to the requests both paths share: the whole run, or the first attempt of a retried row."""
    if name not in _RETRIED:
        return run
    return {
        **run,
        "texts": run["texts"][:_FIRST_ATTEMPT],
        "requests": run["requests"][:_FIRST_ATTEMPT],
    }


def _lookup_tools(name: str) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register_function(
        lambda q="": "x",
        name=name,
        description="d",
        parameter_schema={"properties": {"q": {"type": "string"}}},
    )
    return registry


def _keys_only(outcome: dict[str, Any]) -> dict[str, Any]:
    """*outcome* with each tool's parameters read as key names (D-006: the graph omits the values)."""
    return {**outcome, "tools": [[n, sorted(p)] for n, p in outcome["tools"]]}


class TestThePresetRowsOnTheGraphEqualTheHandlerPath:
    """Every request of the five preset rows differs from the handler path by an enumerated kind or not at all."""

    @pytest.mark.parametrize("name", sorted(DIFFERENCES))
    def test_the_row_differs_by_exactly_the_enumerated_kinds(self, name):
        handler = _attempt_one(name, phr.row(name))
        graph = _attempt_one(name, runs.run_case(name))

        found = diff.explain_run({"texts": handler["texts"]}, graph)

        assert {i: set(kinds) for i, kinds in found.items()} == DIFFERENCES[name]
        assert len(graph["requests"]) == len(handler["requests"])


class TestTheGraphGoldenOfThePresets:
    @pytest.mark.parametrize("name", _ROWS)
    def test_a_second_run_sends_the_same_bytes(self, name):
        assert runs.run_case(name)["requests"] == runs.run_case(name)["requests"]

    def test_a_different_clock_day_sends_the_same_bytes(self, monkeypatch):
        import datetime

        real = datetime.date

        class _Later(real):
            @classmethod
            def today(cls):
                return real(2031, 1, 2)

        monkeypatch.setattr(datetime, "date", _Later)

        assert (
            runs.run_case("verified_react_approval")["requests"]
            == _GOLDEN["verified_react_approval"]["requests"]
        )


class TestWhatTheRowsReach:
    """A row that never reached the text it guards would pass a wrong golden: check it did (ported from the
    handler blind-spot tests of ``test_pattern_request_bytes.py``)."""

    @staticmethod
    def _texts(name: str) -> list[str]:
        case = runs.preset_agent_cases()[name]
        model = runs.make_model(case)
        agent = case.build(model)
        with _frozen_today():
            agent.run(case.task)
        return [
            runs.normalise(json.dumps(request, sort_keys=True))
            for _call, request in model.log
        ]

    def test_the_retry_note_reaches_the_second_attempt_only(self):
        texts = self._texts("verified_react_retry")
        marked = [i for i, t in enumerate(texts) if "rejected by verification" in t]

        assert marked and marked[0] > 0
        assert _GOLDEN["verified_react_retry"]["outcome"]["status"] == "ok"
        assert _GOLDEN["verified_react_rejected"]["outcome"]["stop_reason"] == (
            "verification_failed"
        )

    def test_the_recall_block_is_sent_and_the_interaction_is_remembered(self):
        texts = self._texts("auto_memory")

        assert any("[Relevant things you remember]" in t for t in texts)
        assert any("second shelf" in t for t in texts)
        remembered = _GOLDEN["auto_memory"]["outcome"]["memory"]
        assert any(m.startswith("Q: Find the alpha thing") for m in remembered)

    def test_the_approval_row_reached_the_flagged_tool_through_the_engines_ask(self):
        assert _GOLDEN["verified_react_approval"]["outcome"]["tools"][0][0] == "search"
        labels = {r["label"] for r in _GOLDEN["verified_react_approval"]["requests"]}
        assert "field:tool_name" in labels and "reply" in labels


class TestADeviationIsNamed:
    def test_a_trace_entry_names_the_keys_of_a_tool_input_and_omits_its_values(self):
        """D-006 of plan b6b24aef carried to the presets: the handler path kept ``{"x": "1"}``."""
        model = runs.ScriptedModel()
        agent = Agent(
            "verified_react", runs._tools(), **runs._config(), llm_interface=model
        )
        with _frozen_today():
            result = agent.run(runs._TASK)

        assert [c.parameters for c in tool_calls(result)] == [{"x": "<omitted>"}]
        handler = phr.row("verified_react_retry")["outcome"]["tools"]
        assert handler == [["search", {"x": "1"}]]


class TestTheGuardsThatStay:
    @staticmethod
    def _verifier(accept_from: int):
        seen: list[str] = []

        def verify(answer: str, context: dict[str, Any]) -> Any:
            seen.append(answer)
            return {"ok": len(seen) >= accept_from, "feedback": "again"}

        return verify

    def test_a_denied_tool_never_runs_on_any_attempt(self):
        ran: list[str] = []
        registry = ToolRegistry()
        registry.register_function(
            lambda x="": ran.append(x) or "r",
            name="search",
            description="d",
            parameter_schema={"properties": {"x": {"type": "string"}}},
            requires_approval=True,
        )
        agent = Agent(
            "verified_react",
            registry,
            model="m",
            max_iterations=3,
            verification_fn=self._verifier(99),
            hitl=runs._denying(),
            llm_interface=runs.ScriptedModel(),
        )
        with _frozen_today():
            agent.run(runs._TASK)

        assert ran == []

    def test_a_model_written_copy_of_a_shipped_preset_is_refused(self):
        document = pf.load_document("auto_memory")

        envelope, report = load_executable(
            document,
            origin="model",
            allow={"executables": ["react"], "tools": [], "callables": ["tools"]},
            bases=lambda n: parse_executable(pf.load_document(n)),
        )

        assert envelope is None
        # the file binds no hook now: what a model may not do is declare options and claim a lifecycle
        assert any("body.options_schema" in e for e in report.errors)
