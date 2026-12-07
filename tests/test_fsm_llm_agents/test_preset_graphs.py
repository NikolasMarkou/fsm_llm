"""The five presets on the graph ``react`` (plan 791517ca, step 3).

``code-review``, ``data-extraction``, ``summarize``, ``verified_react`` and ``auto_memory`` extend the graph
``react`` (``extends: react``) instead of the private handler base ``react_base``; the two hook presets keep
their run hooks as driver seams (``PatternAgent.run``, step 2). This file holds what the conversion promises
and what it deliberately changes:

1. THE DOCUMENTS: the flat document of each preset is a graph pattern with no handler, the preset overlay
   no longer redeclares ``max_iterations`` (the graph ``react`` declares it) and keeps its default value, the
   hooks of the two hook presets are the ones the files named before.
2. EQUAL TO THE HANDLER PATH: the seven rows that were handler rows of ``pattern_request_bytes.json`` run on
   the graph and send, request for request, the requests recorded from the handler path
   (``tests/fixtures/executables/preset_handler_rows.json``), except the enumerated kinds of difference of
   ``tests/graph_differences.py``; the outcome is equal but for the parameters of the tool call, read as
   key names (D-006). The twenty-five wave-two scenarios of the presets
   (``handler_expected_wave2.json``) are held equal in ``test_wave2_frozen.py``.
3. THE GRAPH GOLDEN: the graph run of each row is the recorded one (``pattern_graph_request_bytes.json``).
4. THE NAMED DEVIATIONS (each one is a test below and a line of ``docs/executables.md``, never silent):
   ``input_values_dropped``, ``call_result_visible`` and ``trace_timestamp`` in the requests after a tool ran;
   the tool parameters of a trace entry are ``<omitted>`` values; a tool name must be state safe; the name of
   a run is the id of the preset; ``respond`` is a call state; ``periodic_reflection`` counts the core steps
   of a graph turn (``test_advance_driver.py``).
5. THE GUARDS THAT STAY: a retry asks the human again, a denied tool never runs, a model-written preset
   cannot bind a hook and an unlisted hook-bearing base is refused.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from fsm_llm import agents as A
from fsm_llm.agents import pattern_files as pf
from fsm_llm.agents import pattern_graph as pg
from fsm_llm.agents.constants import Defaults
from fsm_llm.agents.definitions import AgentConfig
from fsm_llm.agents.pattern_agent import PatternAgent
from fsm_llm.core.definitions import AgentError
from fsm_llm.core.definitions.executable import parse_executable
from fsm_llm.core.verify.executable import load_executable
from fsm_llm.engine.executables.namespaces import namespace_resolver
from fsm_llm.policy import HumanInTheLoop
from fsm_llm.tools import ToolRegistry
from tests import graph_differences as diff
from tests import pattern_runs as runs
from tests import preset_handler_rows as phr
from tests.executables_corpus import GRAPH_REQUEST_BYTES_PATH
from tests.test_fsm_llm.kind_corpus import _frozen_today

PRESETS = (
    "code-review",
    "data-extraction",
    "summarize",
    "verified_react",
    "auto_memory",
)
HOOK_PRESETS = {
    "verified_react": ("agents.verify_retry", "agents.periodic_reflection"),
    "auto_memory": ("agents.memory_recall", "agents.memory_remember"),
}
#: the default ``max_iterations`` each preset file gives: the values the three plain files had, and the
#: ``AgentConfig`` default (10) for the two hook presets, which named none (the graph ``react`` says 5, so the
#: files say 10 again: a standalone ``PatternAgent`` over either keeps the cap it had)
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
#: the rows the handler path froze with their texts, and the request index -> kinds of difference of each
_AFTER_ONE_TOOL = {3: _DROP, 4: _DROP, 5: _DROP, 6: _TRACE}
_AFTER_TWO_ATTEMPTS = {**_AFTER_ONE_TOOL, 10: _DROP, 11: _DROP, 12: _DROP, 13: _TRACE}
DIFFERENCES: dict[str, dict[int, set[str]]] = {
    "auto_memory": _AFTER_ONE_TOOL,
    "auto_memory_floor": _AFTER_ONE_TOOL,
    "verified_react_approval": _AFTER_ONE_TOOL,
    "verified_react_retry": _AFTER_TWO_ATTEMPTS,
    "verified_react_rejected": _AFTER_TWO_ATTEMPTS,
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


class TestThePresetDocuments:
    @pytest.mark.parametrize("name", PRESETS)
    def test_a_preset_extends_the_graph_react_and_is_a_graph_pattern(self, name):
        document = pf.load_document(name)
        envelope = pf.load_envelope(name)

        assert document["body"]["extends"] == "react"
        assert pg.is_graph_pattern(envelope)
        assert envelope.body.handlers == []
        assert envelope.requires.executables == ["react"]

    @pytest.mark.parametrize("name", PRESETS)
    def test_a_preset_does_not_redeclare_max_iterations_and_keeps_its_default(
        self, name
    ):
        document = pf.load_document(name)
        envelope = pf.load_envelope(name)

        assert "max_iterations" not in document["body"]["options_schema"]["properties"]
        assert envelope.body.options["max_iterations"] == FILE_MAX_ITERATIONS[name]
        assert "max_iterations" in envelope.body.options_schema.properties

    @pytest.mark.parametrize(
        ("name", "temperature", "cap"),
        [("code-review", 0.3, 5), ("data-extraction", 0.1, 3), ("summarize", 0.3, 3)],
    )
    def test_the_plain_presets_still_apply_their_defaults_to_the_config(
        self, name, temperature, cap
    ):
        agent = PatternAgent(
            pf.load_envelope(name), runs._tools(), llm_interface=runs.ScriptedModel()
        )

        assert (agent.config.temperature, agent.config.max_iterations) == (
            temperature,
            cap,
        )

    @pytest.mark.parametrize("name", sorted(HOOK_PRESETS))
    def test_a_standalone_hook_preset_keeps_the_cap_of_the_config_default(self, name):
        """Re-based on ``react`` (default 5) a file that names no ``max_iterations`` would have halved its cap."""
        agent = PatternAgent(
            pf.load_envelope(name), runs._tools(), llm_interface=runs.ScriptedModel()
        )

        assert agent.config.max_iterations == AgentConfig(model="m").max_iterations

    @pytest.mark.parametrize("name", sorted(HOOK_PRESETS))
    def test_a_hook_preset_keeps_the_hooks_its_file_named(self, name):
        envelope = pf.load_envelope(name)

        assert tuple(h.hook for h in envelope.body.run.hooks) == HOOK_PRESETS[name]
        assert set(HOOK_PRESETS[name]) <= set(envelope.requires.handlers)

    def test_react_base_is_no_longer_extended_by_a_file_but_is_still_loadable(self):
        assert all(
            pf.load_document(n)["body"].get("extends") != "react_base"
            for n in pf.PATTERN_ORDER
        )
        assert pf.load_envelope("react_base").id == "react_base"
        assert not pg.is_graph_pattern(pf.load_envelope("react_base"))

    def test_a_preset_build_of_a_class_is_a_graph_agent_with_the_hooks_of_its_file(
        self,
    ):
        verified = A.VerifiedReactAgent(
            runs._tools(), config=runs._config(), llm_interface=runs.ScriptedModel()
        )
        memory = A.AutoMemoryReactAgent(
            runs._tools(), config=runs._config(), llm_interface=runs.ScriptedModel()
        )

        assert verified._graph and memory._graph
        assert verified._retrying and not memory._retrying


class TestThePresetRowsOnTheGraphEqualTheHandlerPath:
    """Every request of the five preset rows differs from the handler path by an enumerated kind or not at all."""

    @pytest.mark.parametrize("name", sorted(DIFFERENCES))
    def test_the_row_differs_by_exactly_the_enumerated_kinds(self, name):
        handler = phr.row(name)
        graph = runs.run_case(name)

        found = diff.explain_run({"texts": handler["texts"]}, graph)

        assert {i: set(kinds) for i, kinds in found.items()} == DIFFERENCES[name]
        assert len(graph["requests"]) == len(handler["requests"])

    @pytest.mark.parametrize("name", sorted(DIFFERENCES))
    def test_the_labels_and_calls_of_every_request_are_the_handler_paths(self, name):
        handler, graph = phr.row(name), runs.run_case(name)

        assert [(r["call"], r["label"]) for r in graph["requests"]] == [
            (r["call"], r["label"]) for r in handler["requests"]
        ]

    @pytest.mark.parametrize("name", sorted(DIFFERENCES))
    def test_the_requests_before_the_first_tool_ran_are_byte_equal(self, name):
        handler, graph = phr.row(name), runs.run_case(name)

        assert graph["requests"][:3] == handler["requests"][:3]

    @pytest.mark.parametrize("name", sorted(DIFFERENCES))
    def test_the_outcome_is_equal_with_the_tool_parameters_read_as_keys(self, name):
        handler, graph = phr.row(name), runs.run_case(name)

        assert _keys_only(graph["outcome"]) == _keys_only(handler["outcome"])

    @pytest.mark.parametrize(("stream", "plain"), sorted(phr.STREAM_OF.items()))
    def test_a_stream_sends_the_requests_of_its_run_and_ends_with_one_chunk(
        self, stream, plain
    ):
        got = runs.run_case(stream)

        assert got["requests"] == runs.run_case(plain)["requests"]
        assert got["outcome"]["chunks"] == ["Answer: ok"]
        assert [r["sha256"] for r in phr.row(stream)["requests"]] == [
            r["sha256"] for r in phr.row(plain)["requests"]
        ]

    def test_the_rows_that_were_equal_before_the_tool_ran_say_so(self):
        """A row that is wholly unexplained would pass an empty ``DIFFERENCES``: the table has teeth."""
        assert all(DIFFERENCES.values())
        assert diff.explain({"a": 1}, {"a": 2}) == frozenset({"unexplained"})


class TestTheGraphGoldenOfThePresets:
    @pytest.mark.parametrize("name", runs.PRESET_ROWS)
    def test_the_run_equals_the_graph_golden(self, name):
        got, want = runs.run_case(name), _GOLDEN[name]

        assert got["requests"] == want["requests"], name
        assert got["outcome"] == want["outcome"], name

    @pytest.mark.parametrize("name", runs.PRESET_ROWS)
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

    def test_the_preset_rows_are_not_in_the_handler_goldens_any_more(self):
        from tests.executables_corpus import HANDLER_ORDER_PATH, REQUEST_BYTES_PATH

        for path in (HANDLER_ORDER_PATH, REQUEST_BYTES_PATH):
            held = set(json.loads(path.read_text(encoding="utf-8")))
            assert not held & set(runs.PRESET_ROWS), path.name

    def test_the_handler_gate_of_the_private_base_is_still_pinned_with_the_presets_old_row(
        self,
    ):
        from tests.executables_corpus import HANDLER_ORDER_PATH, REQUEST_BYTES_PATH

        order = json.loads(HANDLER_ORDER_PATH.read_text(encoding="utf-8"))
        assert order["react_base_approval"][0][0] == "AgentHITLGate"
        held = json.loads(REQUEST_BYTES_PATH.read_text(encoding="utf-8"))
        old = phr.row("verified_react_approval")["requests"]
        assert held["react_base_approval"]["requests"] == old


class TestWhatTheRowsReach:
    """A row that never reached the text it guards would pass a wrong golden: check it did (ported from the
    handler blind-spot tests of ``test_pattern_request_bytes.py``)."""

    @staticmethod
    def _texts(name: str) -> list[str]:
        case = runs._preset_cases()[name]
        model = runs.make_model(case)
        agent = case.build(model)
        with _frozen_today():
            if case.stream:
                list(agent.run_stream(case.task))
            else:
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

    def test_the_recall_floor_keeps_only_the_memory_above_it(self):
        floor = " ".join(self._texts("auto_memory_floor"))
        everything = " ".join(self._texts("auto_memory"))

        assert "second shelf" in floor and "Beta is unrelated" not in floor
        assert "Beta is unrelated" in everything

    def test_the_approval_row_reached_the_flagged_tool_through_the_engines_ask(self):
        assert _GOLDEN["verified_react_approval"]["outcome"]["tools"][0][0] == "search"
        labels = {r["label"] for r in _GOLDEN["verified_react_approval"]["requests"]}
        assert "field:tool_name" in labels and "reply" in labels


class TestADeviationIsNamed:
    def test_a_trace_entry_names_the_keys_of_a_tool_input_and_omits_its_values(self):
        """D-006 of plan b6b24aef carried to the presets: the handler path kept ``{"x": "1"}``."""
        model = runs.ScriptedModel()
        agent = A.VerifiedReactAgent(
            runs._tools(), config=runs._config(), llm_interface=model
        )
        with _frozen_today():
            result = agent.run(runs._TASK)

        assert [c.parameters for c in result.trace.tool_calls] == [{"x": "<omitted>"}]
        handler = phr.row("verified_react_retry")["outcome"]["tools"]
        assert handler == [["search", {"x": "1"}]]

    @pytest.mark.parametrize("tool", ["_lookup", "web-search"])
    def test_a_tool_name_that_is_not_state_safe_is_refused_by_name(self, tool):
        """The handler loop took any name; a graph makes the name a state id and a call target."""
        agent = A.VerifiedReactAgent(
            _lookup_tools(tool),
            config=runs._config(),
            llm_interface=runs.ScriptedModel(),
        )

        with pytest.raises(AgentError, match=r"is not .*rename the tool"):
            agent.run("q")

    def test_the_memory_tools_of_a_memory_agent_are_refused_by_the_parameter_name(self):
        """``create_memory_tools`` registers ``remember(key, value)``: a call input must be a public name,
        so the graph refuses ``key`` (before this step the run died in the loader with a ``ValueError``);
        the handler loop took it. A memory agent that wants tools of its own names its parameters apart."""
        from fsm_llm import WorkingMemory
        from fsm_llm.agents import create_memory_tools

        registry = ToolRegistry()
        for tool in create_memory_tools(WorkingMemory()):
            registry.register(tool)
        agent = A.AutoMemoryReactAgent(
            registry, config=runs._config(), llm_interface=runs.ScriptedModel()
        )

        with pytest.raises(AgentError, match=r"parameter .key..*rename the parameter"):
            agent.run("remember the milk")

    def test_the_name_of_a_preset_run_is_the_id_of_the_preset(self):
        for name in ("code-review", "verified_react", "auto_memory"):
            agent = PatternAgent(
                pf.load_envelope(name),
                runs._tools(),
                llm_interface=runs.ScriptedModel(),
            )
            # the handler base said "react" through its run block; the graph react says nothing
            assert agent._agent_type == name

    def test_the_respond_tool_of_auto_memory_is_one_more_call_state_of_the_graph(self):
        agent = A.AutoMemoryReactAgent(
            runs._tools(), config=runs._config(), llm_interface=runs.ScriptedModel()
        )
        off = A.AutoMemoryReactAgent(
            runs._tools(),
            enable_respond=False,
            config=runs._config(),
            llm_interface=runs.ScriptedModel(),
        )

        assert "run_respond" in agent._fsm_for_run("t", None)["states"]
        assert "run_respond" not in off._fsm_for_run("t", None)["states"]

    def test_the_step_ceiling_of_a_preset_is_the_graph_rule(self):
        agent = A.VerifiedReactAgent(
            runs._tools(), config=runs._config(), llm_interface=runs.ScriptedModel()
        )

        assert (
            agent._step_ceiling(5)[0]
            == 5 * pg.GRAPH_STEPS_PER_ITERATION + pg.GRAPH_STEP_MARGIN
        )

    def test_a_preset_class_takes_use_classification_as_the_graph_variant(self):
        plain = A.VerifiedReactAgent(
            runs._tools(), config=runs._config(), llm_interface=runs.ScriptedModel()
        )
        classified = A.VerifiedReactAgent(
            runs._tools(),
            use_classification=True,
            config=runs._config(),
            llm_interface=runs.ScriptedModel(),
        )

        assert classified._fsm_for_run("t", None) != plain._fsm_for_run("t", None)
        assert classified._options["classification"] is True


class TestTheGuardsThatStay:
    @staticmethod
    def _verifier(accept_from: int):
        seen: list[str] = []

        def verify(answer: str, context: dict[str, Any]) -> Any:
            seen.append(answer)
            return {"ok": len(seen) >= accept_from, "feedback": "again"}

        return verify

    def test_a_retry_asks_the_human_again_for_a_flagged_tool(self):
        """The handler path asked once per attempt and so does the graph: a grant is bound to one call."""
        asks: list[dict[str, Any]] = []

        def callback(request: Any) -> bool:
            asks.append(dict(request.parameters))
            return True

        agent = A.VerifiedReactAgent(
            runs._tools(flagged=True),
            hitl=HumanInTheLoop(approval_callback=callback),
            config=AgentConfig(
                model="m", max_iterations=5, verification_fn=self._verifier(2)
            ),
            llm_interface=runs.ScriptedModel(),
        )
        with _frozen_today():
            result = agent.run(runs._TASK)

        assert len(asks) == 2
        assert (result.success, result.trace.tools_used) == (True, ["search"])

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
        agent = A.VerifiedReactAgent(
            registry,
            hitl=runs._denying(),
            config=AgentConfig(
                model="m", max_iterations=3, verification_fn=self._verifier(99)
            ),
            llm_interface=runs.ScriptedModel(),
        )
        with _frozen_today():
            agent.run(runs._TASK)

        assert ran == []

    def test_a_retried_run_builds_a_fresh_api_per_attempt_with_no_handler_of_the_pattern(
        self, monkeypatch
    ):
        from fsm_llm.agents.base.agent import BaseAgent

        seen: list[list[Any]] = []
        original = BaseAgent._prepare_run_api

        def spy(self, fsm_def, agent_type, handlers):
            api = original(self, fsm_def, agent_type, handlers)
            seen.append(list(api.handler_system.handlers))
            return api

        monkeypatch.setattr(BaseAgent, "_prepare_run_api", spy)
        runs.run_case("verified_react_retry")

        assert len(seen) == 2
        for handlers in seen:
            assert [h.name for h in handlers] == ["AgentError", "AgentContextCompactor"]
        assert not {id(h) for h in seen[0]} & {id(h) for h in seen[1]}

    def test_a_model_written_preset_over_a_graph_base_may_not_bind_a_hook(self):
        document = {
            "schema": "fsm-llm/executable",
            "kind": "pattern",
            "id": "m",
            "body": {
                "extends": "react",
                "run": {"hooks": [{"hook": "agents.verify_retry", "at": "after_run"}]},
            },
        }

        envelope, report = load_executable(
            document,
            resolver=namespace_resolver(),
            origin="model",
            allow={"executables": ["react"], "tools": [], "callables": ["tools"]},
            bases=pf._as_written,
        )

        assert envelope is None
        assert any("body.run.hooks" in e for e in report.errors)

    def test_a_model_written_preset_over_a_hook_bearing_base_needs_that_base_on_the_allow_list(
        self,
    ):
        document = {
            "schema": "fsm-llm/executable",
            "kind": "pattern",
            "id": "m",
            "body": {"extends": "verified_react"},
        }

        refused, report = load_executable(
            document,
            resolver=namespace_resolver(),
            origin="model",
            allow={"executables": [], "tools": [], "callables": ["tools"]},
            bases=pf._as_written,
        )
        listed, listed_report = load_executable(
            document,
            resolver=namespace_resolver(),
            origin="model",
            allow={
                "executables": ["verified_react"],
                "tools": [],
                "callables": ["tools"],
            },
            bases=pf._as_written,
        )

        assert refused is None and any(
            "not on the allow-list" in e for e in report.errors
        )
        # the operator listed the base: its hooks are the base's, and only the base's (none of the model's)
        assert listed_report.is_valid
        assert [h.hook for h in listed.body.run.hooks] == list(
            HOOK_PRESETS["verified_react"]
        )

    def test_a_model_written_copy_of_a_shipped_preset_with_its_hooks_is_refused(self):
        document = pf.load_document("auto_memory")

        envelope, report = load_executable(
            document,
            resolver=namespace_resolver(),
            origin="model",
            allow={"executables": ["react"], "tools": [], "callables": ["tools"]},
            bases=lambda n: parse_executable(pf.load_document(n)),
        )

        assert envelope is None
        assert any("body.run.hooks" in e for e in report.errors)
