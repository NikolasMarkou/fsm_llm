"""Graph mode: structured output, the classification variant and what graph mode refuses (plan b6b24aef, step 4).

Step 3 made ``PatternAgent`` run a handler-free template on the standard run. This file holds what step 4
added so that ``react`` and ``reflexion`` can ship as graphs (step 5) with the handler path as the
reference until then:

- ``config.output_schema`` (structured output): the agent-derived variant ``structured`` makes ``conclude``
  terminal, so the engine puts the response format into the final reply request exactly as on the handler
  path (D-013); ``structured_output`` equals the handler path's.
- ``use_classification`` (react): the option ``classification`` selects the variant of the same name (D-014).
- ``ReflexionAgent(evaluation_fn=)`` and every other host callable: refused in graph mode (D-015).
- A run with no tools: refused at construction in both modes (D-014).
- Stop-reason fidelity and its one named deviation (D-016).
- The parity matrix: ``ReactAgent`` and ``ReflexionAgent`` on the handler path against the graph through
  ``PatternAgent`` over approval on or off, structured output on or off, classification on or off.

The documents are the fixtures of ``tests/fixtures/graph_templates`` until step 5 ships them.
"""

from __future__ import annotations

import functools
import itertools
import json
from collections.abc import Callable
from contextlib import contextmanager
from typing import Any, ClassVar
from unittest import mock

import pytest
from pydantic import BaseModel

from fsm_llm import agents as A
from fsm_llm.agents.constants import StopReason
from fsm_llm.agents.pattern_agent import PatternAgent
from fsm_llm.agents.pattern_inputs import STRUCTURED_VARIANT
from fsm_llm.core.definitions import AgentError, DataExtractionResponse
from fsm_llm.engine.classification import Classifier
from fsm_llm.policy import HumanInTheLoop
from fsm_llm.tools import ToolRegistry
from tests import graph_differences as diff
from tests import pattern_runs as runs
from tests.test_fsm_llm.kind_corpus import _frozen_today

_NEVER = {"terminate_at": None, "pass_at": None}


class Out(BaseModel):
    value: str


class _JsonAnswer(runs.ScriptedModel):
    """A scripted model whose reply (and stream) is the JSON of ``Out``: the answer is parseable."""

    def generate_response(self, request: Any) -> Any:
        response = super().generate_response(request)
        return response.model_copy(
            update={"message": json.dumps({"value": "from-answer"})}
        )

    def generate_response_stream(self, request: Any) -> Any:
        self._note("generate_response", request)
        yield json.dumps({"value": "from-answer"})


@contextmanager
def _classifier(intent: str = "search"):
    """The classification extraction answers *intent* (the interface scripts no classifier reply)."""

    def call(self: Any, user_message: Any, *, multi_intent: bool, context: Any = None):
        return {"intent": intent, "confidence": 0.9, "reasoning": "m"}

    with mock.patch.object(Classifier, "_call_llm", call):
        yield


def _config(schema: type | None, max_iterations: int = 5) -> Any:
    config = runs._config(max_iterations=max_iterations)
    return config.model_copy(update={"output_schema": schema}) if schema else config


def _ask(asks: list[Any], request: Any) -> bool:
    """An approval callback that records the ask and says yes."""
    asks.append(request)
    return True


def _tools_of(approval: bool) -> ToolRegistry:
    return runs._tools(flagged=True) if approval else runs._tools(many=True)


def _pair(
    document: str,
    *,
    approval: bool = False,
    schema: type | None = None,
    classification: bool = False,
    model: Callable[[], runs.ScriptedModel] = lambda: runs.ScriptedModel("search"),
    max_iterations: int = 5,
    hitl: Callable[[], HumanInTheLoop] = runs._hitl,
) -> tuple[tuple[Any, runs.ScriptedModel], tuple[Any, runs.ScriptedModel]]:
    """``((handler result, model), (graph result, model))`` of one scripted configuration."""
    config = _config(schema, max_iterations)
    cls = A.ReactAgent if document == "react" else A.ReflexionAgent
    out = []
    for graph in (False, True):
        m = model()
        approver = hitl() if approval else None
        with _frozen_today(), _classifier() if classification else _nothing():
            if graph:
                agent: Any = runs.graph_pattern_agent(
                    runs.graph_doc(document),
                    tools=_tools_of(approval),
                    approver=approver,
                    model=m,
                    config=config,
                    options={"classification": True} if classification else None,
                )
            else:
                kw: dict[str, Any] = (
                    {"use_classification": True} if classification else {}
                )
                agent = cls(
                    _tools_of(approval),
                    config=config,
                    hitl=approver,
                    llm_interface=m,
                    **kw,
                )
            out.append((agent.run(runs._TASK), m))
    return out[0], out[1]


@contextmanager
def _nothing():
    yield


def _fields(result: Any) -> tuple[Any, ...]:
    return (
        result.answer,
        result.status,
        result.success,
        result.stop_reason,
        result.structured_output,
        result.trace.tools_used,
        result.trace.total_iterations,
    )


def _texts(model: runs.ScriptedModel) -> dict[str, Any]:
    return {"texts": [runs._request_text(call, req) for call, req in model.log]}


def _unexplained(handler: runs.ScriptedModel, graph: runs.ScriptedModel) -> set[str]:
    """The kinds of difference between the requests of two runs that are no named kind."""
    kinds: set[str] = set()
    for found in diff.explain_run(_texts(handler), _texts(graph)).values():
        kinds |= found
    return kinds - diff.KINDS


def _gap(handler: runs.ScriptedModel, graph: runs.ScriptedModel) -> frozenset[str]:
    """The request-level gap of two runs that no named kind explains: ``unexplained`` for a request that
    differs, ``requests`` when the two runs sent a different number of them (``frozenset()`` for none)."""
    try:
        found = diff.explain_run(_texts(handler), _texts(graph))
    except AssertionError:
        return frozenset({"requests"})
    return (
        frozenset({"unexplained"})
        if any("unexplained" in kinds for kinds in found.values())
        else frozenset()
    )


#: The cells of ``(document, approval, ending, max_iterations)`` whose handler-path result differs from the
#: graph's, a NAMED deviation (D-017, ``docs/executables.md``): the reflexion cap of the handler path is a
#: step ceiling that the ``await_approval`` state of the approval variant spends, so the handler stops after
#: fewer think turns than ``max_iterations``. ``ending`` is the name of the ``_SCRIPTS`` entry.
_RESULT_DEVIATIONS = {
    ("reflexion", True, "never_ends", 5),
    ("reflexion", True, "pass_at_2", 3),
}

_SCRIPTS = {
    "answered": {},
    "never_ends": _NEVER,
    "pass_at_2": {"terminate_at": None, "pass_at": 2},
}

#: The cells whose REQUESTS differ from the handler path beyond the named kinds of ``graph_differences``
#: while the result is equal (or, for the two cells above, differs by D-017): a value of one context key
#: that the final reply prompt shows (`should_terminate` of a react forced stop with approval,
#: `max_iterations_reached` of a reflexion forced pass) or a different number of requests (the graph
#: evaluates once more before a forced stop with approval, the D-017 cells). They
#: were found by this matrix; the golden rows of step 2 do not reach them. Pinned, not whitelisted.
_REQUEST_GAPS = {
    ("react", True, "never_ends", 3): "unexplained",
    ("react", True, "never_ends", 5): "unexplained",
    ("react", True, "pass_at_2", 3): "unexplained",
    ("react", True, "pass_at_2", 5): "unexplained",
    ("reflexion", False, "never_ends", 5): "unexplained",
    ("reflexion", True, "never_ends", 3): "requests",
    ("reflexion", True, "never_ends", 5): "requests",
    ("reflexion", True, "pass_at_2", 3): "requests",
}


class TestTheParityMatrix:
    """Answer, status, stop reason, structured output, tools used and iterations of ``ReactAgent`` and
    ``ReflexionAgent`` against the graph, over approval x structured output x classification x ending."""

    @pytest.mark.parametrize("ending", ["answered", "never_ends"])
    @pytest.mark.parametrize("answer", [runs.ScriptedModel, _JsonAnswer])
    @pytest.mark.parametrize("schema", [None, Out], ids=["plain", "structured"])
    @pytest.mark.parametrize("approval", [False, True], ids=["open", "approval"])
    @pytest.mark.parametrize(
        ("document", "classification"),
        [("react", False), ("react", True), ("reflexion", False)],
    )
    def test_the_graph_equals_the_handler_path(
        self, document, classification, approval, schema, answer, ending
    ):
        script = _SCRIPTS[ending]
        (handler, hm), (graph, gm) = _pair(
            document,
            approval=approval,
            schema=schema,
            classification=classification,
            model=lambda: answer("search", **script),
        )
        if (document, approval, ending, 5) in _RESULT_DEVIATIONS:
            assert _fields(graph) != _fields(
                handler
            )  # D-017, pinned in TestStopReasons
        else:
            assert _fields(graph) == _fields(handler)
        # what the model was sent: no kind of difference outside the named ones, and no gap beyond the
        # one the same cell has WITHOUT the variants of this step (`_REQUEST_GAPS`)
        base = _pair(
            document,
            approval=approval,
            classification=False,
            model=lambda: runs.ScriptedModel("search", **script),
        )
        baseline = _gap(base[0][1], base[1][1])
        want = _REQUEST_GAPS.get((document, approval, ending, 5))
        assert baseline == (frozenset({want}) if want else frozenset())
        if not baseline:
            assert _unexplained(hm, gm) == set()
            assert _gap(hm, gm) == frozenset()

    @pytest.mark.parametrize("cell", sorted(_REQUEST_GAPS))
    def test_the_request_gaps_found_by_the_matrix_are_exactly_the_pinned_cells(
        self, cell
    ):
        document, approval, ending, iterations = cell
        (_, hm), (_, gm) = _pair(
            document,
            approval=approval,
            model=lambda: runs.ScriptedModel("search", **_SCRIPTS[ending]),
            max_iterations=iterations,
        )
        assert _gap(hm, gm) == frozenset({_REQUEST_GAPS[cell]})

    def test_no_other_cell_of_the_grid_has_a_gap(self):
        grid = itertools.product(
            ["react", "reflexion"], [False, True], sorted(_SCRIPTS), [3, 5]
        )
        for document, approval, ending, iterations in grid:
            if (document, approval, ending, iterations) in _REQUEST_GAPS:
                continue
            (_, hm), (_, gm) = _pair(
                document,
                approval=approval,
                model=functools.partial(
                    runs.ScriptedModel, "search", **_SCRIPTS[ending]
                ),
                max_iterations=iterations,
            )
            assert _gap(hm, gm) == frozenset(), (document, approval, ending, iterations)

    @pytest.mark.parametrize("approval", [False, True], ids=["open", "approval"])
    @pytest.mark.parametrize("script", [{}, _NEVER], ids=["answered", "never_ends"])
    @pytest.mark.parametrize("intent", ["search", "none"])
    @pytest.mark.parametrize("max_iterations", [3, 5])
    def test_the_classification_variant_equals_the_handler_path_for_every_choice(
        self, approval, script, intent, max_iterations
    ):
        config = runs._config(max_iterations=max_iterations)
        results = []
        for graph in (False, True):
            m = runs.ScriptedModel("search", **script)
            approver = runs._hitl() if approval else None
            with _frozen_today(), _classifier(intent):
                if graph:
                    agent: Any = runs.graph_pattern_agent(
                        runs.graph_doc("react"),
                        tools=_tools_of(approval),
                        approver=approver,
                        model=m,
                        config=config,
                        options={"classification": True},
                    )
                else:
                    agent = A.ReactAgent(
                        _tools_of(approval),
                        config=config,
                        hitl=approver,
                        use_classification=True,
                        llm_interface=m,
                    )
                results.append((agent.run(runs._TASK), m))
        assert _fields(results[1][0]) == _fields(results[0][0])
        # the one gap of a react forced stop with approval is the baseline's (`_REQUEST_GAPS`)
        gap = _unexplained(results[0][1], results[1][1])
        pinned = approval and script == _NEVER and intent == "search"
        assert gap == ({"unexplained"} if pinned else set())

    def test_the_classification_classifier_down_falls_back_like_the_handler_path(self):
        # no classifier reply is scripted: the extraction fails soft and the bulk pass fills tool_name
        config = runs._config()
        results = []
        for graph_mode in (False, True):
            m = runs.ScriptedModel("search")
            with _frozen_today():
                if graph_mode:
                    agent: Any = runs.graph_pattern_agent(
                        runs.graph_doc("react"),
                        tools=runs._tools(),
                        approver=None,
                        model=m,
                        config=config,
                        options={"classification": True},
                    )
                else:
                    agent = A.ReactAgent(
                        runs._tools(),
                        config=config,
                        use_classification=True,
                        llm_interface=m,
                    )
                results.append(agent.run(runs._TASK))
        assert _fields(results[1]) == _fields(results[0])


class TestStructuredOutput:
    @pytest.mark.parametrize("document", ["react", "reflexion"])
    def test_a_json_answer_is_the_structured_output(self, document):
        (handler, _), (graph, _) = _pair(
            document, schema=Out, model=lambda: _JsonAnswer("search")
        )
        assert (
            graph.structured_output
            == handler.structured_output
            == Out(value="from-answer")
        )
        assert graph.success is True

    @pytest.mark.parametrize("document", ["react", "reflexion"])
    def test_a_plain_answer_has_no_structured_output_on_either_path(self, document):
        (handler, _), (graph, _) = _pair(document, schema=Out)
        assert graph.structured_output is None and handler.structured_output is None

    @pytest.mark.parametrize("document", ["react", "reflexion"])
    def test_the_final_reply_request_carries_the_response_format_as_on_the_handler_path(
        self, document
    ):
        (_, hm), (_, gm) = _pair(document, schema=Out)
        h = [r for c, r in hm.log if c == "generate_response"][-1]
        g = [r for c, r in gm.log if c == "generate_response"][-1]
        assert g["response_format"] == h["response_format"]
        assert g["response_format"]["json_schema"]["name"] == "Out"

    def test_without_the_variant_the_format_would_be_lost(self):
        # the engine applies the response format to a state with no outgoing transition only: the
        # document's own `conclude` has three edges, so the variant is what carries it
        agent = runs.graph_pattern_agent(
            runs.graph_doc("react"),
            tools=runs._tools(),
            approver=None,
            model=runs.ScriptedModel(),
            config=_config(Out),
        )
        plain = runs.graph_pattern_agent(
            runs.graph_doc("react"),
            tools=runs._tools(),
            approver=None,
            model=runs.ScriptedModel(),
            config=_config(None),
        )
        structured = agent._fsm_for_run("go", None)["states"]
        plain_states = plain._fsm_for_run("go", None)["states"]
        assert structured["conclude"]["transitions"] == []
        assert not {"done_ok", "done_forced", "done_stalled"} & set(structured)
        assert structured["conclude"]["required_context_keys"] == ["value"]
        assert plain_states["conclude"]["transitions"]
        assert {"done_ok", "done_forced", "done_stalled"} <= set(plain_states)
        assert plain_states["conclude"]["required_context_keys"] == []

    def test_the_handler_reflexion_names_no_schema_field_and_neither_does_the_graph(
        self,
    ):
        agent = runs.graph_pattern_agent(
            runs.graph_doc("reflexion"),
            tools=runs._tools(),
            approver=None,
            model=runs.ScriptedModel(),
            config=_config(Out),
        )
        conclude = agent._fsm_for_run("go", None)["states"]["conclude"]
        assert not conclude.get("required_context_keys")
        assert conclude["transitions"] == []

    @pytest.mark.parametrize("document", ["react", "reflexion"])
    def test_a_stream_is_the_same_json_chunk(self, document):
        chunks = []
        for graph in (False, True):
            m = _JsonAnswer("search")
            with _frozen_today():
                if graph:
                    agent: Any = runs.graph_pattern_agent(
                        runs.graph_doc(document),
                        tools=runs._tools(),
                        approver=None,
                        model=m,
                        config=_config(Out),
                    )
                else:
                    cls = A.ReactAgent if document == "react" else A.ReflexionAgent
                    agent = cls(runs._tools(), config=_config(Out), llm_interface=m)
                chunks.append(list(agent.run_stream(runs._TASK)))
        assert chunks[0] == chunks[1] == ['{"value": "from-answer"}']

    @pytest.mark.parametrize("name", ["react", "reflexion"])
    def test_the_variant_is_never_a_caller_option(self, name):
        with pytest.raises(AgentError, match=STRUCTURED_VARIANT):
            runs.graph_pattern_agent(
                runs.graph_doc(name),
                tools=runs._tools(),
                approver=None,
                model=runs.ScriptedModel(),
                options={STRUCTURED_VARIANT: True},
            )

    def test_a_forced_stop_with_a_schema_keeps_the_stop_reason_and_the_answer(self):
        (handler, _), (graph, _) = _pair(
            "react",
            schema=Out,
            model=lambda: _JsonAnswer("search", **_NEVER),
            max_iterations=3,
        )
        assert graph.stop_reason == handler.stop_reason == StopReason.MAX_ITERATIONS
        assert graph.structured_output == handler.structured_output

    def test_a_denied_run_with_a_schema_answers_like_the_handler_path(self):
        (handler, _), (graph, _) = _pair(
            "react",
            approval=True,
            schema=Out,
            model=lambda: _JsonAnswer("search"),
            hitl=runs._denying,
        )
        assert _fields(graph) == _fields(handler)


class TestTheClassificationVariant:
    def _states(self, classification: bool) -> dict[str, Any]:
        agent = runs.graph_pattern_agent(
            runs.graph_doc("react"),
            tools=runs._tools(many=True),
            approver=None,
            model=runs.ScriptedModel(),
            config=runs._config(),
            options={"classification": True} if classification else None,
        )
        return agent._fsm_for_run("go", None)["states"]

    def test_the_variant_replaces_the_typed_tool_name_by_a_classification(self):
        think = self._states(True)["think"]
        assert [f["field_name"] for f in think["field_extractions"]] == [
            "tool_input",
            "should_terminate",
        ]
        (entry,) = think["classification_extractions"]
        assert entry["field_name"] == "tool_name"
        assert [i["name"] for i in entry["intents"]] == ["search", "calc", "none"]
        assert entry["fallback_intent"] == "none"
        assert think["extraction_instructions"]  # the bulk pass of the variant

    def test_the_default_run_keeps_the_typed_field(self):
        think = self._states(False)["think"]
        assert "classification_extractions" not in think
        assert think["field_extractions"][0]["field_name"] == "tool_name"
        assert think["extraction_instructions"] == ""

    def test_the_trace_thought_is_the_extracted_reasoning_only_in_the_variant(self):
        for name in ("recorded_ok", "recorded_failed"):
            plain = self._states(False)[name]["set"]["agent_trace"]["merge"][1]["obj"]
            twin = self._states(True)[name]["set"]["agent_trace"]["merge"][1]["obj"]
            assert plain[3] == "" and twin[3] == {"var": ["reasoning", ""]}

    def test_the_reasoning_the_bulk_pass_extracts_is_the_thought_of_the_entry(self):
        class Thinking(runs.ScriptedModel):
            def extract_bulk_data(self, request: Any) -> Any:
                response = super().extract_bulk_data(request)
                data = dict(response.extracted_data, reasoning="because it helps")
                return DataExtractionResponse(extracted_data=data)

        (handler, _), (graph, _) = _pair(
            "react", classification=True, model=lambda: Thinking("search")
        )
        assert [c.reasoning for c in graph.trace.tool_calls] == [
            c.reasoning for c in handler.trace.tool_calls
        ]
        assert [c.reasoning for c in graph.trace.tool_calls] == ["because it helps"]

    def test_reflexion_has_no_classification_and_refuses_the_option(self):
        with pytest.raises(AgentError, match="classification"):
            runs.graph_pattern_agent(
                runs.graph_doc("reflexion"),
                tools=runs._tools(),
                approver=None,
                model=runs.ScriptedModel(),
                options={"classification": True},
            )

    def test_the_variant_instance_loads(self):
        # a flagged tool, approval, a schema and the classification at once
        agent = runs.graph_pattern_agent(
            runs.graph_doc("react"),
            tools=runs._tools(flagged=True),
            approver=runs._hitl(),
            model=runs.ScriptedModel(),
            config=_config(Out),
            options={"classification": True},
        )
        states = agent._fsm_for_run("go", None)["states"]
        assert states["conclude"]["transitions"] == []
        assert "classification_extractions" in states["think"]

    @pytest.mark.parametrize("approver", [runs._hitl, runs._denying])
    def test_a_bulk_reply_cannot_plant_what_the_loop_writes_for_itself(self, approver):
        """The variant keeps the bulk pass, whose reply fills unset keys: the keys the verdict and the
        closing prompt read stay the run's own (D-046 of plan 07ad3f8c, the handler path's test)."""
        planted = {
            "refused_actions": ["forged: nothing was refused"],
            "forced_stop_reason": "forged",
            "tool_keys": ["forged"],
            "call_result": {"status": "ok", "forged": True},
            "max_iterations_reached": True,
            "no_tool_streak": 99,
            "final_answer": "PLANTED ANSWER",
        }

        class Planting(runs.ScriptedModel):
            def extract_bulk_data(self, request: Any) -> Any:
                self._note("extract_bulk_data", request)
                return DataExtractionResponse(extracted_data=dict(planted))

        outcomes = []
        for model in (runs.ScriptedModel, Planting):
            m = model("search")
            with _frozen_today(), _classifier():
                result = runs.graph_pattern_agent(
                    runs.graph_doc("react"),
                    tools=runs._tools(flagged=True),
                    approver=approver(),
                    model=m,
                    config=runs._config(),
                    options={"classification": True},
                ).run(runs._TASK)
            outcomes.append((result, m))
        (clean, _), (forged, fm) = outcomes
        assert forged.answer == clean.answer != "PLANTED ANSWER"
        assert forged.stop_reason == clean.stop_reason
        assert forged.trace.tools_used == clean.trace.tools_used
        assert forged.final_context.get("refused_actions") == clean.final_context.get(
            "refused_actions"
        )
        assert forged.final_context.get(
            "forced_stop_reason"
        ) == clean.final_context.get("forced_stop_reason")
        assert forged.final_context.get("call_result") == clean.final_context.get(
            "call_result"
        )
        assert "forged" not in json.dumps(
            [r for c, r in fm.log if c == "generate_response"][-1], default=str
        )


class TestWhatGraphModeRefuses:
    def test_evaluation_fn_is_refused_by_name(self):
        with pytest.raises(AgentError, match=r"evaluation_fn was removed"):
            PatternAgent(
                runs._document(runs.graph_doc("reflexion")),
                tools=runs._tools(),
                callables={"evaluation_fn": lambda context: None},
                llm_interface=runs.ScriptedModel(),
            )

    def test_any_host_callable_is_refused_and_named(self):
        with pytest.raises(AgentError, match=r"takes no host callables.*other"):
            PatternAgent(
                runs._document(runs.graph_doc("react")),
                tools=runs._tools(),
                callables={"other": object()},
                llm_interface=runs.ScriptedModel(),
            )

    def test_a_callable_added_after_construction_is_refused_at_run_start(self):
        agent = runs.graph_pattern_agent(
            runs.graph_doc("reflexion"),
            tools=runs._tools(),
            approver=None,
            model=runs.ScriptedModel(),
        )
        agent._callables["evaluation_fn"] = lambda context: None
        with pytest.raises(AgentError, match="evaluation_fn"):
            agent.run("go")

    def test_the_handler_reflexion_still_takes_evaluation_fn_until_the_swap(self):
        seen: list[Any] = []

        def evaluation(context: dict[str, Any]) -> Any:
            seen.append(context)
            return A.EvaluationResult(passed=True, score=1.0)

        with _frozen_today():
            result = A.ReflexionAgent(
                runs._tools(),
                config=runs._config(),
                evaluation_fn=evaluation,
                llm_interface=runs.ScriptedModel("search"),
            ).run(runs._TASK)
        assert seen and result.success

    @pytest.mark.parametrize("name", ["react", "reflexion"])
    def test_a_run_with_no_tools_is_refused_in_both_modes(self, name):
        cls = A.ReactAgent if name == "react" else A.ReflexionAgent
        with pytest.raises(AgentError, match="empty tool registry") as handler:
            cls(ToolRegistry(), llm_interface=runs.ScriptedModel())
        with pytest.raises(AgentError, match="empty tool registry") as graph:
            runs.graph_pattern_agent(
                runs.graph_doc(name),
                tools=ToolRegistry(),
                approver=None,
                model=runs.ScriptedModel(),
            )
        assert str(handler.value) == str(graph.value)

    @pytest.mark.parametrize("name", ["react", "reflexion"])
    def test_no_shipped_react_or_reflexion_declares_a_without_tools_variant(self, name):
        from fsm_llm.agents.pattern_files import load_envelope

        assert "without_tools" not in load_envelope(name).body.variants
        document = json.loads(runs.graph_doc(name).read_text(encoding="utf-8"))
        assert "without_tools" not in document["body"]["variants"]


class TestStopReasons:
    """The stop reason of every ending of the two patterns, on the graph, against the handler path.

    Equal on every row but one (D-016): the table is the whole list, and the deviation is pinned."""

    #: ``row -> (stop_reason, status)`` of the 16 rows of ``GRAPH_ROWS``, which the handler path shares
    _TABLE: ClassVar[dict[str, tuple[str, str]]] = {
        "react": ("answered", "ok"),
        "react_approval": ("answered", "ok"),
        "react_denied": ("max_iterations", "aborted"),
        "react_stall": ("stalled", "failed"),
        "react_forced_stop": ("max_iterations", "aborted"),
        "react_unknown_tool": ("stalled", "failed"),
        "react_empty_input": ("answered", "ok"),
        "react_timed_out_tool": ("answered", "ok"),
        "reflexion": ("answered", "ok"),
        "reflexion_approval": ("answered", "ok"),
        "reflexion_denied": ("max_iterations", "aborted"),
        "reflexion_stall": ("stalled", "failed"),
        "reflexion_forced_stop": ("max_iterations", "aborted"),
        "reflexion_unknown_tool": ("stalled", "failed"),
        "reflexion_empty_input": ("answered", "ok"),
        "reflexion_timed_out_tool": ("answered", "ok"),
    }

    @pytest.mark.parametrize("name", sorted(runs.GRAPH_ROWS))
    def test_every_row_ends_as_the_table_says_on_both_paths(self, name):
        graph = runs.run_pattern_graph_case(name)["result"]
        case = runs.CASES()[name]
        with _frozen_today():
            handler = case.build(runs.make_model(case)).run(case.task)
        want_reason, want_status = self._TABLE[name]
        assert (graph.stop_reason.value, graph.status.value) == (
            want_reason,
            want_status,
        )
        assert (handler.stop_reason.value, handler.status.value) == (
            want_reason,
            want_status,
        )

    def test_the_table_covers_every_row(self):
        assert set(self._TABLE) == set(runs.GRAPH_ROWS)

    @pytest.mark.parametrize("document", ["react", "reflexion"])
    @pytest.mark.parametrize("tool", ["text", "bogus"])
    def test_the_named_deviation_an_unknown_tool_under_a_gating_policy(
        self, document, tool
    ):
        """D-016: the handler executor skips its stall counter while ``approval_required`` is set, and a
        policy that gates every call sets it for a name that is no tool, so the handler path spins to
        ``max_iterations`` and asks nobody. The graph never reaches a call state for such a name: it
        stalls. Neither asks the human."""
        outcome = {}
        for graph in (False, True):
            asks: list[Any] = []
            hitl = HumanInTheLoop(
                approval_policy=lambda call, context: True,
                approval_callback=functools.partial(_ask, asks),
            )
            m = runs.ScriptedModel(tool)
            with _frozen_today():
                if graph:
                    agent: Any = runs.graph_pattern_agent(
                        runs.graph_doc(document),
                        tools=runs._tools(flagged=True),
                        approver=hitl,
                        model=m,
                        config=runs._config(),
                    )
                else:
                    cls = A.ReactAgent if document == "react" else A.ReflexionAgent
                    agent = cls(
                        runs._tools(flagged=True),
                        config=runs._config(),
                        hitl=hitl,
                        llm_interface=m,
                    )
                result = agent.run(runs._TASK)
            outcome[graph] = (result.stop_reason, result.status.value, len(asks))
        assert outcome[False] == (StopReason.MAX_ITERATIONS, "aborted", 0)
        assert outcome[True] == (StopReason.STALLED, "failed", 0)

    def test_the_named_deviation_the_reflexion_cap_of_the_handler_path_spends_the_approval_state(
        self,
    ):
        """D-017: ``ReflexionAgent`` documents that its ``max_iterations`` is a step ceiling (``* 3``
        transitions), not a count of think turns; the approval variant adds ``await_approval`` to every
        cycle, so the handler path stops after fewer turns. The graph counts think turns, as
        ``AgentConfig.max_iterations`` says. Only the cells of ``_RESULT_DEVIATIONS`` differ."""
        (never_h, _), (never_g, _) = _pair(
            "reflexion",
            approval=True,
            model=lambda: runs.ScriptedModel("search", **_NEVER),
            max_iterations=5,
        )
        assert (
            never_h.stop_reason,
            never_h.status.value,
            never_h.trace.total_iterations,
        ) == (
            StopReason.MAX_ITERATIONS,
            "aborted",
            3,
        )
        assert (
            never_g.stop_reason,
            never_g.status.value,
            never_g.trace.total_iterations,
        ) == (
            StopReason.FORCED_PASS,
            "failed",
            4,
        )
        (pass_h, _), (pass_g, _) = _pair(
            "reflexion",
            approval=True,
            model=lambda: runs.ScriptedModel("search", **_SCRIPTS["pass_at_2"]),
            max_iterations=3,
        )
        assert (pass_h.stop_reason, pass_h.success) == (
            StopReason.MAX_ITERATIONS,
            False,
        )
        assert (pass_g.stop_reason, pass_g.success) == (StopReason.ANSWERED, True)
        assert pass_h.answer == pass_g.answer

    def test_without_approval_the_reflexion_cap_is_the_same_on_both_paths(self):
        for ending, iterations in itertools.product(_SCRIPTS, (3, 5)):
            (handler, _), (graph, _) = _pair(
                "reflexion",
                model=functools.partial(
                    runs.ScriptedModel, "search", **_SCRIPTS[ending]
                ),
                max_iterations=iterations,
            )
            assert _fields(graph) == _fields(handler), (ending, iterations)

    def test_the_same_unknown_tool_without_a_gating_policy_is_equal(self):
        (handler, _), (graph, _) = _pair(
            "react", model=lambda: runs.ScriptedModel("bogus")
        )
        assert _fields(graph) == _fields(handler)
        assert graph.stop_reason == StopReason.STALLED

    def test_a_cut_reply_is_truncated_on_both_paths_with_a_schema(self):
        class Cutting(_JsonAnswer):
            def generate_response(self, request: Any) -> Any:
                response = super().generate_response(request)
                return response.model_copy(update={"truncated": True})

            def generate_response_stream(self, request: Any) -> Any:
                yield from super().generate_response_stream(request)

        (handler, _), (graph, _) = _pair(
            "react", schema=Out, model=lambda: Cutting("search")
        )
        assert graph.stop_reason == handler.stop_reason == StopReason.TRUNCATED
        assert graph.success is handler.success is False
