"""``PatternAgent`` graph mode: a handler-free pattern run on the standard run (plan b6b24aef, step 3).

A pattern document whose ``body.handlers`` is empty and whose ``body.fsm`` is a template runs on
``BaseAgent._standard_run`` with ``API(tools=, approver=)``: no handler, no driver, the approval asked by
the engine once per visit of a flagged call. The documents are the shipped ``react.json`` and ``reflexion.json``
(plan b6b24aef step 5 swapped them in). The handler react and reflexion they replaced no longer run: what they
did is the recorded fixture ``tests/fixtures/executables/graph_mode_expected.json`` (``tests/handler_frozen.py``),
frozen from commit 63e19c04, and every "parity" test below compares a live graph run to that record.

Held here:

- Detection and construction: what is graph mode, what is not, the refusals that stay (a flagged tool
  nobody can approve, caller ``tools=``/``approver=`` keywords; structured output and the refusals of host
  callables are in ``test_graph_mode_variants.py``).
- Parity: on the 16 rows of ``GRAPH_ROWS`` the production path sends the requests of the graph golden
  (byte equal) and its ``AgentResult`` equals the recorded handler result on answer, status, success, stop reason,
  iterations and tool names; the named differences of ``AgentResult`` are the whole list (``_NAMED``).
- Approval: the approver is asked once per VISIT of a flagged call (a denial is asked again on the next
  visit, as on the handler path: 2 asks at ``max_iterations`` 3, 4 at 5) and the tool runs only after a yes;
  no caller context key can stand in for it.
- Budget: the graph step ceiling, a forced stop that is not a budget error, a runaway graph that is.
- ``initial_context``, ``run_stream``, step callbacks and the cancel token keep working.
- The secret test of D-001 and the trace mapping of D-006.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Callable
from typing import Any, ClassVar
from unittest import mock

import pytest

from fsm_llm.agents import (
    DebateAgent,
    EvaluatorOptimizerAgent,
    PromptChainAgent,
    ReactAgent,
    ReflexionAgent,
    REWOOAgent,
)
from fsm_llm.agents import pattern_graph as pg
from fsm_llm.agents.base.agent import BaseAgent
from fsm_llm.agents.base.outcome import TRACE_INPUT_OMITTED
from fsm_llm.agents.constants import Defaults, StopReason
from fsm_llm.agents.definitions import AgentConfig, ChainStep
from fsm_llm.agents.exceptions import BudgetExhaustedError
from fsm_llm.agents.pattern_agent import PatternAgent
from fsm_llm.agents.pattern_files import PATTERN_ORDER, load_envelope
from fsm_llm.core.definitions import AgentError
from fsm_llm.core.verify.executable import load_executable
from fsm_llm.engine.api.conversation import API
from fsm_llm.engine.context import RunCancelledError, RunContext
from fsm_llm.engine.executables.namespaces import (
    GENERATORS,
    namespace_resolver,
)
from fsm_llm.policy import HumanInTheLoop
from fsm_llm.tools import ToolRegistry
from tests import handler_frozen as hf
from tests import pattern_runs as runs
from tests.executables_corpus import GRAPH_REQUEST_BYTES_PATH
from tests.test_fsm_llm.kind_corpus import _frozen_today
from tests.test_fsm_llm_agents.test_graph_templates import _Shop

_GOLDEN = json.loads(GRAPH_REQUEST_BYTES_PATH.read_text(encoding="utf-8"))
_ROWS = tuple(runs.GRAPH_ROWS)
_NEVER = {"terminate_at": None, "pass_at": None}
_SECRET = "sk-live-0123456789abcdefSECRETVALUE"


def _handler_result(name: str) -> Any:
    """The recorded ``AgentResult`` of the handler-path row *name* (frozen from 63e19c04)."""
    return hf.Frozen(hf.cell("rows", name)["result"])


def _graph_run(name: str, **kw: Any) -> dict[str, Any]:
    return runs.run_pattern_graph_case(name, **kw)


def _agent(
    document: str = "react",
    *,
    tools: ToolRegistry | None = None,
    approver: HumanInTheLoop | None = None,
    model: runs.ScriptedModel | None = None,
    max_iterations: int = 5,
    **kw: Any,
) -> PatternAgent:
    return runs.graph_pattern_agent(
        runs.graph_doc(document),
        tools=runs._tools() if tools is None else tools,
        approver=approver,
        model=model or runs.ScriptedModel("search"),
        config=runs._config(max_iterations=max_iterations),
        **kw,
    )


def _counting_hitl(
    answer: bool = True, *, policy: bool = True
) -> tuple[Any, list[Any]]:
    """A ``HumanInTheLoop`` whose callback records every ask (and says *answer*)."""
    asks: list[Any] = []

    def callback(request: Any) -> bool:
        asks.append(request)
        return answer

    return (
        HumanInTheLoop(
            approval_policy=(lambda call, ctx: True) if policy else None,
            approval_callback=callback,
        ),
        asks,
    )


def _handler_denied_asks(document: str, max_iterations: int) -> int:
    """How many times the recorded HANDLER path of *document* asked the human about a denied call (it
    asked again on every think turn that picked the tool, and a denial was never remembered)."""
    asks = hf.cell("denied_asks", f"{document}/{max_iterations}")
    assert isinstance(asks, int)
    return asks


def _counting_tools(*, flagged: bool = False) -> tuple[ToolRegistry, list[Any]]:
    ran: list[Any] = []

    def search(params: Any) -> str:
        ran.append(params)
        return f"result{len(ran)}"

    registry = ToolRegistry()
    registry.register_function(
        search,
        name="search",
        description="Tool search",
        parameter_schema={"properties": {"x": {"type": "string"}}},
        requires_approval=flagged,
    )
    return registry, ran


#: the shipped patterns that run in graph mode: ``react``, ``reflexion``, the five presets over the graph
#: react and the converted patterns
GRAPH_PATTERNS = (
    "react",
    "reflexion",
    "code-review",
    "data-extraction",
    "summarize",
    "verified_react",
    "auto_memory",
    "maker_checker",
    "evaluator_optimizer",
    "prompt_chain",
    "debate",
    "rewoo",
    "plan_execute",
    "orchestrator",
    "native_fc",
)


class TestDetection:
    @pytest.mark.parametrize("name", ["react", "reflexion"])
    def test_a_handler_free_template_is_a_graph_pattern(self, name):
        envelope = runs._document(runs.graph_doc(name))
        assert pg.is_graph_pattern(envelope)
        assert envelope.body.handlers == []

    @pytest.mark.parametrize("name", PATTERN_ORDER)
    def test_exactly_the_converted_files_are_the_shipped_graph_patterns(self, name):
        # plan b6b24aef step 5 and the later conversions: the files of GRAPH_PATTERNS are graphs;
        # every other shipped file binds handlers or is no template
        assert pg.is_graph_pattern(load_envelope(name)) is (name in GRAPH_PATTERNS)

    def test_the_private_handler_base_is_no_graph_pattern(self):
        from fsm_llm.agents.pattern_files import PRIVATE_BASES

        assert PRIVATE_BASES == ("react_base",)
        assert not pg.is_graph_pattern(load_envelope("react_base"))

    def test_a_handler_free_document_that_is_no_template_is_not_graph_mode(self):
        from fsm_llm.core.definitions.executable import parse_executable

        document = json.loads(runs.graph_doc("react").read_text(encoding="utf-8"))
        assert pg.is_graph_pattern(parse_executable(document))
        del document["body"]["fsm"]["template"]
        assert not pg.is_graph_pattern(parse_executable(document))

    def test_a_graph_agent_registers_no_handler_of_the_pattern(self):
        seen: list[API] = []
        original = BaseAgent._prepare_run_api

        def spy(self: Any, *args: Any, **kw: Any) -> Any:
            api = original(self, *args, **kw)
            seen.append(api)
            return api

        with mock.patch.object(BaseAgent, "_prepare_run_api", spy):
            _graph_run("react")
        names = [h.name for h in seen[0].handler_system.handlers]
        # the lifecycle handlers every agent run registers, and nothing the pattern file binds
        assert names == ["AgentError", "AgentContextCompactor"]

    def test_the_api_of_a_graph_run_gets_the_tools_and_the_approver(self):
        seen: list[API] = []
        original = BaseAgent._prepare_run_api

        def spy(self: Any, *args: Any, **kw: Any) -> Any:
            api = original(self, *args, **kw)
            seen.append(api)
            return api

        hitl, _ = _counting_hitl()
        registry = runs._tools(flagged=True)
        with mock.patch.object(BaseAgent, "_prepare_run_api", spy):
            _agent(tools=registry, approver=hitl).run("go")
        assert seen[0]._tools._registry is registry  # a view that shortens results
        assert seen[0]._approver is hitl

    def test_no_hitl_means_no_approver_on_the_api(self):
        seen: list[API] = []
        original = BaseAgent._prepare_run_api

        def spy(self: Any, *args: Any, **kw: Any) -> Any:
            api = original(self, *args, **kw)
            seen.append(api)
            return api

        with mock.patch.object(BaseAgent, "_prepare_run_api", spy):
            _agent().run("go")
        assert seen[0]._approver is None

    def test_the_handler_path_still_refuses_a_hitl_with_no_gate(self):
        # the relaxed rule is for graph mode only: a handler pattern with no gate binding refuses hitl=
        with pytest.raises(AgentError, match=r"binds no agents\.approval_gate"):
            PatternAgent(
                load_envelope("rewoo"), tools=runs._tools(), hitl=HumanInTheLoop()
            )

    def test_a_graph_pattern_takes_a_hitl_without_a_gate_binding(self):
        hitl, _ = _counting_hitl()
        assert _agent(tools=runs._tools(flagged=True), approver=hitl) is not None


class TestConstructionRefusals:
    def test_a_flagged_tool_nobody_can_approve_is_refused_at_construction(self):
        with pytest.raises(AgentError, match="nobody can approve"):
            _agent(tools=runs._tools(flagged=True))

    def test_a_hitl_with_neither_callback_nor_policy_is_refused_for_a_flagged_tool(
        self,
    ):
        with pytest.raises(AgentError, match="nobody can approve"):
            _agent(tools=runs._tools(flagged=True), approver=HumanInTheLoop())

    def test_a_flagged_tool_added_after_construction_is_refused_at_run_start(self):
        registry = runs._tools()
        agent = _agent(tools=registry)
        registry.register_function(
            lambda params: "x",
            name="late",
            description="late",
            parameter_schema={"properties": {"x": {"type": "string"}}},
            requires_approval=True,
        )
        with pytest.raises(AgentError, match="nobody can approve"):
            agent.run("go")
        with pytest.raises(AgentError, match="nobody can approve"):
            list(agent.run_stream("go"))

    def test_no_tools_and_an_empty_registry_are_refused(self):
        document = runs.graph_doc("react")
        with pytest.raises(AgentError, match="requires tools"):
            runs.graph_pattern_agent(
                document, tools=None, approver=None, model=runs.ScriptedModel()
            )
        with pytest.raises(AgentError, match="empty tool registry"):
            runs.graph_pattern_agent(
                document,
                tools=ToolRegistry(),
                approver=None,
                model=runs.ScriptedModel(),
            )

    @pytest.mark.parametrize("keyword", ["tools", "approver"])
    def test_a_caller_keyword_that_the_agent_sets_itself_is_refused(self, keyword):
        # `tools=` is the agent's argument, so only the API keyword route can collide; a swapped
        # approver riding in the API keywords would beat or be beaten by the agent's own
        agent = _agent()
        agent._api_kwargs[keyword] = object()
        with pytest.raises(AgentError, match=r"sets .* itself"):
            agent.run("go")

    def test_the_approval_variant_is_never_an_option(self):
        with pytest.raises(AgentError, match="approval"):
            _agent(options={"approval": True})

    def test_the_tools_option_is_filled_by_the_agent_not_given(self):
        with pytest.raises(AgentError, match="filled by the agent"):
            runs.graph_pattern_agent(
                runs.graph_doc("react"),
                tools=runs._tools(),
                approver=None,
                model=runs.ScriptedModel(),
                options={"tools": []},
            )


class TestParityWithTheHandlerPath:
    @pytest.mark.parametrize("name", _ROWS)
    def test_the_requests_are_the_bytes_of_the_graph_golden(self, name):
        run = _graph_run(name)
        assert run["requests"] == _GOLDEN[name]["requests"], name
        assert run["outcome"]["answer"] == _GOLDEN[name]["outcome"]["answer"]
        assert run["outcome"]["stop_reason"] == _GOLDEN[name]["outcome"]["stop_reason"]

    @pytest.mark.parametrize("name", _ROWS)
    def test_the_agent_result_equals_the_handler_path_on_every_whitelisted_field(
        self, name
    ):
        handler, graph = _handler_result(name), _graph_run(name)["result"]
        assert graph.answer == handler.answer
        assert graph.status == handler.status
        assert graph.success == handler.success
        assert graph.stop_reason == handler.stop_reason
        assert graph.trace.total_iterations == handler.trace.total_iterations
        assert [c.tool_name for c in graph.trace.tool_calls] == [
            c.tool_name for c in handler.trace.tool_calls
        ]
        assert [c.reasoning for c in graph.trace.tool_calls] == [
            c.reasoning for c in handler.trace.tool_calls
        ]
        assert graph.structured_output == handler.structured_output

    # the matrix beyond the 16 rows: every ending the two patterns have, in both modes
    @pytest.mark.parametrize("document", ["react", "reflexion"])
    @pytest.mark.parametrize("max_iterations", [3, 10])
    @pytest.mark.parametrize("tool", ["search", "none"])
    @pytest.mark.parametrize("script", [_NEVER, {"terminate_at": None, "pass_at": 2}])
    def test_every_ending_of_both_patterns_matches_the_recorded_handler_path(
        self, document, max_iterations, tool, script
    ):
        key = json.dumps([document, max_iterations, tool, script], sort_keys=True)
        expected = hf.cell("endings", key)
        with _frozen_today():
            graph = _agent(
                document,
                tools=runs._tools(many=True),
                model=runs.ScriptedModel(tool, **script),
                max_iterations=max_iterations,
            ).run(runs._TASK)
        assert [
            graph.answer,
            str(graph.stop_reason.value),
            graph.success,
            graph.trace.total_iterations,
            len(graph.trace.tool_calls),
        ] == expected

    def test_the_stop_reasons_the_patterns_can_end_with_are_all_reached(self):
        reasons = set()
        for document, tool, script, iterations in (
            ("react", "search", {}, 5),
            ("react", "search", _NEVER, 3),
            ("react", "none", _NEVER, 10),
            ("reflexion", "search", _NEVER, 10),
        ):
            result = _agent(
                document,
                tools=runs._tools(many=True),
                model=runs.ScriptedModel(tool, **script),
                max_iterations=iterations,
            ).run(runs._TASK)
            reasons.add(result.stop_reason)
        assert reasons == {
            StopReason.ANSWERED,
            StopReason.MAX_ITERATIONS,
            StopReason.STALLED,
            StopReason.FORCED_PASS,
        }

    def test_a_reply_cut_off_at_max_tokens_is_the_truncated_stop(self):
        class Cutting(runs.ScriptedModel):
            def generate_response(self, request: Any) -> Any:
                response = super().generate_response(request)
                return response.model_copy(update={"truncated": True})

        result = _agent(model=Cutting("search")).run(runs._TASK)
        assert result.stop_reason == StopReason.TRUNCATED
        assert result.success is False

    def test_a_cut_in_an_earlier_turn_does_not_truncate_the_answer(self):
        """The last SPEAKING turn is judged, as on the handler path: never an earlier think turn."""

        class CutOnce(runs.ScriptedModel):
            cut = False

            def extract_field(self, request: Any) -> Any:
                response = super().extract_field(request)
                if request.field_name == "tool_name" and not self.cut:
                    self.cut = True
                    return response.model_copy(
                        update={"value": None, "truncated": True}
                    )
                return response

        result = _agent(model=CutOnce("search")).run(runs._TASK)
        assert result.stop_reason == StopReason.ANSWERED and result.success is True

    def test_a_cut_of_a_think_field_in_the_answer_turn_truncates_like_the_handler_path(
        self,
    ):
        class CutAtTheEnd(runs.ScriptedModel):
            def extract_field(self, request: Any) -> Any:
                response = super().extract_field(request)
                if (
                    request.field_name == "should_terminate"
                    and self.counts["should_terminate"] >= 2
                ):
                    return response.model_copy(update={"truncated": True})
                return response

        result = _agent(model=CutAtTheEnd("search")).run(runs._TASK)
        assert result.stop_reason == StopReason.TRUNCATED

    def test_a_forged_carried_cut_record_is_dropped_with_the_other_run_keys(self):
        result = _agent().run(runs._TASK, {"_answer_cut_off": {"reply": True}})
        assert result.stop_reason == StopReason.ANSWERED

    # The named differences of AgentResult.final_context, the whole list: each is pinned below and
    # written in docs/executables.md. Nothing else in the final context may differ.
    _NAMED = frozenset({"call_result", "refused_actions", "episodic_memory"})

    @pytest.mark.parametrize("name", _ROWS)
    def test_the_final_context_differs_in_the_named_keys_only(self, name):
        handler, graph = _handler_result(name), _graph_run(name)["result"]
        h, g = handler.final_context, graph.final_context
        differing = {
            k
            for k in set(h) | set(g)
            if h.get(k) != g.get(k) and k not in ("agent_trace", "observations")
        }
        assert differing <= self._NAMED, differing

    def test_call_result_is_the_one_key_the_graph_adds(self):
        graph = _graph_run("react")["result"]
        record = graph.final_context["call_result"]
        assert record["status"] == "ok" and record["target"] == "search"
        assert "call_result" not in _handler_result("react").final_context

    @pytest.mark.parametrize("name", ["react_denied", "reflexion_denied"])
    def test_a_refusal_record_names_the_keys_of_the_call_not_its_values(self, name):
        handler, graph = _handler_result(name), _graph_run(name)["result"]
        assert graph.final_context["refused_actions"] == [
            "search(['x']): was refused by the human approver and was not performed."
        ]
        assert handler.final_context["refused_actions"] == [
            "search({'x': '1'}): was refused by the human approver and was not performed."
        ]

    def test_a_graph_trace_entry_shows_each_input_key_with_a_fixed_mark(self):
        calls = _graph_run("react")["result"].trace.tool_calls
        assert [c.parameters for c in calls] == [{"x": TRACE_INPUT_OMITTED}]
        raw = _graph_run("react")["result"].final_context["agent_trace"][0]
        assert raw["tool_input_keys"] == ["x"] and "tool_input" not in raw

    def test_the_handler_trace_still_carries_its_parameters(self):
        assert _handler_result("react").trace.tool_calls[0].parameters == {"x": "1"}


class TestMultiParameterTools:
    def test_a_registry_of_four_shapes_runs_through_the_agent(self):
        shop = _Shop()
        model = runs.ScriptedModel("report", tool_input={"title": "T", "body": "B"})
        result = _agent(tools=shop.tools, model=model, approver=shop.approver()).run(
            "report it"
        )
        assert shop.calls == [("report", {"title": "T", "body": "B", "level": "info"})]
        assert result.stop_reason == StopReason.ANSWERED
        assert [c.parameters for c in result.trace.tool_calls] == [
            {
                "title": TRACE_INPUT_OMITTED,
                "body": TRACE_INPUT_OMITTED,
                "level": TRACE_INPUT_OMITTED,
            }
        ]

    def test_a_callback_only_hitl_gates_the_flagged_tool_and_leaves_the_others(self):
        shop = _Shop()
        model = runs.ScriptedModel("lookup", tool_input={"query": "q"})
        result = _agent(tools=shop.tools, model=model, approver=shop.approver()).run(
            "look it up"
        )
        assert shop.asks == [] and shop.calls == [("lookup", {"query": "q"})]
        assert result.stop_reason == StopReason.ANSWERED

    def test_the_flagged_multi_parameter_call_is_asked_once_then_runs(self):
        shop = _Shop()
        model = runs.ScriptedModel("convert", tool_input={"amount": 5, "unit": "kg"})
        _agent(tools=shop.tools, model=model, approver=shop.approver()).run("convert")
        assert len(shop.asks) == 1
        assert shop.calls == [("convert", {"amount": 5, "unit": "kg"})]


class TestApprovalIsAskedOnce:
    @pytest.mark.parametrize("document", ["react", "reflexion"])
    def test_an_approved_flagged_call_is_asked_once_and_runs_once(self, document):
        registry, ran = _counting_tools(flagged=True)
        hitl, asks = _counting_hitl(True)
        result = _agent(document, tools=registry, approver=hitl).run(runs._TASK)
        assert len(asks) == 1, "the human is asked exactly once per flagged call"
        assert len(ran) == 1
        assert result.stop_reason == StopReason.ANSWERED

    @pytest.mark.parametrize("max_iterations", [3, 5])
    @pytest.mark.parametrize("document", ["react", "reflexion"])
    def test_a_denied_flagged_call_is_asked_on_every_visit_and_never_runs(
        self, document, max_iterations
    ):
        """Plan b6b24aef D-011: a call state entered again applies the call again, so a denial is
        asked about on each think turn that picks the tool, exactly as on the handler path."""
        registry, ran = _counting_tools(flagged=True)
        hitl, asks = _counting_hitl(False)
        result = _agent(
            document, tools=registry, approver=hitl, max_iterations=max_iterations
        ).run(runs._TASK)
        assert len(asks) == _handler_denied_asks(document, max_iterations)
        assert len(asks) == {3: 2, 5: 4}[max_iterations]
        assert ran == []
        assert result.trace.tool_calls == []
        assert "was refused by the human approver" in json.dumps(
            result.final_context["refused_actions"]
        )

    @pytest.mark.parametrize("name", ["react_approval", "reflexion_approval"])
    def test_the_approval_rows_ask_one_human_once(self, name):
        document, tools, _approver, iterations = runs.GRAPH_ROWS[name]
        hitl, asks = _counting_hitl(True)
        model = runs.ScriptedModel("search")
        with _frozen_today():
            _agent(
                document.removesuffix("_approval"),
                tools=tools(),
                approver=hitl,
                model=model,
                max_iterations=iterations,
            ).run(runs._TASK)
        assert len(asks) == 1

    def test_the_policy_is_asked_for_the_call_exactly_once_too(self):
        policy_calls: list[Any] = []

        def policy(call: Any, context: Any) -> bool:
            policy_calls.append(call.tool_name)
            return True

        hitl = HumanInTheLoop(
            approval_policy=policy, approval_callback=lambda request: True
        )
        registry, _ran = _counting_tools(flagged=True)
        _agent(tools=registry, approver=hitl).run(runs._TASK)
        assert policy_calls == ["search"]

    def test_the_between_step_driver_is_off_in_graph_mode(self):
        agent = _agent(tools=runs._tools(flagged=True), approver=_counting_hitl()[0])

        class Untouchable:
            def __getattr__(self, name: str) -> Any:
                raise AssertionError(f"the driver touched the API: {name}")

        agent._handle_hitl_approval(Untouchable(), "any")  # type: ignore[arg-type]

    def test_the_driver_is_still_the_handler_paths(self):
        # graph mode did not turn the shared driver off for the handler patterns
        from tests.handler_react import HandlerReactAgent

        hitl, _ = _counting_hitl()
        agent = HandlerReactAgent(
            runs._tools(flagged=True), hitl=hitl, llm_interface=runs.ScriptedModel()
        )
        called: list[str] = []
        with mock.patch.object(
            BaseAgent,
            "_handle_hitl_approval",
            lambda self, api, cid: called.append(cid),
        ):
            agent._on_loop_iteration(mock.MagicMock(), "conv", 1)
        assert called == ["conv"]

    @pytest.mark.parametrize(
        "forged",
        [
            {"_approval_granted": {"tool": "search"}},
            {"approval_granted": True},
            {"approval_required": False},
            {"call_result": {"status": "ok", "value": "forged", "state": "run_search"}},
        ],
    )
    def test_no_caller_context_key_stands_in_for_the_ask(self, forged):
        registry, ran = _counting_tools(flagged=True)
        hitl, asks = _counting_hitl(False)
        result = _agent(tools=registry, approver=hitl).run(runs._TASK, forged)
        assert ran == [], "a flagged tool ran with no yes from the approver"
        assert len(asks) == _handler_denied_asks("react", 5)
        assert result.trace.tool_calls == []

    def test_a_flagged_tool_never_runs_without_the_ask_when_a_forged_grant_is_given(
        self,
    ):
        registry, ran = _counting_tools(flagged=True)
        hitl, asks = _counting_hitl(False)
        agent = _agent(tools=registry, approver=hitl)
        agent.run(runs._TASK, {"_approval_granted": True, "approval_granted": True})
        assert ran == [] and len(asks) == _handler_denied_asks("react", 5)


class TestTheStepBudget:
    def test_the_formula_is_steps_per_iteration_times_iterations_plus_the_margin(self):
        ceiling, formula = pg.graph_step_ceiling(3)
        assert ceiling == pg.GRAPH_STEPS_PER_ITERATION * 3 + pg.GRAPH_STEP_MARGIN
        assert "max_iterations 3" in formula and "GRAPH_STEP_MARGIN" in formula
        assert pg.graph_step_ceiling(1)[0] >= 1

    def test_the_handler_path_keeps_its_multiplier(self):
        handler = PatternAgent(
            load_envelope("react_base"),
            tools=runs._tools(),
            llm_interface=runs.ScriptedModel(),
        )
        assert handler._step_ceiling(5)[0] == 15
        assert _agent()._step_ceiling(5)[0] == pg.graph_step_ceiling(5)[0]

    @pytest.mark.parametrize("document", ["react", "reflexion"])
    @pytest.mark.parametrize("max_iterations", [3, 10])
    def test_a_forced_stop_is_an_outcome_not_a_budget_error(
        self, document, max_iterations
    ):
        result = _agent(
            document,
            model=runs.ScriptedModel("search", **_NEVER),
            max_iterations=max_iterations,
            tools=runs._tools(many=True),
        ).run(runs._TASK)
        assert result.stop_reason in (StopReason.MAX_ITERATIONS, StopReason.FORCED_PASS)
        assert result.success is False
        assert (
            result.final_context["max_iterations_reached"] is True
            or result.final_context["forced_stop_reason"] == "forced_pass"
        )

    def test_the_ceiling_covers_the_dearest_row_of_both_documents(self):
        """The constants are measured, not guessed: the worst run of each document stays under them."""
        used: list[int] = []
        original = API.arun_until_terminal

        async def spy(self: API, *args: Any, **kw: Any) -> Any:
            steps = await original(self, *args, **kw)
            used.append(len(steps))
            return steps

        worst = 0
        with mock.patch.object(API, "arun_until_terminal", spy):
            for document in ("react", "reflexion"):
                for iterations in (1, 2, 3, 5, 8, 12):
                    for reflections in (1, 3, 8):
                        for tool in ("search", "none"):
                            for script in (
                                _NEVER,
                                {"terminate_at": None, "pass_at": 2},
                            ):
                                used.clear()
                                with mock.patch.object(
                                    Defaults, "MAX_REFLECTIONS", reflections
                                ):
                                    _agent(
                                        document,
                                        tools=runs._tools(many=True),
                                        model=runs.ScriptedModel(tool, **script),
                                        max_iterations=iterations,
                                    ).run(runs._TASK)
                                ceiling = pg.graph_step_ceiling(iterations)[0]
                                assert used[-1] <= ceiling, (
                                    document,
                                    iterations,
                                    reflections,
                                    tool,
                                    used[-1],
                                    ceiling,
                                )
                                worst = max(worst, used[-1] / ceiling)
        assert worst < 1.0

    def test_a_denied_call_stays_under_the_ceiling(self):
        registry, _ = _counting_tools(flagged=True)
        hitl, _asks = _counting_hitl(False)
        _agent(tools=registry, approver=hitl, max_iterations=3).run(runs._TASK)

    def test_a_genuinely_runaway_graph_is_still_stopped_by_the_budget(self):
        agent = _runaway_agent(max_iterations=2)
        with pytest.raises(BudgetExhaustedError) as stopped:
            agent.run("never ends")
        assert "GRAPH_STEPS_PER_ITERATION" in str(stopped.value)
        assert str(pg.graph_step_ceiling(2)[0]) in str(stopped.value)

    def test_a_runaway_graph_is_stopped_in_a_stream_too(self):
        agent = _runaway_agent(max_iterations=2)
        with pytest.raises(BudgetExhaustedError):
            list(agent.run_stream("never ends"))


def _runaway_agent(max_iterations: int) -> PatternAgent:
    """A handler-free template whose loop never reaches the terminal state."""
    state = {
        "id": "loop",
        "description": "Loop forever",
        "purpose": "Never end",
        "response_instructions": "",
        "transitions": [
            {"target_state": "loop", "description": "again", "priority": 100},
            {
                "target_state": "done",
                "description": "never",
                "priority": 10,
                "conditions": [
                    {
                        "description": "never",
                        "logic": {"==": [{"var": "task"}, "__never__"]},
                    }
                ],
            },
        ],
    }
    document = {
        "schema": "fsm-llm/executable",
        "kind": "pattern",
        "id": "runaway_graph",
        "name": "runaway_graph",
        "description": "A graph that never stops",
        "contract": {"inputs": ["task"], "outputs": []},
        "requires": {"tools": "none"},
        "capabilities": [],
        "lifecycle": "draft",
        "variables": [],
        "body": {
            "handlers": [],
            "options_schema": {
                "type": "object",
                "properties": {"max_iterations": {"type": "integer", "minimum": 1}},
            },
            "options": {"max_iterations": 5},
            "fsm": {
                "template": {"id": "runaway_graph"},
                "name": "runaway_graph",
                "description": "never stops",
                "initial_state": "loop",
                "persona": "none",
                "version": "5.0",
                "states": {
                    "loop": state,
                    "done": {
                        "id": "done",
                        "description": "end",
                        "purpose": "end",
                        "response_instructions": "",
                        "transitions": [],
                    },
                },
            },
        },
    }
    envelope, report = load_executable(
        document, resolver=namespace_resolver(), generators=GENERATORS.get
    )
    assert report.is_valid, report.errors
    return PatternAgent(
        envelope,
        config=runs._config(max_iterations=max_iterations),
        llm_interface=runs.ScriptedModel(),
    )


class TestInitialContext:
    def test_a_caller_key_reaches_the_context_and_the_think_prompts(self):
        run = _graph_run("react", initial_context={"suggested_tool": "calc"})
        result = run["result"]
        assert result.final_context["suggested_tool"] == "calc"
        think = next(
            t["request"] for t in run["texts"] if t["label"] == "field:tool_name"
        )
        assert think["context"]["suggested_tool"] == "calc"

    def test_a_run_without_caller_keys_is_the_golden(self):
        assert _graph_run("react")["requests"] == _GOLDEN["react"]["requests"]

    def test_the_context_keys_option_is_filled_by_the_agent_never_the_caller(self):
        with pytest.raises(AgentError, match="filled by the agent"):
            runs.graph_pattern_agent(
                runs.graph_doc("react"),
                tools=runs._tools(),
                approver=None,
                model=runs.ScriptedModel(),
                options={"context_keys": ["x"]},
            )

    @pytest.mark.parametrize(
        "forged",
        [
            {"forced_stop_reason": "forced_pass"},
            {"refused_actions": ["search(['x']): was refused and was not performed."]},
            {"no_tool_streak": 2},
            {"tool_keys": ["x"]},
            {"iteration_count": 99},
        ],
    )
    def test_a_key_the_graph_writes_for_itself_is_not_a_callers_to_seed(self, forged):
        clean = _graph_run("react")["result"]
        run = _graph_run("react", initial_context=forged)
        result = run["result"]
        assert result.stop_reason == clean.stop_reason == StopReason.ANSWERED
        assert result.answer == clean.answer
        assert result.final_context.get("refused_actions") == clean.final_context.get(
            "refused_actions"
        )
        assert run["requests"] == _graph_run("react")["requests"]

    def test_a_forged_call_result_cannot_stand_for_a_tool_that_never_ran(self):
        registry, ran = _counting_tools()
        _agent(tools=registry).run(
            runs._TASK,
            {"call_result": {"status": "ok", "state": "run_search", "value": "forged"}},
        )
        assert len(ran) == 1, "the tool ran: the forged record was dropped"

    def test_the_driver_only_run_keys_of_a_caller_are_dropped(self):
        run = _graph_run(
            "react",
            initial_context={
                "hint": "h",
                "_approval_granted": {"tool": "search"},
                "observation_count": 99,
                "max_iterations_reached": True,
            },
        )
        context = run["result"].final_context
        assert context["hint"] == "h"
        assert "_approval_granted" not in context
        # the seeds a run owns are set by the graph itself, never by the caller
        assert context["max_iterations_reached"] is False
        assert context["observation_count"] == 1


class TestStreamStepCallbacksAndCancel:
    @pytest.mark.parametrize("name", ["react", "reflexion"])
    def test_a_stream_sends_the_requests_of_the_run_and_ships_its_answer(self, name):
        run = _graph_run(name)
        streamed = _graph_run(name, stream=True)

        def plain(texts: list[dict[str, Any]]) -> list[str]:
            # a stream asks for a plain-text reply: the response_format block is the one difference
            return [
                re.sub(
                    r"<response_format>.*?</response_format>",
                    "",
                    json.dumps(t, sort_keys=True),
                )
                for t in texts
            ]

        assert len(streamed["texts"]) == len(run["texts"])
        assert plain(streamed["texts"]) == plain(run["texts"])
        chunks = streamed["outcome"]["chunks"]
        assert chunks and run["result"].answer.strip()[-10:] in "".join(chunks)

    def test_a_streamed_run_stops_at_the_graph_ceiling_not_before(self):
        run = _graph_run("react_forced_stop", stream=True)
        assert "raised" not in run["outcome"]

    def test_the_step_callback_runs_before_every_step(self):
        steps: list[int] = []

        class Counting(PatternAgent):
            def _on_loop_iteration(
                self, api: Any, conversation_id: str, iteration: int
            ) -> None:
                steps.append(iteration)
                super()._on_loop_iteration(api, conversation_id, iteration)

        envelope = runs._document(runs.graph_doc("react"))
        agent = Counting(
            envelope,
            tools=runs._tools(),
            config=runs._config(),
            llm_interface=runs.ScriptedModel("search"),
        )
        agent.run(runs._TASK)
        assert steps and steps == list(range(1, len(steps) + 1))
        assert len(steps) == 9  # the engine steps of one answered tool run

    def test_a_cancel_token_set_before_the_run_starts_nothing(self):
        context = RunContext(llm_interface=runs.ScriptedModel("search"))
        context.cancel.cancel()
        agent = PatternAgent(
            runs._document(runs.graph_doc("react")),
            tools=runs._tools(),
            config=runs._config(),
            context=context,
        )
        with pytest.raises(RunCancelledError):
            agent.run(runs._TASK)

    def test_a_cancel_during_the_run_stops_it_at_the_next_step(self):
        context = RunContext(llm_interface=runs.ScriptedModel("search", **_NEVER))
        ran: list[int] = []

        def search(params: Any) -> str:
            ran.append(1)
            context.cancel.cancel()
            return "result"

        registry = ToolRegistry()
        registry.register_function(
            search,
            name="search",
            description="s",
            parameter_schema={"properties": {"x": {"type": "string"}}},
        )
        agent = PatternAgent(
            runs._document(runs.graph_doc("react")),
            tools=registry,
            config=runs._config(max_iterations=10),
            context=context,
        )
        with pytest.raises(RunCancelledError):
            agent.run(runs._TASK)
        assert ran == [1], "the tool of the cancelled step ran once and no more"

    def test_the_async_name_runs_the_same_graph(self):
        result = asyncio.run(_agent().arun(runs._TASK))
        assert result.stop_reason == StopReason.ANSWERED


class TestNoSecretGrowsOnTheGraphPath:
    """D-001: a secret-looking tool input appears in no more requests than on the handler path."""

    @staticmethod
    def _count(model: runs.ScriptedModel) -> int:
        return sum(_SECRET in json.dumps(request) for _call, request in model.log)

    @pytest.mark.parametrize("name", _ROWS)
    def test_a_row_sends_the_secret_in_no_more_requests_than_the_handler_path(
        self, name
    ):
        case = runs.graph_script(name)
        script = {**case.script, "tool_input": {"x": "1", "api_key": _SECRET}}
        document, tools, approver, iterations = runs.GRAPH_ROWS[name]
        graph_model = runs.ScriptedModel(case.tool, **script)
        with _frozen_today():
            _agent(
                document.removesuffix("_approval"),
                tools=tools(),
                approver=approver(),
                model=graph_model,
                max_iterations=iterations,
            ).run(case.task)
        recorded = hf.cell("rows", name)["secret_requests"]
        assert self._count(graph_model) <= recorded, name

    @pytest.mark.parametrize("document", ["react", "reflexion"])
    def test_the_secret_is_in_no_trace_observation_refusal_or_answer(self, document):
        model = runs.ScriptedModel(
            "search", tool_input={"x": "1", "api_key": _SECRET}, **_NEVER
        )
        hitl, _asks = _counting_hitl(False)
        denied = _agent(
            document, tools=runs._tools(flagged=True), approver=hitl, model=model
        ).run(runs._TASK)
        model2 = runs.ScriptedModel("search", tool_input={"x": "1", "api_key": _SECRET})
        ran = _agent(document, model=model2).run(runs._TASK)
        for result in (denied, ran):
            assert _SECRET not in result.answer
            assert _SECRET not in json.dumps(
                [
                    (c.tool_name, c.parameters, c.reasoning)
                    for c in result.trace.tool_calls
                ]
            )
            for key in (
                "observations",
                "agent_trace",
                "refused_actions",
                "agent_feedback",
                "call_result",
            ):
                assert _SECRET not in json.dumps(
                    result.final_context.get(key), default=str
                ), key

    def test_where_the_secret_shows_in_the_result_is_where_the_handler_path_shows_it(
        self,
    ):
        script = {"tool_input": {"x": "1", "api_key": _SECRET}}
        case = runs.graph_script("react")
        with _frozen_today():
            graph = _agent(
                model=runs.ScriptedModel("search", **script),
                tools=runs._tools(many=True),
            ).run(case.task)

        holders = {
            k
            for k, v in graph.final_context.items()
            if _SECRET in json.dumps(v, default=str)
        }
        # the model's own extraction stays in the context it was extracted into (D-001)
        assert holders <= set(hf.data()["secret_holders"]) | {"tool_input"}


class TestAGraphToolRunsOncePerCall:
    """A call state entered again applies the call again (plan b6b24aef D-011, D-012)."""

    def test_a_tool_called_twice_in_one_run_runs_twice(self):
        registry, ran = _counting_tools()
        result = _agent(
            tools=registry,
            model=runs.ScriptedModel("search", **_NEVER),
            max_iterations=4,
        ).run(runs._TASK)
        assert len(ran) == 3
        # each call was applied afresh: the three observations hold three different results
        text = json.dumps(result.final_context["observations"], default=str)
        assert {"result1", "result2", "result3"} <= set(re.findall(r"result\d", text))


class TestAFailedToolIsNotAnUnknownOutcome:
    """Step 8 smoke (plan b6b24aef): a tool that raised ran and FAILED; only a timeout is an unknown outcome.

    The first live run found the failed-call state writing ``[TOOL OUTCOME UNKNOWN] ... stopped waiting``
    for every failed call, so the model was told a tool that raised might still be running.
    """

    @staticmethod
    def _raising() -> ToolRegistry:
        registry = ToolRegistry()

        def boom(params: dict) -> str:
            raise RuntimeError("no such file")

        registry.register_function(
            boom,
            name="search",
            description="Tool search {x}",
            parameter_schema={"properties": {"x": {"type": "string"}}},
        )
        return registry

    @pytest.mark.parametrize("document", ["react", "reflexion"])
    def test_a_tool_that_raised_reads_as_failed_with_its_reason(self, document):
        result = _agent(document, tools=self._raising()).run(runs._TASK)
        text = json.dumps(result.final_context["observations"])
        assert "[TOOL FAILED] Error: Tool 'search' failed (" in text
        assert "OUTCOME UNKNOWN" not in text
        entry = result.final_context["agent_trace"][0]
        assert entry["tool_status"] == "failed"
        assert entry["observation"].startswith("[TOOL FAILED]")

    @pytest.mark.parametrize("document", ["react", "reflexion"])
    def test_a_tool_that_timed_out_still_reads_as_unknown(self, document):
        result = _agent(document, tools=runs._slow_tools()).run(runs._TASK)
        text = json.dumps(result.final_context["observations"])
        assert "[TOOL OUTCOME UNKNOWN]" in text and "[TOOL FAILED]" not in text
        assert result.final_context["agent_trace"][0]["tool_status"] == "unknown"


class TestTheHitlRuleOfAGraphPattern:
    def _document(self, *, claim: bool, gated: bool) -> dict[str, Any]:
        document = json.loads(runs.graph_doc("react").read_text(encoding="utf-8"))
        document["capabilities"] = ["tools", "hitl"] if claim else ["tools"]
        if not gated:
            document["body"]["variants"] = {}
        return document

    def _errors(self, document: dict[str, Any]) -> list[str]:
        _envelope, report = load_executable(document, resolver=namespace_resolver())
        return [e for e in report.errors if "hitl" in e]

    def test_a_claim_with_an_approval_required_call_state_loads(self):
        assert self._errors(self._document(claim=True, gated=True)) == []

    def test_a_claim_with_no_such_state_is_refused(self):
        errors = self._errors(self._document(claim=True, gated=False))
        assert len(errors) == 1 and "approval_required" in errors[0]

    def test_such_a_state_with_no_claim_is_refused(self):
        errors = self._errors(self._document(claim=False, gated=True))
        assert len(errors) == 1 and "does not claim hitl" in errors[0]

    def test_no_claim_and_no_state_loads(self):
        assert self._errors(self._document(claim=False, gated=False)) == []

    def test_a_model_origin_document_with_a_template_body_is_refused(self):
        from fsm_llm.core.verify.check import check_executable

        report = check_executable(
            self._document(claim=True, gated=True),
            allow={"tools": ["search", "calc"]},
            origin="model",
        )
        assert not report.is_valid

    def test_the_handler_path_rule_is_unchanged(self):
        document = json.loads(
            (runs.TEMPLATES / "react_base.json").read_text(encoding="utf-8")
        )
        document["capabilities"] = [c for c in document["capabilities"] if c != "hitl"]
        _envelope, report = load_executable(
            document, resolver=namespace_resolver(), generators=GENERATORS.get
        )
        assert any("does not claim hitl" in e for e in report.errors)


def _unused(
    _: Callable[..., Any],
) -> None:  # keeps the typing import honest for the module
    return None


def _limit_agent(name: str, model: Any) -> Any:
    config = AgentConfig(model="mock-model")
    if name == "debate":
        return DebateAgent(config=config, llm_interface=model)
    if name == "evaluator_optimizer":
        return EvaluatorOptimizerAgent(
            evaluation_fn=lambda *a: True, config=config, llm_interface=model
        )
    if name == "prompt_chain":
        step = ChainStep(
            step_id="one",
            name="one",
            extraction_instructions="e",
            response_instructions="r",
        )
        return PromptChainAgent(chain=[step], config=config, llm_interface=model)
    cls = {"react": ReactAgent, "reflexion": ReflexionAgent, "rewoo": REWOOAgent}[name]
    return cls(tools=runs._tools(), config=config, llm_interface=model)


class TestTheCallerKeyLimit:
    """A pattern's prompts list at most 256 keys: more is an ``AgentError`` about the caller's keys."""

    #: caller keys each pattern can list: 256 less the keys the pattern lists itself
    LIMITS: ClassVar[dict[str, int]] = {
        "debate": 254,
        "evaluator_optimizer": 254,
        "prompt_chain": 254,
        "react": 253,
        "reflexion": 252,
        "rewoo": 254,
    }

    @pytest.mark.parametrize("name", sorted(LIMITS))
    def test_one_key_too_many_is_an_agent_error_before_any_request(self, name):
        limit, model = self.LIMITS[name], runs.ScriptedModel()
        agent = _limit_agent(name, model)
        context = {f"k{i}": i for i in range(limit + 1)}

        with pytest.raises(AgentError) as caught:
            agent.run("go", context)

        message = str(caught.value)
        assert f"at most {limit} caller keys" in message
        assert f"got {limit + 1}" in message and "initial_context" in message
        assert "option" not in message
        assert model.log == []

    @pytest.mark.parametrize("name", sorted(LIMITS))
    def test_the_limit_itself_still_builds(self, name):
        agent = _limit_agent(name, runs.ScriptedModel())
        context = {f"k{i}": i for i in range(self.LIMITS[name])}

        assert agent._fsm_for_run("go", context)["states"]
