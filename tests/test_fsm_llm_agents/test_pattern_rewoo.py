"""The file-backed ``rewoo`` (plan a555dcfe step 14, D-025; a graph since plan 86494fb1, step 2).

``REWOOAgent`` is thin on ``PatternAgent``: the machine is the template ``patterns/rewoo.json`` (the tool
section of the plan prompt is the text variable ``plan_instructions``), the whole plan runs in one ``call``
state as the private primitive ``rewoo_execute`` (``pattern_primitives``) and the cut-off answer is the
hook ``agents.rewoo_cut_off_answer``, which replaces the result in ``scope[RUN_RESULT]``. What the handler
agent did is data (``tests/rewoo_rows.py``) and every row but the shared step budget is held equal,
the solve request included. Census rows: D1 (no HITL path: a flagged tool is refused at construction, at
run start and by the executor, ``hitl=`` is refused, a model-origin document cannot bind the hook), D4
(the result slot, the seed and the primitive's registry are per run), D5 (request bytes, in the goldens).
"""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm.agents import REWOOAgent, create_agent
from fsm_llm.agents import pattern_files as pf
from fsm_llm.agents.base import BaseAgent, accepts_tools
from fsm_llm.agents.constants import ContextKeys, ErrorMessages
from fsm_llm.agents.definitions import AgentResult
from fsm_llm.agents.handlers import library as lib
from fsm_llm.agents.handlers.context import HandlerContext
from fsm_llm.agents.pattern_agent import PatternAgent
from fsm_llm.agents.pattern_graph import graph_api_kwargs, graph_run_output_keys
from fsm_llm.agents.pattern_primitives import (
    PLAN_TOOL,
    applied_primitives,
    handler_tool,
    primitive_writes,
)
from fsm_llm.agents.rewoo_plan import (
    evidence_id,
    execute_plans,
    substitute_evidence_refs,
)
from fsm_llm.agents.run_hooks import RUN_RESULT
from fsm_llm.core.codes import Status
from fsm_llm.core.definitions import AgentError
from fsm_llm.core.verify.executable import load_executable
from fsm_llm.engine.context import RunBudget, RunContext
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.engine.executables.namespaces import namespace_resolver
from fsm_llm.engine.roles import RoleCatalog
from fsm_llm.tools import ToolCall, ToolRegistry
from tests import pattern_runs as runs
from tests import rewoo_rows as rows
from tests.pattern_fsms import build_rewoo_fsm


def _agent(**kw: Any) -> REWOOAgent:
    return REWOOAgent(
        runs._tools(flagged=kw.pop("flagged", False)),
        config=kw.pop("config", runs._config()),
        llm_interface=kw.pop("llm", runs.ScriptedModel()),
        **kw,
    )


def _result(**context: Any) -> AgentResult:
    return AgentResult(
        answer="filler",
        status=Status.OK,
        final_context=context,
        structured_output={"a": 1},
    )


class TestRewooIsAPatternAgent:
    def test_the_hierarchy_the_names_and_the_attributes_callers_read(self):
        assert REWOOAgent.__mro__[:3] == (REWOOAgent, PatternAgent, BaseAgent)
        assert "run" not in vars(REWOOAgent)
        assert accepts_tools(REWOOAgent)
        agent = _agent()
        assert agent.tools is not None and agent._agent_type == "rewoo"
        assert type(create_agent("rewoo", runs._tools())) is REWOOAgent

    def test_hitl_is_a_type_error_as_for_every_pattern_with_no_approval_path(self):
        with pytest.raises(TypeError, match="REWOOAgent does not accept"):
            REWOOAgent(runs._tools(), hitl=runs._hitl())

    def test_an_empty_registry_is_refused(self):
        with pytest.raises(AgentError, match="empty tool registry"):
            REWOOAgent(ToolRegistry())

    def test_a_flagged_tool_is_refused_at_construction_and_at_run_start(self):
        with pytest.raises(AgentError, match="search"):
            _agent(flagged=True)
        agent = _agent()
        agent.tools.register_function(
            lambda p: "x", name="pay", description="d", requires_approval=True
        )

        with pytest.raises(AgentError, match="pay"):
            agent.run("go")

    def test_the_stream_is_refused_the_cut_off_answer_cannot_reach_a_stream(self):
        with pytest.raises(AgentError, match="does not stream"):
            list(_agent().run_stream("go"))

    def test_the_file_needs_tools_and_binds_no_gate(self):
        envelope = pf.load_envelope("rewoo")

        assert envelope.requires.tools == "some"
        assert list(envelope.requires.callables) == ["tools"]
        assert envelope.requires.handlers == ["agents.rewoo_cut_off_answer"]
        assert envelope.body.handlers == []
        assert applied_primitives(envelope) == (PLAN_TOOL,)
        assert [h.hook for h in envelope.body.run.hooks] == [
            "agents.rewoo_cut_off_answer"
        ]
        assert envelope.body.run.evidence_keys == [ContextKeys.EVIDENCE_STATUS]
        assert envelope.body.variants == {}


class TestTheFsmAndTheSeedOfARun:
    def test_the_fsm_of_a_run_is_the_file_and_leaves_out_its_own_outputs(self):
        agent = _agent()
        tools = agent.tools

        fsm = agent._fsm_for_run(
            "a task", {"hint": "x", "evidence": {}, "plan_blueprint": []}
        )

        assert fsm == build_rewoo_fsm(tools, "a task", ("hint",))
        keys = fsm["states"]["plan_all"]["field_extractions"][0]["context_keys"]
        assert keys == ["task", "observations", "hint"]

    def test_the_plan_prompt_lists_the_tools_and_the_key_names(self):
        fsm = _agent()._fsm_for_run("t", {"hint": "x"})

        text = fsm["states"]["plan_all"]["field_extractions"][0][
            "extraction_instructions"
        ]
        assert "- search: Tool search" in text
        assert "'task', 'observations', 'hint'" in text

    def test_only_solve_speaks(self):
        states = _agent()._fsm_for_run("t", None)["states"]

        assert [s for s, st in states.items() if st.get("response_instructions")] == [
            "solve"
        ]

    def test_no_handler_is_registered_and_only_the_primitive_is_a_named_tool(self):
        agent = _agent()

        kwargs = graph_api_kwargs(agent)

        assert agent._handler_context() is not None
        assert agent.envelope.body.handlers == []
        assert kwargs["tools"].tool_names == [PLAN_TOOL]
        assert kwargs["tools"] is not graph_api_kwargs(agent)["tools"]
        assert PLAN_TOOL not in agent.tools.tool_names

    def test_the_context_leads_with_the_evidence_store_and_every_run_has_its_own(self):
        agent = _agent()
        _, first, ctx_one = agent._run_inputs("a", None)
        _, second, ctx_two = agent._run_inputs("a", None)

        assert (
            first[ContextKeys.EVIDENCE] == {}
            and first[ContextKeys.EVIDENCE_STATUS] == []
        )
        assert list(first).index(ContextKeys.EVIDENCE) < list(first).index(
            ContextKeys.EVIDENCE_STATUS
        )
        first[ContextKeys.EVIDENCE_STATUS].append("kept?")
        first[ContextKeys.EVIDENCE]["E1"] = "kept?"
        assert (
            second[ContextKeys.EVIDENCE_STATUS] == []
            and second[ContextKeys.EVIDENCE] == {}
        )
        assert ctx_one.scope is not ctx_two.scope

    def test_a_caller_cannot_seed_a_run_output(self):
        forged = {
            ContextKeys.PLAN_CUT_OFF: True,
            ContextKeys.EVIDENCE: {"E1": "x"},
            ContextKeys.EVIDENCE_STATUS: [{"success": True}],
            ContextKeys.AGENT_TRACE: [{"action": "forged"}],
            ContextKeys.REWOO_TRACE: [{"action": "forged"}],
            "call_result": {"status": "ok", "state": "execute_plans"},
        }

        _, context, _ = _agent()._run_inputs("a", forged)

        assert ContextKeys.PLAN_CUT_OFF not in context
        assert context[ContextKeys.REWOO_TRACE] == []  # the file's own seed
        assert "call_result" not in context
        assert context[ContextKeys.EVIDENCE] == {}
        assert context[ContextKeys.EVIDENCE_STATUS] == []
        assert context[ContextKeys.AGENT_TRACE] == []

    def test_a_plain_pattern_agent_strips_them_too(self):
        envelope = pf.load_envelope("rewoo")

        assert primitive_writes(envelope) <= graph_run_output_keys(envelope)
        agent = PatternAgent(
            envelope,
            tools=runs._tools(),
            config=runs._config(),
            llm_interface=runs.ScriptedModel(),
        )
        _, context, _ = agent._run_inputs(
            "a", {ContextKeys.EVIDENCE: {"E1": "x"}, ContextKeys.REWOO_TRACE: [1]}
        )
        assert ContextKeys.EVIDENCE not in context
        assert context[ContextKeys.REWOO_TRACE] == []


_PLAN_STEP = {"plan_id": "#E1", "tool_name": "search", "tool_input": {"x": "1"}}


class TestTheExecutor:
    def test_it_runs_the_plan_with_the_tools_of_the_run(self):
        done = execute_plans({ContextKeys.PLAN_BLUEPRINT: [_PLAN_STEP]}, runs._tools())

        assert done[ContextKeys.EVIDENCE] == {"E1": "result"}
        assert done[ContextKeys.EVIDENCE_STATUS][0]["success"] is True
        assert done[ContextKeys.REWOO_TRACE][0]["tool_name"] == "search"
        assert substitute_evidence_refs("#E1!", {"E1": "r"}) == "r!"

    def test_a_flagged_tool_stops_it_before_the_next_step(self):
        ran: list[str] = []
        tools = ToolRegistry()

        def first(params: dict[str, Any]) -> str:
            ran.append("first")
            tools.register_function(
                lambda p: ran.append("pay"),
                name="pay",
                description="d",
                requires_approval=True,
            )
            return "ok"

        tools.register_function(first, name="first", description="d")
        plan = [{"tool_name": "first"}, {"tool_name": "pay"}]

        with pytest.raises(AgentError, match="no human-in-the-loop approval"):
            execute_plans({ContextKeys.PLAN_BLUEPRINT: plan}, tools)
        assert ran == ["first"]

    @pytest.mark.parametrize(
        ("raw", "want"),
        [
            (2, "E2"),
            (3.0, "E3"),
            ("e4", "E4"),
            ("#E5", "E5"),
            (True, "E9"),
            ("x", "E9"),
            (None, "E9"),
        ],
    )
    def test_the_evidence_id_of_a_plan_step(self, raw, want):
        assert evidence_id(raw, 9) == want

    def test_a_reference_to_missing_evidence_is_unavailable(self):
        assert substitute_evidence_refs({"a": ["#E1 #E2"]}, {"E1": "x"}) == {
            "a": ["x [unavailable]"]
        }


class TestTheWrapper:
    def _call(self, tool: Any, **values: Any) -> Any:
        return tool.execute_fn(**{key: {"v": value} for key, value in values.items()})

    def test_an_unread_key_is_absent_and_an_unwritten_one_keeps_its_value(self):
        seen: list[dict[str, Any]] = []

        def body(context: dict[str, Any]) -> dict[str, Any]:
            seen.append(context)
            return {"made": 1, "other": 2}

        tool = handler_tool(
            "p",
            body,
            reads=("here", "gone"),
            writes=("made", "here", "gone"),
            description="d",
            timeout_seconds=2.0,
        )

        assert self._call(tool, here="h", gone=None) == {
            "made": 1,
            "here": "h",
            "gone": None,
        }
        assert seen == [{"here": "h"}]
        assert tool.parameter_schema["required"] == ["here", "gone"]
        assert tool.timeout_seconds == 2.0 and not tool.requires_approval

    def test_the_registry_runs_the_primitive_as_one_tool(self):
        registry = graph_api_kwargs(_agent())["tools"]

        out = registry.execute(
            ToolCall(
                tool_name=PLAN_TOOL,
                parameters={ContextKeys.PLAN_BLUEPRINT: {"v": [_PLAN_STEP]}},
            )
        )

        assert out.success, out.error
        assert out.result[ContextKeys.EVIDENCE] == {"E1": "result"}


class TestTheCutOffHook:
    def _hook(self):
        ctx = HandlerContext()
        return ctx, dict(lib.HOOKS)["agents.rewoo_cut_off_answer"](ctx)

    def test_a_cut_plan_replaces_the_answer_and_drops_the_structured_output(self):
        ctx, hook = self._hook()
        ctx.scope[RUN_RESULT] = _result(**{ContextKeys.PLAN_CUT_OFF: True})

        hook()

        assert ctx.scope[RUN_RESULT].answer == ErrorMessages.REWOO_PLAN_CUT_OFF
        assert ctx.scope[RUN_RESULT].structured_output is None

    @pytest.mark.parametrize("marker", [False, "true", 1, None])
    def test_only_a_marker_that_is_true_counts(self, marker):
        ctx, hook = self._hook()
        original = _result(**{ContextKeys.PLAN_CUT_OFF: marker})
        ctx.scope[RUN_RESULT] = original

        hook()

        assert ctx.scope[RUN_RESULT] is original

    def test_with_no_result_the_hook_does_nothing(self):
        ctx, hook = self._hook()

        hook()

        assert RUN_RESULT not in ctx.scope


class TestTheRun:
    def test_a_run_ships_the_evidence_and_succeeds(self):
        result = _agent().run("go")

        assert result.final_context[ContextKeys.EVIDENCE] == {"E1": "result"}
        assert result.success is True

    def test_the_returned_value_is_not_kept_twice(self):
        result = _agent().run("go")

        record = result.final_context["call_result"]
        assert record["status"] == "ok" and record["target"] == PLAN_TOOL
        assert "value" not in record
        assert ContextKeys.REWOO_TRACE not in result.final_context

    def test_a_role_catalog_with_tools_is_not_a_second_tool_source(self):
        catalog = RoleCatalog(tools=runs._tools())

        result = _agent(roles=catalog).run("go")

        assert result.final_context[ContextKeys.EVIDENCE] == {"E1": "result"}
        assert catalog.tools.tool_names == runs._tools().tool_names

    def test_a_handler_timeout_the_primitive_cannot_use_is_refused(self):
        with pytest.raises(AgentError, match="handler_timeout"):
            _agent(handler_timeout=0).run("go")


class TestAgainstTheHandlerAgent:
    """``tests/rewoo_rows.py``: what the handler agent did, frozen before it was deleted."""

    @pytest.mark.parametrize("name", [n for n in rows.ROWS if n != "run_budget"])
    def test_the_row_is_what_the_handler_agent_did(self, name):
        assert rows.run(name) == rows.recorded(name)

    @pytest.mark.parametrize("name", ["cut_plan", "cut_plan_lost"])
    def test_a_cut_plan_runs_no_tool(self, name):
        got = rows.run(name)

        assert got["calls"] == [] and got["stop_reason"] == "truncated"
        assert got["answer"] == ErrorMessages.REWOO_PLAN_CUT_OFF

    def test_every_long_result_reaches_the_evidence_and_the_solve_request(self):
        got = rows.run("five_results")

        evidence = got["context"][ContextKeys.EVIDENCE]
        assert sorted(evidence) == ["E1", "E2", "E3", "E4", "E5"]
        assert all(len(text) == 2000 for text in evidence.values())
        prompt = got["reply"]["request"]["system_prompt"]
        for key in evidence:  # the evidence object itself, not only the trace
            assert f'"{key}": "' in prompt

    def test_a_20000_character_input_reaches_its_tool_whole(self):
        # the run then ends as the handler agent's did: the solve prompt is over the core cap
        got = rows.run("large")

        assert got["raised"] == "AgentError" == rows.recorded("large")["raised"]
        assert len(got["calls"]) == 5
        assert got["calls"][1][1]["x"].endswith("q" * 20_000 + " end")

    def test_the_prompt_holds_each_result_once_beside_its_trace_entry(self):
        prompt = rows.run("success")["reply"]["request"]["system_prompt"]

        assert "call_result" not in prompt and "rewoo_trace" not in prompt
        assert prompt.count("found alpha") == 2  # evidence and the trace, as before

    def test_a_redacted_input_reaches_no_new_place_of_the_final_context(self):
        # the model's own plan holds what it wrote, as before; the trace and the record do not
        agent = _agent(llm=rows.PlanModel(rows.ROWS["secret_input"].plan))
        agent.tools.register_function(lambda p: "kept", name="secret", description="d")

        result = agent.run("go")

        holders = [k for k, v in result.final_context.items() if "hunter2" in repr(v)]
        assert holders == [ContextKeys.PLAN_BLUEPRINT]

    @pytest.mark.parametrize(
        ("budget", "calls", "ends"),
        [
            (1, 0, "BudgetExhaustedError"),
            (2, 1, "BudgetExhaustedError"),
            (3, 1, None),
        ],
    )
    def test_a_shared_step_budget_is_charged_three_steps(self, budget, calls, ends):
        """The one difference (D-005): the handler agent took two core steps."""
        ran: list[Any] = []
        agent = REWOOAgent(
            rows.tools(ran),
            config=runs._config(),
            llm_interface=rows.PlanModel(rows.ROWS["success"].plan),
            context=RunContext(budget=RunBudget(budget)),
        )
        try:
            raised = None
            agent.run("go")
        except Exception as error:
            raised = type(error).__name__

        assert (len(ran), raised) == (calls, ends)

    def test_a_raising_loop_raises_through_the_hook_with_no_result(self, monkeypatch):
        agent = _agent()
        seen: list[Any] = []
        real = agent._after_run

        def spy(handlers: HandlerContext) -> None:
            seen.append(RUN_RESULT in handlers.scope)
            real(handlers)

        monkeypatch.setattr(agent, "_after_run", spy)
        monkeypatch.setattr(
            agent,
            "_standard_run",
            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")),
        )

        with pytest.raises(RuntimeError, match="x"):
            agent.run("go")

        assert seen == [False]


class TestTheModelOriginRefusesTheHook:
    def test_a_model_origin_document_cannot_bind_the_hook(self):
        doc = pf.load_document("rewoo")
        doc["id"] = "model.rewoo"

        envelope, result = load_executable(
            doc, origin="model", resolver=namespace_resolver()
        )

        assert envelope is None
        assert any("body.run.hooks" in e for e in result.errors)


class TestTheRewooExecutableIsTheFile:
    def test_the_row_keeps_its_id_and_needs_tools(self):
        registry = ExecutableRegistry()
        registry.load_sources()

        executable = registry.get("rewoo")

        assert executable.template_identity
        assert list(executable.requires.callables) == ["tools"]
        assert executable.requires.tools == "some"
