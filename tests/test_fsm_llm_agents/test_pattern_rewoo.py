"""The file-backed ``rewoo`` (a graph since plan 86494fb1, step 2)."""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm.agents import Agent
from fsm_llm.agents import pattern_files as pf
from fsm_llm.agents.constants import ContextKeys
from fsm_llm.agents.pattern_graph import graph_api_kwargs
from fsm_llm.agents.pattern_primitives import (
    PLAN_TOOL,
    applied_primitives,
)
from fsm_llm.agents.rewoo_plan import (
    evidence_id,
    next_step,
    substitute_evidence_refs,
)
from fsm_llm.agents.tools import fitted_input
from fsm_llm.core.definitions import AgentError
from fsm_llm.core.state_kinds import raw_conversation
from fsm_llm.core.verify.executable import load_executable
from fsm_llm.engine.context import RunBudget, RunContext
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.testing import PathRecorder
from fsm_llm.tools import ToolRegistry
from fsm_llm.tools.models import handler_tool
from tests import pattern_runs as runs
from tests import rewoo_rows as rows
from tests.agent_reads import fsm_for_run
from tests.pattern_fsms import build_rewoo_fsm


def _agent(**kw: Any) -> Agent:
    return Agent(
        "rewoo",
        runs._tools(flagged=kw.pop("flagged", False)),
        **kw.pop("config", runs._config()),
        llm_interface=kw.pop("llm", runs.ScriptedModel()),
        **kw,
    )


class TestRewooIsAPatternAgent:
    def test_hitl_is_a_type_error_as_for_every_pattern_with_no_approval_path(self):
        # the file asks no approval: a ``HumanInTheLoop`` given to it could never be consulted (``AgentError``)
        with pytest.raises((TypeError, AgentError), match=r"hitl|HumanInTheLoop"):
            Agent("rewoo", runs._tools(), hitl=runs._hitl())

    def test_an_empty_registry_is_refused(self):
        with pytest.raises(AgentError, match="empty tool registry"):
            Agent("rewoo", ToolRegistry())

    def test_a_flagged_tool_is_refused_at_construction_and_at_run_start(self):
        with pytest.raises(AgentError, match="search"):
            _agent(flagged=True)
        agent = _agent()
        agent.tools.register_function(
            lambda p: "x", name="pay", description="d", requires_approval=True
        )

        with pytest.raises(AgentError, match="pay"):
            agent.run("go")

    def test_the_file_needs_tools_and_binds_no_gate(self):
        envelope = pf.load_envelope("rewoo")

        assert envelope.requires.tools == "some"
        assert list(envelope.requires.callables) == ["tools"]
        assert applied_primitives(envelope) == (PLAN_TOOL,)
        assert envelope.body.variants == {}


class TestTheFsmAndTheSeedOfARun:
    def test_the_fsm_of_a_run_is_the_file_and_leaves_out_its_own_outputs(self):
        agent = _agent()
        tools = agent.tools

        fsm = fsm_for_run(
            agent, "a task", {"hint": "x", "evidence": {}, "plan_blueprint": []}
        )

        assert fsm == build_rewoo_fsm(tools, "a task", ("hint",))
        keys = fsm["states"]["plan_all"]["conversation"]["field_extractions"][0][
            "context_keys"
        ]
        assert keys == ["task", "observations", "hint"]

    def test_the_plan_prompt_lists_the_tools_and_the_key_names(self):
        fsm = fsm_for_run(_agent(), "t", {"hint": "x"})

        text = fsm["states"]["plan_all"]["conversation"]["field_extractions"][0][
            "extraction_instructions"
        ]
        assert "- search: Tool search" in text
        assert "'task', 'observations', 'hint'" in text

    def test_only_solve_speaks(self):
        states = fsm_for_run(_agent(), "t", None)["states"]

        assert [
            s
            for s, st in states.items()
            if raw_conversation(st).get("response_instructions")
        ] == ["solve"]

    def test_the_primitive_is_beside_the_tools_and_never_among_them(self):
        agent = _agent()

        kwargs = graph_api_kwargs(agent)

        assert set(kwargs["tools"].tool_names) == {PLAN_TOOL, *agent.tools.tool_names}
        assert kwargs["tools"] is not graph_api_kwargs(agent)["tools"]
        assert PLAN_TOOL not in agent.tools.tool_names


_PLAN_STEP = {"plan_id": "#E1", "tool_name": "search", "tool_input": {"x": "1"}}


def _next(plan: list[Any], turn: int, record: Any = None, **held: Any) -> dict:
    tools = runs._tools()
    return next_step(
        {
            ContextKeys.PLAN_BLUEPRINT: plan,
            ContextKeys.ACT_RESULT: record,
            "turn": turn,
            **held,
        },
        fit=lambda name, raw: fitted_input(tools, name, raw),
    )


class TestTheStepBetweenTwoToolCalls:
    def test_it_prepares_a_call_and_writes_down_the_one_before(self):
        plan = [_PLAN_STEP, {"tool_name": "search", "tool_input": {"x": "got #E1"}}]

        first = _next(plan, 1)
        assert first[ContextKeys.PLAN_PENDING] is True
        assert first[ContextKeys.TOOL_NAME] == "search"
        assert first[ContextKeys.TOOL_INPUT] == {"x": "1"}
        assert first[ContextKeys.EVIDENCE] == {}

        second = _next(plan, 2, {"status": "ok", "value": "result"})
        assert second[ContextKeys.EVIDENCE] == {"E1": "result"}
        assert second[ContextKeys.EVIDENCE_STATUS][0]["success"] is True
        assert second[ContextKeys.TOOL_INPUT] == {"x": "got result"}

        last = _next(
            plan,
            3,
            {"status": "failed", "reason": "tool_timeout"},
            **{
                k: second[k]
                for k in (
                    ContextKeys.EVIDENCE,
                    ContextKeys.EVIDENCE_STATUS,
                    ContextKeys.REWOO_TRACE,
                )
            },
        )
        assert last[ContextKeys.PLAN_PENDING] is False
        assert last[ContextKeys.TOOL_NAME] == "" and last[ContextKeys.TOOL_INPUT] == {}
        assert [s["success"] for s in last[ContextKeys.EVIDENCE_STATUS]] == [
            True,
            False,
        ]
        assert "outcome is unknown" in last[ContextKeys.EVIDENCE]["E2"]

    def test_every_tool_of_a_plan_is_a_call_the_graph_applied(self):
        """One ``act`` record per step in the event log: no tool runs where no approver sees it."""
        seen = PathRecorder()
        result = Agent(
            "rewoo",
            runs._tools(),
            llm_interface=rows.PlanModel([_PLAN_STEP] * 3),
            event_log=seen.event_log,
        ).run("go")

        assert len(result.outputs[ContextKeys.EVIDENCE_STATUS]) == 3
        assert list(seen.path(seen.frames[0]))[1:-1] == [
            *("next_step", "act") * 3,
            "next_step",
        ]

    def test_a_plan_of_ten_steps_fits_the_ceiling_of_one_iteration(self):
        result = Agent(
            "rewoo",
            runs._tools(),
            llm_interface=rows.PlanModel([_PLAN_STEP] * 12),
            max_iterations=1,
        ).run("go")

        assert len(result.outputs[ContextKeys.EVIDENCE_STATUS]) == 10
        assert result.detail["stop_reason"] == "max_iterations"

    def test_the_evidence_id_of_a_plan_step(self, subtests):
        for raw, want in [
            (2, "E2"),
            (3.0, "E3"),
            ("e4", "E4"),
            ("#E5", "E5"),
            (True, "E9"),
            ("x", "E9"),
            (None, "E9"),
        ]:
            with subtests.test(raw=raw, want=want):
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


class TestTheRun:
    def test_a_run_ships_the_evidence_and_succeeds(self):
        result = _agent().run("go")

        assert result.outputs[ContextKeys.EVIDENCE] == {"E1": "result"}
        assert result.success is True

    def test_the_returned_value_is_not_kept_twice(self):
        result = _agent().run("go")

        record = result.outputs["call_result"]
        assert record["status"] == "ok" and record["target"] == PLAN_TOOL
        assert "value" not in record
        assert ContextKeys.REWOO_TRACE not in result.outputs

    def test_a_handler_timeout_the_primitive_cannot_use_is_refused(self):
        with pytest.raises(AgentError, match="handler_timeout"):
            _agent(handler_timeout=0).run("go")


class TestAgainstTheHandlerAgent:
    """``tests/rewoo_rows.py``: what the handler agent did, frozen before it was deleted."""

    def test_every_long_result_reaches_the_evidence_and_the_solve_request(self):
        got = rows.run("five_results")

        evidence = got["context"][ContextKeys.EVIDENCE]
        assert sorted(evidence) == ["E1", "E2", "E3", "E4", "E5"]
        assert all(len(text) == 2000 for text in evidence.values())
        prompt = got["reply"]["request"]["system_prompt"]
        for key in evidence:  # the evidence object itself, not only the trace
            assert f'"{key}": "' in prompt

    def test_the_prompt_holds_each_result_once_beside_its_trace_entry(self):
        prompt = rows.run("success")["reply"]["request"]["system_prompt"]

        assert "call_result" not in prompt and "rewoo_trace" not in prompt
        assert prompt.count("found alpha") == 2  # evidence and the trace, as before

    def test_a_redacted_input_reaches_no_new_place_of_the_final_context(self):
        # the model's own plan holds what it wrote, as before; the trace and the record do not
        agent = _agent(llm=rows.PlanModel(rows.ROWS["secret_input"].plan))
        agent.tools.register_function(lambda p: "kept", name="secret", description="d")

        result = agent.run("go")

        holders = [k for k, v in result.outputs.items() if "hunter2" in repr(v)]
        assert holders == [ContextKeys.PLAN_BLUEPRINT]

    def test_a_shared_step_budget_is_charged_four_steps_per_tool(self, subtests):
        """Three steps for the plan, the last look at it and the answer, and four per tool. A
        spent budget is the value ``aborted``."""
        for budget, calls, status in [
            (3, 0, "aborted"),
            (6, 1, "aborted"),
            (7, 1, "ok"),
        ]:
            with subtests.test(budget=budget, calls=calls, status=status):
                ran: list[Any] = []
                agent = Agent(
                    "rewoo",
                    rows.tools(ran),
                    **runs._config(),
                    llm_interface=rows.PlanModel(rows.ROWS["success"].plan),
                    context=RunContext(budget=RunBudget(budget)),
                )

                result = agent.run("go")

                assert (len(ran), result.status.value) == (calls, status)


class TestTheModelOriginRefusesTheHook:
    def test_a_model_origin_document_cannot_bind_the_hook(self):
        doc = pf.load_document("rewoo")
        doc["id"] = "model.rewoo"
        doc["body"]["agent"]["hooks"] = [
            {"hook": "agents.verify_retry", "at": "after_run"}
        ]

        envelope, result = load_executable(doc, origin="model")

        assert envelope is None
        assert any("body.agent.hooks" in e for e in result.errors)


class TestTheRewooExecutableIsTheFile:
    def test_the_row_keeps_its_id_and_needs_tools(self):
        registry = ExecutableRegistry()
        registry.load_sources()

        executable = registry.get("rewoo")

        assert executable.template_identity
        assert list(executable.requires.callables) == ["tools"]
        assert executable.requires.tools == "some"
