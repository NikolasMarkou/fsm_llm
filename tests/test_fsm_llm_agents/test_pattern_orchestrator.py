"""The graph ``orchestrator`` and the ``after_run`` hook seam (plan a555dcfe step 13; a handler-free graph
since plan 86494fb1, step 4).

``OrchestratorAgent`` is thin on ``PatternAgent``: the machine is the template ``patterns/orchestrator.json``,
the ``delegate`` state applies the private tool ``orchestrator_delegate`` (``orchestrator_workers``, the whole
delegation of a round) and the error a worker ends the run with is re-raised by the hook
``agents.raise_run_ending_error``. The outcomes here are the ones the HANDLER agent of commit 13525008 gave on
the same scripted runs (compared live when the port was made). Census rows: D1 (the private tool is in no
registry a model reads; a model-origin document can neither bind the hook nor name the tool), D4 (the holder
and the seed are per run).
"""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest

from fsm_llm.agents import OrchestratorAgent, ReflexionAgent, create_agent, run_guards
from fsm_llm.agents import pattern_files as pf
from fsm_llm.agents.base import BaseAgent, accepts_tools
from fsm_llm.agents.constants import ContextKeys, Defaults, OrchestratorStates
from fsm_llm.agents.definitions import AgentConfig, AgentResult
from fsm_llm.agents.exceptions import AgentTimeoutError, BudgetExhaustedError
from fsm_llm.agents.pattern_agent import PatternAgent
from fsm_llm.agents.pattern_graph import graph_api_kwargs, graph_run_output_keys
from fsm_llm.agents.pattern_primitives import (
    DELEGATE_TOOL,
    applied_primitives,
    primitive_writes,
)
from fsm_llm.agents.run_hooks import HookContext
from fsm_llm.agents.run_hooks import hooks as run_hooks
from fsm_llm.core.codes import Status
from fsm_llm.core.definitions import AgentError, FieldExtractionResponse
from fsm_llm.core.definitions.executable import (
    ExecutableDocumentError,
    PatternEnvelope,
    parse_executable,
)
from fsm_llm.core.verify.executable import load_executable
from fsm_llm.engine.context import RunBudget, RunCancelledError, RunContext
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.engine.executables.namespaces import HANDLERS, namespace_resolver
from tests import pattern_runs as runs
from tests.pattern_fsms import build_orchestrator_fsm


def _worker(subtask: str) -> AgentResult:
    return AgentResult(answer=f"did {subtask}", status=Status.OK)


def _agent(**kw: Any) -> OrchestratorAgent:
    return OrchestratorAgent(
        config=kw.pop("config", runs._config()),
        llm_interface=kw.pop("llm", runs.ScriptedModel()),
        **kw,
    )


class _Model(runs.ScriptedModel):
    """``subtasks`` and ``all_collected`` by ask; the last value of each list repeats."""

    def __init__(self, subtasks: list[Any], collected: list[Any]) -> None:
        super().__init__()
        self.script = {"subtasks": list(subtasks), "all_collected": list(collected)}

    def extract_field(self, request: Any) -> FieldExtractionResponse:
        self._note("extract_field", request)
        name = request.field_name
        values = self.script[name]
        value = values.pop(0) if len(values) > 1 else values[0]
        return FieldExtractionResponse(
            field_name=name,
            value=value,
            confidence=0.9 if value is not None else 0.0,
            reasoning="m",
            is_valid=value is not None,
        )


def _run(
    subtasks: list[Any],
    collected: list[Any],
    worker: Any = _worker,
    *,
    max_iterations: int = 10,
    context: dict[str, Any] | None = None,
    budget: int | None = None,
    **kw: Any,
) -> tuple[Any, list[str], _Model]:
    """``(result or the raised error, the subtasks the workers got, the model)``."""
    calls: list[str] = []

    def counted(subtask: str) -> AgentResult:
        calls.append(subtask)
        return worker(subtask)

    model = _Model(subtasks, collected)
    if budget is not None:
        kw["context"] = RunContext(budget=RunBudget(budget))
    agent = OrchestratorAgent(
        worker_factory=None if worker is None else counted,
        config=AgentConfig(model="mock-model", max_iterations=max_iterations),
        llm_interface=model,
        **kw,
    )
    try:
        return agent.run("do it", context), calls, model
    except Exception as error:
        return error, calls, model


def _requests(model: _Model, call: str = "generate_response") -> list[dict[str, Any]]:
    return [q for c, q in model.log if c == call]


def _text(size: int) -> str:
    return ("line of work " * size)[:size]


class TestOrchestratorIsAPatternAgent:
    def test_the_hierarchy_the_names_and_the_attributes_callers_read(self):
        assert OrchestratorAgent.__mro__[:3] == (
            OrchestratorAgent,
            PatternAgent,
            BaseAgent,
        )
        for name in ("run", "run_stream"):
            assert name not in vars(OrchestratorAgent), name
        agent = _agent(worker_factory=_worker, max_workers=2, tools=runs._tools())
        assert agent.worker_factory is _worker and agent.max_workers == 2
        assert agent.tools is not None and agent._agent_type == "orchestrator"
        assert accepts_tools(OrchestratorAgent)
        assert type(create_agent("orchestrator", runs._tools())) is OrchestratorAgent

    @pytest.mark.parametrize("bad", [0, -1, True, "3", 1.5])
    def test_a_cap_below_one_or_not_an_int_is_refused(self, bad):
        with pytest.raises(Exception, match="max_workers"):
            OrchestratorAgent(max_workers=bad)

    def test_hitl_stays_a_type_error_as_for_every_tool_less_pattern(self):
        with pytest.raises(TypeError, match="OrchestratorAgent does not accept"):
            OrchestratorAgent(hitl=runs._hitl())

    def test_a_flagged_tool_is_not_refused_the_orchestrator_never_runs_one(self):
        # the tools of the constructor are reserved for worker_factory implementations
        agent = _agent(tools=runs._tools(flagged=True))

        assert agent.run("go").answer is not None
        assert list(agent.run_stream("go"))

    def test_a_tool_flagged_during_the_run_is_still_no_business_of_the_run(self):
        agent = _agent(tools=runs._tools())
        agent.tools.register_function(
            lambda p: "x", name="pay", description="d", requires_approval=True
        )

        assert agent.run("go").answer == "Answer: ok"

    def test_the_default_cap_of_the_file_is_the_default_of_the_package(self):
        envelope = pf.load_envelope("orchestrator")

        assert envelope.body.options["max_workers"] == Defaults.MAX_WORKERS
        assert envelope.requires.callables == [] and envelope.requires.tools == "none"

    def test_the_fsm_of_a_run_is_the_file_and_leaves_out_its_own_outputs(self):
        # the builder takes the file's default `max_iterations`; a run takes the config's
        agent = _agent(config=runs._config(max_iterations=10))

        fsm = agent._fsm_for_run(
            "a task", {"hint": "x", "subtasks": ["a"], "worker_results": [1]}
        )

        assert fsm == build_orchestrator_fsm(("hint",))
        keys = fsm["states"]["orchestrate"]["field_extractions"][0]["context_keys"]
        assert keys == ["task", "observations", "worker_results", "hint"]

    def test_the_react_loop_lists_every_caller_key_as_the_builders_did(self):
        reflexion = ReflexionAgent(
            runs._tools(), config=runs._config(), llm_interface=runs.ScriptedModel()
        )

        fsm = reflexion._fsm_for_run("t", {"reflection": "r", "hint": "x"})

        keys = fsm["states"]["think"]["field_extractions"][0]["context_keys"]
        assert keys[-2:] == ["reflection", "hint"]

    def test_only_synthesize_speaks_and_no_handler_is_bound(self):
        # D-013 of plan 0068b055: an intermediate state makes no model call
        states = _agent()._fsm_for_run("t", None)["states"]

        assert [
            sid for sid, state in states.items() if state.get("response_instructions")
        ] == [OrchestratorStates.SYNTHESIZE]
        assert not states[OrchestratorStates.COLLECT].get("extraction_instructions")
        assert states[OrchestratorStates.DELEGATE]["call"]["target"] == DELEGATE_TOOL
        assert "handlers" not in pf.load_document("orchestrator")["body"]


class TestTheSeedAndTheRunAreCallLocal:
    def test_two_runs_share_neither_the_seed_the_context_nor_the_holder(self):
        agent = _agent()
        _, first, ctx_one = agent._run_inputs("a", None)
        first[ContextKeys.WORKER_RESULTS].append("kept?")
        _, second, ctx_two = agent._run_inputs("a", None)

        assert second[ContextKeys.WORKER_RESULTS] == []
        assert ctx_one.scope is not ctx_two.scope
        one, two = agent._for_attempt(ctx_one), agent._for_attempt(ctx_two)
        assert one is not agent and one._scope is ctx_one.scope is not two._scope
        assert agent._scope is None and "_scope" not in vars(agent)
        assert pf.load_envelope("orchestrator").body.run.context_seed == {
            ContextKeys.WORKER_RESULTS: []
        }

    def test_a_hook_reads_the_holder_the_scope_of_its_run_holds(self):
        ctx = HookContext()
        hook = run_hooks.raise_run_ending_error(ctx)

        assert hook.__self__ is run_guards.run_holder(ctx.scope)
        assert run_guards.run_holder(HookContext().scope) is not hook.__self__
        assert hook() is None


class TestTheDelegation:
    @pytest.mark.parametrize("size", [7999, 8001, 20_000])
    def test_a_long_worker_answer_arrives_whole(self, size):
        answer = _text(size)

        result, _, model = _run(
            [["a"]], [True], lambda s: AgentResult(answer=answer, status=Status.OK)
        )

        assert result.final_context["worker_results"][0]["answer"] == answer
        sent = _requests(model, "extract_field")[1]["context"]["worker_results"]
        assert sent[0]["answer"] == answer
        assert answer in _requests(model)[0]["system_prompt"]
        assert "value" not in result.final_context["call_result"]
        assert "call_result" not in _requests(model)[0]["system_prompt"]

    def test_control_characters_survive(self):
        answer = '\x00\x01\x1f\n\t"\\' * 400

        result, _, _ = _run(
            [["a"]], [True], lambda s: AgentResult(answer=answer, status=Status.OK)
        )

        assert result.final_context["worker_results"][0]["answer"] == answer

    def test_answers_too_large_for_the_prompt_fail_loudly_after_the_workers(self):
        error, calls, _ = _run(
            [["a", "b"]],
            [True],
            lambda s: AgentResult(answer=_text(20_000), status=Status.OK),
        )

        assert isinstance(error, AgentError) and "Prompt too large" in str(error)
        assert calls == ["a", "b"]

    def test_no_factory_stores_a_placeholder_per_subtask(self):
        result, _, _ = _run([["a", "b"]], [True], None)

        entries = result.final_context["worker_results"]
        assert [e["answer"] for e in entries] == [
            "[Pending LLM processing: a]",
            "[Pending LLM processing: b]",
        ]
        assert result.success is False

    @pytest.mark.parametrize("subtasks", [None, []])
    def test_no_subtasks_or_an_empty_list_runs_no_worker(self, subtasks):
        result, calls, model = _run([subtasks], [True])

        assert calls == [] and result.success is False
        assert result.final_context["worker_results"] == []
        assert result.answer == "Answer: ok" and len(_requests(model)) == 1

    @pytest.mark.parametrize(
        ("subtasks", "got"),
        [
            ("do it all", ["do it all"]),
            ({"k": 1}, ["{'k': 1}"]),
            (7, ["7"]),
            ([{"k": 1}, 7], ["{'k': 1}", "7"]),
        ],
    )
    def test_subtasks_that_are_no_list_of_strings(self, subtasks, got):
        _, calls, _ = _run([subtasks], [True])

        assert calls == got

    def test_the_cap_skips_and_a_later_round_that_runs_a_skipped_one_unlists_it(self):
        result, calls, _ = _run(
            [["a", "b", "c"], ["c", "d", "e", "f"]], [False, True], max_workers=2
        )

        context = result.final_context
        assert calls == ["a", "b", "c", "d"]
        assert [r["subtask"] for r in context["worker_results"]] == calls
        assert context["skipped_subtasks"] == ["e", "f"]
        assert result.trace.tool_calls[0].tool_name == "delegate"
        assert [t["subtasks_skipped"] for t in context["agent_trace"]] == [1, 2]
        assert "subtasks" not in context and "worker_delegation" not in context

    @pytest.mark.parametrize(
        ("max_iterations", "rounds", "iterations"),
        [(1, 1, 3), (2, 1, 3), (3, 1, 3), (4, 2, 6), (6, 2, 6), (7, 3, 9), (10, 4, 12)],
    )
    def test_max_iterations_bounds_the_rounds(self, max_iterations, rounds, iterations):
        result, calls, model = _run([["a"]], [False], max_iterations=max_iterations)

        asked = [q["field_name"] for q in _requests(model, "extract_field")]
        context = result.final_context
        assert len(calls) == rounds and result.success is True
        assert asked.count("all_collected") == rounds - 1
        assert result.trace.total_iterations == iterations
        assert context["all_collected"] is context["should_terminate"] is True
        assert context["max_iterations_reached"] is False

    def test_the_last_iteration_below_the_limit_ends_flagged_as_before(self):
        result, _, _ = _run([["a"]], [True], max_iterations=4)

        assert result.final_context["should_terminate"] is True
        result, _, _ = _run([["a"]], [True], max_iterations=5)
        assert "should_terminate" not in result.final_context

    def test_a_first_decomposition_with_nothing_counts_one_iteration(self):
        result, _, _ = _run([None], [True])

        assert result.trace.total_iterations == 1

    def test_a_nested_orchestrator_inside_a_worker(self):
        def nested(subtask: str) -> AgentResult:
            inner, calls, _ = _run([["i1", "i2"]], [True])
            assert calls == ["i1", "i2"]
            return AgentResult(answer=f"inner {subtask}", status=inner.status)

        result, calls, _ = _run([["a", "b"]], [True], nested)

        assert calls == ["a", "b"] and result.success is True
        assert result.final_context["worker_results"][1]["answer"] == "inner b"

    def test_a_nested_run_ending_error_ends_the_outer_run_too(self):
        def nested(subtask: str) -> AgentResult:
            error, _, _ = _run([["i"]], [True], _timeout_worker)
            raise error

        error, calls, _ = _run([["a", "b"]], [True], nested)

        assert isinstance(error, AgentTimeoutError) and calls == ["a"]

    def test_a_handler_timeout_ends_the_run_without_running_a_worker_again(self):
        def slow(subtask: str) -> AgentResult:
            time.sleep(0.5)
            return _worker(subtask)

        result, calls, model = _run([["a"]], [False], slow, handler_timeout=0.1)

        assert calls == ["a"] and result.stop_reason.value == "no_result"
        assert [q["field_name"] for q in _requests(model, "extract_field")] == [
            "subtasks"
        ]

    def test_an_abandoned_round_starts_no_further_worker(self):
        release = threading.Event()

        def blocked(subtask: str) -> AgentResult:
            release.wait(10)
            return _worker(subtask)

        result, calls, _ = _run(
            [["a", "b", "c"]], [False], blocked, handler_timeout=0.1
        )
        # the run has returned; the worker it left behind now ends
        release.set()
        for thread in threading.enumerate():
            if thread.name == f"fsm-llm-tool-{DELEGATE_TOOL}":
                thread.join(10)

        assert result.stop_reason.value == "no_result" and calls == ["a"]

    def test_a_shared_step_budget_of_three_stops_after_the_workers(self):
        error, calls, _ = _run([["a"]], [True], budget=3)

        assert isinstance(error, BudgetExhaustedError) and calls == ["a"]
        assert _run([["a"]], [True], budget=4)[0].success is True


class TestTheWorkerToolIsPrivate:
    def test_the_run_api_holds_that_tool_alone(self):
        agent = _agent(worker_factory=_worker, tools=runs._tools())

        kwargs = graph_api_kwargs(agent)

        assert list(kwargs) == ["tools"]
        assert [t.name for t in kwargs["tools"].list_tools()] == [DELEGATE_TOOL]
        assert DELEGATE_TOOL not in agent.tools
        assert applied_primitives(agent.envelope) == (DELEGATE_TOOL,)

    def test_a_model_document_cannot_name_it(self):
        doc = pf.load_document("orchestrator")
        doc["id"] = "model.orchestrator"

        envelope, result = load_executable(
            doc, origin="model", resolver=namespace_resolver()
        )

        assert envelope is None
        assert any(DELEGATE_TOOL in e for e in result.errors)

    def test_a_caller_cannot_seed_what_the_graph_writes(self):
        envelope = pf.load_envelope("orchestrator")
        assert primitive_writes(envelope) == {
            "worker_results",
            "skipped_subtasks",
            "worker_delegation",
        }
        assert {"call_result", "forced_stop_reason"} <= graph_run_output_keys(envelope)
        forged = {
            "worker_results": [{"subtask": "z", "answer": "z", "success": True}],
            "skipped_subtasks": ["q"],
            "all_collected": True,
            "subtasks": ["z"],
            "should_terminate": True,
            "call_result": {"status": "ok"},
            "forced_stop_reason": "stalled",
            "hint": "kept",
        }

        result, _, model = _run([["a"]], [True], None, context=forged)

        context = result.final_context
        assert [r["subtask"] for r in context["worker_results"]] == ["a"]
        assert context["skipped_subtasks"] == [] and context["hint"] == "kept"
        assert result.success is False and "forced_stop_reason" not in context
        assert len(_requests(model, "extract_field")) == 2

    def test_a_user_copy_of_the_graph_runs_the_hosts_workers(self):
        doc = _user_doc([{"hook": "agents.raise_run_ending_error", "at": "after_run"}])
        agent = PatternAgent(
            _envelope(doc),
            config=runs._config(),
            llm_interface=runs.ScriptedModel(),
            callables={"worker_factory": _timeout_worker},
        )

        with pytest.raises(AgentTimeoutError):
            agent.run("go")

    def test_another_host_callable_is_refused(self):
        with pytest.raises(AgentError, match="no host callables"):
            PatternAgent(
                pf.load_envelope("orchestrator"),
                config=runs._config(),
                callables={"worker": _worker},
            )


def _timeout_worker(subtask: str) -> AgentResult:
    raise AgentTimeoutError(1.0)


class TestTheRunReRaisesAWorkersEndOfRun:
    @pytest.mark.parametrize(
        "error",
        [
            AgentTimeoutError(1.0),
            BudgetExhaustedError("tokens", 5),
            RunCancelledError("stop"),
        ],
    )
    def test_a_run_ending_error_stops_the_next_worker_and_propagates(self, error):
        def worker(subtask: str) -> AgentResult:
            raise error

        raised, calls, _ = _run([["a", "b"]], [False, True], worker)

        assert raised is error and calls == ["a"]

    def test_the_same_error_propagates_out_of_the_stream(self):
        agent = _agent(worker_factory=_timeout_worker)

        with pytest.raises(AgentTimeoutError):
            list(agent.run_stream("go"))

    def test_any_other_worker_error_is_a_failed_result_and_the_run_ends(self):
        def worker(subtask: str) -> AgentResult:
            raise ValueError("boom")

        result = _agent(worker_factory=worker).run("go")

        entries = result.final_context[ContextKeys.WORKER_RESULTS]
        assert entries and all(e["success"] is False for e in entries)
        assert "Worker error: boom" in entries[0]["answer"]
        assert result.success is False

    def test_a_run_that_succeeds_with_a_worker_reports_it(self):
        result = _agent(worker_factory=_worker).run("go")

        assert result.final_context[ContextKeys.WORKER_RESULTS][0]["success"] is True
        assert result.success is True

    def test_a_second_run_after_a_failed_one_starts_with_no_error_held(self):
        calls = iter([_timeout_worker, _worker])
        agent = _agent(worker_factory=lambda s: next(calls)(s))

        with pytest.raises(AgentTimeoutError):
            agent.run("go")
        result = agent.run("go")

        assert result.final_context[ContextKeys.WORKER_RESULTS][0]["success"] is True


def _user_doc(hooks: list[dict[str, Any]], doc_id: str = "user.orch") -> dict[str, Any]:
    doc = pf.load_document("orchestrator")
    doc["id"] = doc_id
    doc["body"]["run"]["hooks"] = hooks
    return doc


def _envelope(doc: dict[str, Any]) -> PatternEnvelope:
    envelope = parse_executable(doc)
    assert isinstance(envelope, PatternEnvelope)
    return envelope


def _hooked(monkeypatch, events: list[str], hooks: dict[str, Any]) -> PatternAgent:
    """A PatternAgent over the orchestrator file with *hooks* (name -> callable) bound, in order."""
    for name, call in hooks.items():
        monkeypatch.setitem(HANDLERS._objects, name, lambda ctx, binding, c=call: c)

    def loop(self: Any, *args: Any, **kwargs: Any) -> AgentResult:
        events.append("loop")
        return AgentResult(answer="ok", status=Status.OK)

    monkeypatch.setattr(PatternAgent, "_standard_run", loop)
    doc = _user_doc([{"hook": name, "at": "after_run"} for name in hooks])
    return PatternAgent(
        _envelope(doc), config=runs._config(), llm_interface=runs.ScriptedModel()
    )


class TestAfterRunHooks:
    def test_a_hook_runs_after_the_loop_and_in_declared_order(self, monkeypatch):
        events: list[str] = []
        agent = _hooked(
            monkeypatch,
            events,
            {
                "test.first": lambda: events.append("first"),
                "test.second": lambda: events.append("second"),
                "test.third": lambda: events.append("third"),
            },
        )

        agent.run("go")

        assert events == ["loop", "first", "second", "third"]

    def test_the_hooks_of_a_run_get_that_runs_own_handler_context(self, monkeypatch):
        seen: list[HookContext] = []
        for name in ("test.a", "test.b"):
            monkeypatch.setitem(
                HANDLERS._objects, name, lambda ctx, binding: lambda: seen.append(ctx)
            )
        monkeypatch.setattr(
            PatternAgent,
            "_standard_run",
            lambda self, *a, **k: AgentResult(answer="", status=Status.OK),
        )
        agent = PatternAgent(
            _envelope(
                _user_doc(
                    [
                        {"hook": "test.a", "at": "after_run"},
                        {"hook": "test.b", "at": "after_run"},
                    ]
                )
            ),
            config=runs._config(),
            llm_interface=runs.ScriptedModel(),
        )

        agent.run("one")
        agent.run("two")

        assert seen[0] is seen[1] and seen[2] is seen[3] and seen[0] is not seen[2]

    def test_a_hook_error_propagates_and_the_hooks_after_it_do_not_run(
        self, monkeypatch
    ):
        events: list[str] = []

        def boom() -> None:
            raise RuntimeError("hook failed")

        agent = _hooked(
            monkeypatch,
            events,
            {"test.boom": boom, "test.never": lambda: events.append("never")},
        )

        with pytest.raises(RuntimeError, match="hook failed"):
            agent.run("go")

        assert events == ["loop"]

    def test_a_hook_runs_when_the_loop_raised_and_the_loop_error_wins(
        self, monkeypatch
    ):
        events: list[str] = []
        agent = _hooked(
            monkeypatch, events, {"test.after": lambda: events.append("hook")}
        )

        def failing(self: Any, *args: Any, **kwargs: Any) -> AgentResult:
            raise AgentError("loop failed")

        monkeypatch.setattr(PatternAgent, "_standard_run", failing)

        with pytest.raises(AgentError, match="loop failed"):
            agent.run("go")

        assert events == ["hook"]

    def test_the_stream_runs_the_hooks_after_its_last_chunk(self, monkeypatch):
        events: list[str] = []
        agent = _hooked(
            monkeypatch, events, {"test.after": lambda: events.append("hook")}
        )

        def stream(self: Any, *args: Any, **kwargs: Any):
            events.append("start")
            yield "a"
            events.append("end")
            yield "b"

        monkeypatch.setattr(PatternAgent, "_standard_run_stream", stream)

        assert list(agent.run_stream("go")) == ["a", "b"]
        assert events == ["start", "end", "hook"]

    def test_a_file_with_no_hook_runs_nothing_after_the_loop(self, monkeypatch):
        events: list[str] = []
        agent = _hooked(monkeypatch, events, {})

        assert agent.run("go").answer == "ok"
        assert events == ["loop"]

    def test_a_name_that_builds_no_callable_is_no_hook(self, monkeypatch):
        monkeypatch.setitem(HANDLERS._objects, "test.none", lambda ctx, binding: None)
        agent = PatternAgent(
            _envelope(_user_doc([{"hook": "test.none", "at": "after_run"}])),
            config=runs._config(),
            llm_interface=runs.ScriptedModel(),
        )

        with pytest.raises(AgentError, match="is not a hook"):
            agent._after_run(agent._hook_context())

    def test_a_document_cannot_bind_a_handler(self):
        doc = _user_doc([])
        doc["body"]["handlers"] = []

        with pytest.raises(ExecutableDocumentError, match=r"body\.handlers"):
            _envelope(doc)

    def test_an_unknown_hook_name_fails_the_run_closed(self):
        agent = PatternAgent(
            _envelope(_user_doc([{"hook": "agents.nothing", "at": "after_run"}])),
            config=runs._config(),
            llm_interface=runs.ScriptedModel(),
        )

        with pytest.raises(Exception, match=r"agents\.nothing"):
            agent._after_run(agent._hook_context())


class TestAModelDocumentCannotBindAHook:
    def test_the_after_run_hook_of_the_shipped_file_is_refused_for_a_model_origin(self):
        doc = pf.load_document("orchestrator")

        envelope, result = load_executable(
            doc, origin="model", resolver=namespace_resolver()
        )
        lines = [e for e in result.errors if "body.run.hooks" in e]
        operator, report = load_executable(
            doc, origin="operator", resolver=namespace_resolver()
        )

        assert envelope is None and len(lines) == 1, result.errors
        assert "agents.raise_run_ending_error" in lines[0]
        assert operator is not None and report.is_valid, report.errors

    def test_the_hook_name_is_resolved_like_a_handler_name_at_load(self):
        doc = _user_doc([{"hook": "agents.nothing", "at": "after_run"}])
        doc["requires"]["handlers"] = list(doc["requires"]["handlers"])

        envelope, result = load_executable(
            doc, origin="operator", resolver=namespace_resolver()
        )

        assert envelope is None and any("agents.nothing" in e for e in result.errors)


class TestTheOrchestratorExecutableIsTheFile:
    def _exe(self):
        registry = ExecutableRegistry()
        registry.load_sources()
        return registry.get("orchestrator")

    def test_the_row_keeps_its_id_and_reads_its_objects_when_present(self):
        executable = self._exe()

        assert executable.template_identity
        assert set(executable.optional_callables) == {
            "tools",
            "worker_factory",
            "config",
        }
        assert list(executable.requires.callables) == []
        assert executable.requires.tools == "none"

    def test_the_hosts_worker_factory_reaches_the_packaged_class(self, monkeypatch):
        seen: list[Any] = []

        def fake_run(self: Any, task: str, initial_context: Any = None) -> AgentResult:
            seen.append((type(self), self.worker_factory))
            return AgentResult(answer="patched", status=Status.OK)

        from fsm_llm.core.names import NameRegistry
        from fsm_llm.engine.context import RunContext

        monkeypatch.setattr(OrchestratorAgent, "run", fake_run)
        registry: NameRegistry[Any] = NameRegistry("callables")
        registry.register("worker_factory", _worker)

        self._exe().run(
            {"task": "go"},
            context=RunContext(llm_interface=runs.ScriptedModel(), callables=registry),
        )

        assert seen == [(OrchestratorAgent, _worker)]
