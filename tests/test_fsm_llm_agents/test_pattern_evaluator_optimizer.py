"""The file-backed ``evaluator_optimizer`` (plan a555dcfe step 18, D-029; plan 791517ca step 6).

``EvaluatorOptimizerAgent`` is thin on ``PatternAgent``: the machine is the graph template
``patterns/evaluator_optimizer.json`` and it binds no handler. The host's ``evaluation_fn`` is a
REQUIRED callable of the file that a graph run offers as ONE tool (``pattern_callables``), applied
by the ``call`` state ``evaluate`` and by nothing else. ``TestTheModelCannotReachTheEvaluator`` pins
that (S1 of the plan), ``TestWhatTheEvaluatorIsHanded`` what leaves the run, and
``TestTheRulesOfTheGraph`` the rules the removed handlers held, on real runs. Census rows: D1 (the
pattern has no HITL path: ``tools=`` and ``hitl=`` are refused at construction), D4 (the seed is per
run), D5 (the FSM and the request bytes are the file's: the graph golden holds the bytes).
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Iterator
from typing import Any

import pytest
from pydantic import Field

from fsm_llm.agents import (
    EvaluatorOptimizerAgent,
    ReactAgent,
    ToolRegistry,
    create_agent,
)
from fsm_llm.agents import pattern_callables as wrapper
from fsm_llm.agents import pattern_files as pf
from fsm_llm.agents.base import BaseAgent, accepts_tools
from fsm_llm.agents.constants import ContextKeys, Defaults
from fsm_llm.agents.definitions import AgentConfig, EvaluationResult
from fsm_llm.agents.pattern_agent import PatternAgent
from fsm_llm.agents.pattern_graph import graph_api_kwargs
from fsm_llm.core.definitions import AgentError
from fsm_llm.engine.context import RunCancelledError, RunContext
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.engine.kinds.call_records import MAX_RETURN_VALUE_CHARS
from tests import pattern_runs as runs
from tests.pattern_fsms import build_evalopt_fsm
from tests.pattern_runs import EvaluatorOptimizerOnAgent
from tests.wave2_frozen import WaveModel

#: The class the run rows build: the fixture ``evalopt_class`` sets it to the class and then to ``Agent``
#: through its adapter (plan f2de25c6 step 3.2), so every row that uses it runs on both.
_EVALOPT: Any = EvaluatorOptimizerAgent


@pytest.fixture(
    params=[EvaluatorOptimizerAgent, EvaluatorOptimizerOnAgent],
    ids=["class", "on_agent"],
)
def evalopt_class(request: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(f"{__name__}._EVALOPT", request.param)
    return request.param


TOOL = wrapper.EVALUATION_TOOL


def _pass(output: str, context: dict[str, Any]) -> EvaluationResult:
    return EvaluationResult(passed=True, score=1.0, feedback="ok")


def _fail(output: str, context: dict[str, Any]) -> EvaluationResult:
    return EvaluationResult(passed=False, score=0.1, feedback="no")


class _Judge:
    """A scripted evaluator: one verdict per call, the last one repeats; it records its calls."""

    def __init__(self, *verdicts: str) -> None:
        self.verdicts = verdicts or ("pass",)
        self.calls: list[tuple[Any, dict[str, Any]]] = []

    def __call__(self, output: str, context: dict[str, Any]) -> Any:
        self.calls.append((output, context))
        n = len(self.calls)
        verdict = self.verdicts[min(n, len(self.verdicts)) - 1]
        if verdict == "raise":
            raise RuntimeError("the verifier broke")
        if verdict == "bad":
            return {"passed": True}
        return EvaluationResult(
            passed=verdict == "pass", score=0.5, feedback=f"feedback-{n}"
        )

    @property
    def outputs(self) -> list[Any]:
        return [output for output, _ in self.calls]


def _model(output: Any = lambda n: f"gen-{n}", **answers: Any) -> WaveModel:
    return WaveModel(
        "search",
        answers={"generated_output": output, **answers},
        reply=lambda n: f"reply-{n}",
    )


def _agent(**kw: Any) -> EvaluatorOptimizerAgent:
    return EvaluatorOptimizerAgent(
        kw.pop("evaluation_fn", _pass),
        config=kw.pop("config", runs._config()),
        llm_interface=kw.pop("llm", runs.ScriptedModel()),
        **kw,
    )


def _run(
    judge: Any,
    *,
    model: WaveModel | None = None,
    max_iterations: int = 10,
    initial: dict[str, Any] | None = None,
    **kw: Any,
):
    """One real run over a scripted model: ``(result, model)``."""
    model = model or _model()
    agent = _EVALOPT(
        judge,
        config=AgentConfig(model="mock-model", max_iterations=max_iterations),
        llm_interface=model,
        **kw,
    )
    return agent.run("Find the thing", initial), model


def _sent(model: WaveModel) -> str:
    """Everything the model was sent, as one text."""
    return json.dumps(model.log, default=str)


class TestEvaluatorOptimizerIsAPatternAgent:
    def test_the_hierarchy_the_names_and_the_attributes_callers_read(self):
        assert EvaluatorOptimizerAgent.__mro__[:3] == (
            EvaluatorOptimizerAgent,
            PatternAgent,
            BaseAgent,
        )
        for name in ("run", "run_stream"):
            assert name not in vars(EvaluatorOptimizerAgent), name
        agent = _agent(max_refinements=4)
        assert agent.evaluation_fn is _pass and agent.max_refinements == 4
        assert agent.tools is None and agent._agent_type == "evaluator_optimizer"
        assert not accepts_tools(EvaluatorOptimizerAgent)
        made = create_agent("evaluator_optimizer", evaluation_fn=_pass)
        assert type(made) is EvaluatorOptimizerAgent

    @pytest.mark.parametrize("bad", [-1, True, "3", 1.5, None])
    def test_a_cap_below_zero_or_not_an_int_is_refused(self, bad):
        with pytest.raises(Exception, match="max_refinements"):
            EvaluatorOptimizerAgent(_pass, max_refinements=bad)

    @pytest.mark.parametrize("name", ["tools", "hitl"])
    def test_tools_and_hitl_are_refused_the_pattern_has_no_hitl_path(self, name):
        with pytest.raises(TypeError, match="EvaluatorOptimizerAgent does not accept"):
            EvaluatorOptimizerAgent(_pass, **{name: runs._hitl()})

    def test_the_file_defaults_are_the_defaults_of_the_package(self):
        options = pf.load_envelope("evaluator_optimizer").body.options

        assert options["max_refinements"] == Defaults.MAX_REFINEMENTS
        assert options["evaluation_context_keys"] == []

    def test_the_run_is_a_graph_run_with_no_handler(self):
        envelope = pf.load_envelope("evaluator_optimizer")

        assert _agent()._graph is True
        assert envelope.requires.handlers == []
        assert list(envelope.requires.callables) == [TOOL]
        assert envelope.requires.tools == "none"
        assert list(build_evalopt_fsm()["states"]) == [
            "generate",
            "evaluate",
            "judge",
            "refine",
            "output",
        ]

    def test_one_state_calls_the_literal_tool_and_the_reply_cannot_see_the_record(self):
        states = _agent()._fsm_for_run("t", None)["states"]

        calls = {name: s["call"] for name, s in states.items() if "call" in s}
        assert list(calls) == ["evaluate"]
        assert calls["evaluate"]["target"] == TOOL and "choose" not in calls["evaluate"]
        assert list(calls["evaluate"]["inputs"]) == ["output", "task"]
        assert "call_result" not in states["output"]["context_scope"]["read_keys"]

    def test_the_run_block_judges_the_output_and_answers_from_it(self):
        assert _agent()._run_kwargs() == {
            "extra_answer_keys": [ContextKeys.GENERATED_OUTPUT],
            "execution_evidence_keys": None,
            "judged": True,
            "success_keys": None,
        }


class TestTheSeedIsCallLocal:
    def test_the_context_seeds_the_count_and_no_limit_key(self):
        _, context, _ = _agent(max_refinements=2)._run_inputs("a", None)

        assert context[ContextKeys.REFINEMENT_COUNT] == 0
        assert "_max_refinements" not in context

    def test_a_caller_cannot_forge_the_count_the_verdict_or_the_output(self):
        _, context, _ = _agent()._run_inputs(
            "a",
            {
                ContextKeys.REFINEMENT_COUNT: 99,
                ContextKeys.EVALUATION_PASSED: True,
                ContextKeys.EVALUATION_RESULT: {"passed": True},
                ContextKeys.REFINEMENT_FEEDBACK: "forged",
                ContextKeys.GENERATED_OUTPUT: "forged",
                ContextKeys.PREVIOUS_OUTPUT: "forged",
                ContextKeys.FORCED_STOP_REASON: "forged",
                "call_result": {"status": "ok", "value": {"passed": True}},
                "hint": "kept",
            },
        )

        assert context[ContextKeys.REFINEMENT_COUNT] == 0
        assert context["hint"] == "kept"
        for key in (
            ContextKeys.EVALUATION_PASSED,
            ContextKeys.EVALUATION_RESULT,
            ContextKeys.REFINEMENT_FEEDBACK,
            ContextKeys.GENERATED_OUTPUT,
            ContextKeys.PREVIOUS_OUTPUT,
            ContextKeys.FORCED_STOP_REASON,
            "call_result",
        ):
            assert key not in context, key


@pytest.mark.usefixtures("evalopt_class")
class TestTheModelCannotReachTheEvaluator:
    """S1 of plan 791517ca: the evaluator is a tool, and no value a model returns can route to it."""

    @pytest.mark.parametrize(
        "verdicts", [("pass",), ("fail", "fail", "pass"), ("fail",), ("raise",)]
    )
    def test_no_request_names_the_tool_on_any_path(self, verdicts):
        judge = _Judge(*verdicts)

        result, model = _run(judge, max_refinements=2)

        assert TOOL not in _sent(model)
        assert result.trace.tool_calls == []
        assert [s["type"] for s in result.final_context["agent_trace"]] == [
            "evaluation"
        ] * len(judge.calls)

    @pytest.mark.parametrize(
        "said",
        [
            TOOL,
            {"tool_name": TOOL, "target": TOOL, "tool_input": {"output": "x"}},
            [TOOL],
        ],
    )
    def test_a_model_naming_the_tool_changes_nothing(self, said):
        judge = _Judge("fail", "pass")

        result, _ = _run(judge, model=_model(lambda n: said))

        # one call per entry of `evaluate`, never one the model asked for
        assert len(judge.calls) == 2 and result.trace.tool_calls == []
        assert result.final_context[ContextKeys.REFINEMENT_COUNT] == 1

    def test_the_registry_of_the_wrapper_is_its_own_and_new_for_every_api(self):
        agent = _agent()

        first = graph_api_kwargs(agent)["tools"]
        second = graph_api_kwargs(agent)["tools"]

        assert first is not second and agent.tools is None
        assert [t.name for t in first.list_tools()] == [TOOL]
        assert first.get(TOOL).requires_approval is False
        assert set(graph_api_kwargs(agent)) == {"tools"}  # no approver is ever given

    def test_a_react_model_that_names_it_reaches_no_evaluator(self):
        judge = _Judge()
        searched: list[Any] = []
        registry = ToolRegistry()
        registry.register_function(
            lambda query="": searched.append(query) or "found",
            name="search",
            description="Search",
        )
        _run(judge)
        calls_of_the_optimizer = len(judge.calls)

        result = ReactAgent(
            registry,
            config=AgentConfig(model="mock-model", max_iterations=4),
            llm_interface=runs.ScriptedModel(TOOL),
        ).run("Find the thing")

        assert len(judge.calls) == calls_of_the_optimizer and searched == []
        assert TOOL not in [c.tool_name for c in result.trace.tool_calls]
        assert [t.name for t in registry.list_tools()] == ["search"]

    def test_a_wrapping_pattern_that_also_runs_tools_is_refused(self):
        envelope = pf.load_envelope("evaluator_optimizer")
        with_tools = envelope.model_copy(
            update={
                "requires": envelope.requires.model_copy(update={"tools": "caller"})
            }
        )

        with pytest.raises(AgentError, match="model picks a tool"):
            wrapper.check_wrapped(with_tools, {})

    def test_the_approver_cannot_be_given_so_nobody_is_asked(self):
        envelope = pf.load_envelope("evaluator_optimizer")

        with pytest.raises(AgentError, match="approver"):
            PatternAgent(
                envelope,
                callables={TOOL: _pass},
                llm_interface=runs.ScriptedModel(),
                config=runs._config(),
                approver=runs._hitl(),
            ).run("t")

    @pytest.mark.parametrize("callables", [None, {TOOL: "not callable"}])
    def test_a_run_without_the_callable_is_refused(self, callables):
        with pytest.raises(AgentError, match=TOOL):
            PatternAgent(
                pf.load_envelope("evaluator_optimizer"),
                callables=callables,
                llm_interface=runs.ScriptedModel(),
                config=runs._config(),
            ).run("t")

    def test_another_callable_is_still_refused(self):
        with pytest.raises(AgentError, match="other_fn"):
            PatternAgent(
                pf.load_envelope("evaluator_optimizer"),
                callables={TOOL: _pass, "other_fn": _pass},
            )


@pytest.mark.usefixtures("evalopt_class")
class TestWhatTheEvaluatorIsHanded:
    def test_only_the_task_by_default(self):
        judge = _Judge("fail", "pass")

        _run(judge, initial={"audience": "kids"})

        assert [context for _, context in judge.calls] == [
            {"task": "Find the thing"}
        ] * 2

    def test_the_named_keys_that_have_a_value_beside_the_task(self):
        judge = _Judge()

        _run(
            judge,
            initial={"audience": "kids", "limits": {"words": 5}, "other": "no"},
            evaluation_context_keys=["audience", "limits", "absent", "audience"],
        )

        assert judge.calls[0][1] == {
            "task": "Find the thing",
            "audience": "kids",
            "limits": {"words": 5},
        }

    def test_a_secret_or_internal_entry_inside_a_named_value_is_dropped(self):
        judge = _Judge()

        _run(
            judge,
            initial={
                "cfg": {"api_key": "k", "_x": 1, "n": [{"password": "p", "m": 2}]}
            },
            evaluation_context_keys=["cfg"],
        )

        assert judge.calls[0][1]["cfg"] == {"n": [{"m": 2}]}

    def test_the_dict_is_a_copy(self):
        def meddling(output: str, context: dict[str, Any]) -> EvaluationResult:
            context["task"] = "changed"
            context["limits"]["words"] = 99
            return EvaluationResult(passed=True, score=1.0)

        result, _ = _run(
            meddling,
            initial={"limits": {"words": 5}},
            evaluation_context_keys=["limits"],
        )

        assert result.final_context["task"] == "Find the thing"
        assert result.final_context["limits"] == {"words": 5}

    def test_the_output_arrives_as_text(self):
        judge = _Judge()

        _run(judge, model=_model(lambda n: {"k": ["v"]}))

        assert isinstance(judge.outputs[0], str) and "v" in judge.outputs[0]

    @pytest.mark.parametrize(
        "bad",
        [
            ["_x"],
            ["__x"],
            ["system_x"],
            ["api_key"],
            ["password"],
            ["visits"],
            ["output"],
            ["task"],
            ["call_result"],
            ["a.b"],
            ["$each"],
            [""],
            [1],
            "audience",
            [f"k{i}" for i in range(63)],
        ],
    )
    def test_a_key_that_may_not_be_passed_is_refused_at_construction(self, bad):
        with pytest.raises(AgentError, match="evaluation_context_keys"):
            EvaluatorOptimizerAgent(_pass, evaluation_context_keys=bad)

    def test_a_refused_name_given_by_id_is_refused_too(self):
        with pytest.raises(AgentError, match="evaluation_context_keys"):
            PatternAgent(
                pf.load_envelope("evaluator_optimizer"),
                callables={TOOL: _pass},
                options={"evaluation_context_keys": ["api_key"]},
            )

    def test_a_huge_verdict_is_cut_and_stays_the_verdict_it_was(self):
        def verbose(output: str, context: dict[str, Any]) -> EvaluationResult:
            return EvaluationResult(
                passed=True,
                score=1.0,
                feedback='"\\' * 20_000,
                criteria_met=["c" * 100] * 500,
            )

        result, _ = _run(verbose)
        value = result.final_context["call_result"]["value"]

        assert result.success and value["passed"] is True
        size = len(json.dumps(value, ensure_ascii=False, separators=(",", ":")))
        assert size <= MAX_RETURN_VALUE_CHARS
        assert value["feedback"].endswith("[cut]")


def _returns(call: Callable[[], Any], seconds: float = 20.0) -> Any:
    """``call()`` on a daemon thread: a loop that does not end fails the row, never the suite."""
    done: list[tuple[bool, Any]] = []

    def work() -> None:
        try:
            done.append((True, call()))
        except BaseException as error:  # handed back to the test thread
            done.append((False, error))

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    thread.join(seconds)
    assert done, f"still running after {seconds}s"
    ok, value = done[0]
    if not ok:
        raise value
    return value


class _Detailed(EvaluationResult):
    """A host's subclass with fields the verdict of the run does not declare."""

    details: dict[str, Any] = Field(default_factory=dict)


class _Loose(EvaluationResult):
    """A host's subclass that widens the declared fields."""

    score: Any = 0.0
    feedback: Any = ""
    criteria_met: Any = Field(default_factory=list)


_DECLARED = set(EvaluationResult.model_fields)


def _size(value: Any) -> int:
    return len(
        json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    )


@pytest.mark.usefixtures("evalopt_class")
class TestTheVerdictIsBounded:
    """``_bounded_verdict`` ends for every verdict a host can return (review of step 9.1)."""

    def test_a_subclass_with_a_huge_extra_field_ends_the_run(self):
        def detailed(output: str, context: dict[str, Any]) -> EvaluationResult:
            return _Detailed(
                passed=True, score=1.0, feedback="fine", details={"log": "x" * 20_000}
            )

        result, _ = _returns(lambda: _run(detailed))

        assert result.success
        assert result.final_context["evaluation_result"] == {
            "passed": True,
            "score": 1.0,
            "feedback": "fine",
            "criteria_met": [],
        }

    @pytest.mark.parametrize(
        "fields",
        [
            {"feedback": {"log": "x" * 20_000}},
            {"feedback": ["x" * 100] * 1_000},
            {"feedback": 10**6_000},
            {"criteria_met": {str(n): "x" * 100 for n in range(1_000)}},
            {"criteria_met": "x" * 20_000},
            {"criteria_met": ["c" * 20_000]},
            {"criteria_met": [""] * 200_000},
            {"criteria_met": [10**6_000, {"a": "x" * 20_000}]},
        ],
        ids=[
            "dict",
            "list",
            "huge-int",
            "criteria-dict",
            "criteria-str",
            "one-huge-criterion",
            "many-criteria",
            "criteria-not-text",
        ],
    )
    def test_a_huge_or_non_text_value_is_cut(self, fields):
        value = _returns(
            lambda: wrapper._bounded_verdict(_Loose(passed=True, **fields))
        )

        assert set(value) == _DECLARED and value["passed"] is True
        assert _size(value) <= MAX_RETURN_VALUE_CHARS
        assert isinstance(value["feedback"], str)
        assert all(isinstance(entry, str) for entry in value["criteria_met"])

    @pytest.mark.parametrize(
        "score", [float("nan"), float("inf"), float("-inf"), 10**400, "high", None]
    )
    def test_a_score_that_is_no_finite_number_is_zero(self, score):
        value = wrapper._bounded_verdict(_Loose(passed=False, score=score))

        assert value["score"] == 0.0 and _size(value) <= MAX_RETURN_VALUE_CHARS

    def test_only_true_is_a_pass(self):
        verdict = EvaluationResult(passed=False)
        verdict.passed = "no"  # type: ignore[assignment]

        assert wrapper._bounded_verdict(verdict)["passed"] is False

    def test_what_cannot_be_cut_to_size_is_the_pass_and_the_score(self, monkeypatch):
        monkeypatch.setattr(wrapper, "MAX_RETURN_VALUE_CHARS", 10)
        verdict = EvaluationResult(
            passed=True, score=0.5, feedback="f" * 100, criteria_met=["c"] * 100
        )

        value = _returns(lambda: wrapper._bounded_verdict(verdict))

        assert value == {"passed": True, "score": 0.5}


@pytest.fixture
def stuck() -> Iterator[Callable[..., EvaluationResult]]:
    """An evaluator that passes, but only once the test is over."""
    release = threading.Event()

    def evaluate(output: str, context: dict[str, Any]) -> EvaluationResult:
        release.wait(5.0)
        return EvaluationResult(passed=True, score=1.0, feedback="too late")

    yield evaluate
    release.set()


@pytest.mark.usefixtures("evalopt_class")
class TestHandlerTimeoutLimitsTheEvaluator:
    """D-016 of plan 791517ca: a timed out evaluation is a failing verdict, like a raise."""

    @pytest.mark.parametrize("mode", ["continue", "raise"])
    def test_a_slow_evaluator_is_a_failing_verdict(self, stuck, mode, evalopt_class):
        if mode == "raise" and evalopt_class is not EvaluatorOptimizerAgent:
            pytest.skip(
                "Agent has no handler_error_mode: a graph has no handler (D-023)"
            )
        result, _ = _run(
            stuck, max_refinements=1, handler_timeout=0.1, handler_error_mode=mode
        )

        assert not result.success and result.stop_reason == "forced_pass"
        entries = result.final_context[ContextKeys.AGENT_TRACE]
        assert [(e["passed"], e["score"]) for e in entries] == [(False, 0.0)] * 2
        assert all("tool_timeout" in e["feedback"] for e in entries)

    @pytest.mark.parametrize("limit", [None, float("inf"), 1e20, 10**400, 30])
    def test_no_limit_and_a_limit_past_what_a_wait_takes_apply_the_verdict(self, limit):
        result, _ = _run(_pass, handler_timeout=limit)

        assert result.success and result.stop_reason == "answered"

    @pytest.mark.parametrize("limit", [0, -1, float("nan"), True, "5"])
    def test_a_limit_that_is_no_positive_number_is_refused_at_construction(self, limit):
        with pytest.raises(AgentError, match="handler_timeout"):
            _agent(handler_timeout=limit)


class TestDuplicateExtraKeysGivenById:
    def test_they_are_passed_once_as_the_class_passes_them(self):
        judge = _Judge("pass")

        result = PatternAgent(
            pf.load_envelope("evaluator_optimizer"),
            callables={TOOL: judge},
            options={"evaluation_context_keys": ["audience", "audience"]},
            config=runs._config(),
            llm_interface=runs.ScriptedModel(),
        ).run("the task", {"audience": "kids"})

        assert result.success
        assert judge.calls[0][1] == {"task": "the task", "audience": "kids"}


@pytest.mark.usefixtures("evalopt_class")
class TestTheRulesOfTheGraph:
    """The rules the removed handlers held (plan 791517ca step 6), on real runs."""

    def test_every_refinement_is_judged_once_and_counted(self):
        judge = _Judge("fail", "fail", "pass")

        result, _ = _run(judge, max_refinements=5)

        assert judge.outputs == ["gen-1", "gen-2", "gen-3"]
        assert result.answer == "gen-3" and result.success
        assert result.final_context[ContextKeys.AGENT_TRACE] == [
            {
                "type": "evaluation",
                "refinement_count": n,
                "passed": n == 2,
                "score": 0.5,
                "feedback": f"feedback-{n + 1}",
            }
            for n in range(3)
        ]
        assert result.final_context[ContextKeys.REFINEMENT_COUNT] == 2
        assert result.final_context[ContextKeys.ITERATION_COUNT] == 6
        assert type(result.final_context[ContextKeys.ITERATION_COUNT]) is int
        assert type(result.trace.total_iterations) is int
        # a genuine pass is never forced, and its feedback does not replace the last one
        assert ContextKeys.FORCED_STOP_REASON not in result.final_context
        assert result.final_context[ContextKeys.REFINEMENT_FEEDBACK] == "feedback-2"

    @pytest.mark.parametrize("cap", [0, 1, 3])
    def test_the_cap_forces_the_last_judged_output(self, cap):
        judge = _Judge("fail")

        result, _ = _run(judge, max_refinements=cap)

        assert judge.outputs == [f"gen-{n}" for n in range(1, cap + 2)]
        assert result.answer == f"gen-{cap + 1}"
        assert result.stop_reason.value == "forced_pass" and not result.success
        assert result.final_context[ContextKeys.REFINEMENT_COUNT] == cap
        assert result.final_context[ContextKeys.EVALUATION_PASSED] is True

    @pytest.mark.parametrize("budget,evaluations", [(1, 1), (2, 1), (3, 2), (6, 3)])
    def test_the_turn_budget_forces_the_output_it_just_judged(
        self, budget, evaluations
    ):
        judge = _Judge("fail")

        result, _ = _run(judge, max_iterations=budget, max_refinements=99)

        assert len(judge.calls) == evaluations
        assert result.answer == f"gen-{evaluations}"
        assert result.stop_reason.value == "forced_pass"
        assert result.final_context[ContextKeys.MAX_ITERATIONS_REACHED] is True

    @pytest.mark.parametrize("verdict", ["raise", "bad"])
    def test_a_broken_evaluator_is_a_failed_verdict_on_every_visit(self, verdict):
        judge = _Judge(verdict)

        result, _ = _run(judge, max_refinements=2)

        assert len(judge.calls) == 3 and result.stop_reason.value == "forced_pass"
        entry = result.final_context[ContextKeys.AGENT_TRACE][-1]
        assert entry["passed"] is False and entry["score"] == 0.0
        assert entry["feedback"].startswith("Evaluation error: ")
        assert result.final_context["call_result"]["status"] == "ok"

    def test_a_call_that_fails_in_the_engine_takes_the_failure_edge(self, monkeypatch):
        def broken(*args: Any) -> Any:
            raise RuntimeError("not a verdict at all")

        monkeypatch.setattr(wrapper, "run_evaluation_fn", broken)

        result, _ = _run(_pass, max_refinements=1)
        context = result.final_context

        assert result.stop_reason.value == "forced_pass" and not result.success
        assert context["call_result"]["status"] == "failed"
        assert context[ContextKeys.EVALUATION_RESULT]["passed"] is False
        assert context[ContextKeys.REFINEMENT_FEEDBACK] == (
            "Evaluation error: the evaluation did not complete (unexpected_error)"
        )

    def test_a_refinement_that_produced_nothing_judges_the_old_output_again(self):
        judge = _Judge("fail", "pass")

        result, _ = _run(judge, model=_model(lambda n: "first" if n == 1 else None))

        assert judge.outputs == ["first", "first"] and result.answer == "first"
        assert ContextKeys.PREVIOUS_OUTPUT not in result.final_context

    def test_the_step_ceiling_holds_the_longest_run(self):
        result, _ = _run(_Judge("fail"), max_iterations=40, max_refinements=999)

        assert pf.load_envelope("evaluator_optimizer").body.run.step_budget == 2
        assert result.final_context[ContextKeys.ITERATION_COUNT] == 40

    def test_a_cancel_during_an_evaluation_stops_the_run(self):
        model = _model()
        context = RunContext(llm_interface=model)
        calls: list[str] = []

        def cancelling(output: str, ctx: dict[str, Any]) -> EvaluationResult:
            calls.append(output)
            context.cancel.cancel()
            return EvaluationResult(passed=False, score=0.0, feedback="no")

        with pytest.raises(RunCancelledError):
            EvaluatorOptimizerAgent(cancelling, context=context).run("Find the thing")

        assert calls == ["gen-1"] and model.counts["generated_output"] == 1


class TestTheEvaluatorOptimizerExecutableIsTheFile:
    def _exe(self):
        registry = ExecutableRegistry()
        registry.load_sources()
        return registry.get("evaluator_optimizer")

    def test_the_row_keeps_its_id_and_requires_the_evaluator(self):
        executable = self._exe()

        assert executable.template_identity
        assert list(executable.requires.callables) == [TOOL]
        assert executable.requires.tools == "none"
        assert set(executable.optional_callables) == {"config"}
        assert executable.impl.endswith("EvaluatorOptimizerAgent")

    def test_the_file_is_in_the_shipped_order(self):
        assert "evaluator_optimizer" in pf.PATTERN_ORDER
