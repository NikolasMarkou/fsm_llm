"""The file-backed ``evaluator_optimizer`` (plan a555dcfe step 18, D-029; plan 791517ca step 6).

``evaluator_optimizer agent`` is thin on ``Agent``: the machine is the graph template
``patterns/evaluator_optimizer.json`` and it binds no handler. The host's evaluator is a
tool of the agent's registry that the option ``evaluator`` names (``agents.host_tools``): a graph run
offers it, alone, as ONE tool, applied by the ``call`` state ``evaluate`` and by nothing else. ``TestTheModelCannotReachTheEvaluator`` pins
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

from fsm_llm.agents import Agent, ToolRegistry, host_tools
from fsm_llm.agents import pattern_files as pf
from fsm_llm.agents.constants import ContextKeys
from fsm_llm.agents.definitions import EvaluationResult
from fsm_llm.agents.pattern_graph import graph_api_kwargs
from fsm_llm.core.definitions import AgentError
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.engine.kinds.call_records import MAX_RETURN_VALUE_CHARS
from tests import pattern_runs as runs
from tests.agent_reads import fsm_for_run, tool_calls
from tests.host_tools_support import EVALUATOR, evaluator_tools, with_evaluator
from tests.wave2_frozen import WaveModel

TOOL = EVALUATOR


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
            return "passed"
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


def _agent(**kw: Any) -> Agent:
    return Agent(
        "evaluator_optimizer",
        **with_evaluator(kw.pop("evaluation_fn", _pass)),
        **kw.pop("config", runs._config()),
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
    agent = Agent(
        "evaluator_optimizer",
        **with_evaluator(judge),
        model="mock-model",
        max_iterations=max_iterations,
        llm_interface=model,
        **kw,
    )
    return agent.run("Find the thing", initial), model


def _sent(model: WaveModel) -> str:
    """Everything the model was sent, as one text."""
    return json.dumps(model.log, default=str)


class TestEvaluatorOptimizerIsAPatternAgent:
    def test_a_cap_below_zero_or_not_an_int_is_refused(self, subtests):
        for bad in [-1, True, "3", 1.5]:
            with subtests.test(bad=bad):
                with pytest.raises(Exception, match="max_refinements"):
                    Agent(
                        "evaluator_optimizer",
                        **with_evaluator(_pass),
                        max_refinements=bad,
                    )

    def test_hitl_is_refused_the_pattern_has_no_hitl_path(self):
        with pytest.raises(TypeError, match="Agent does not accept"):
            Agent("evaluator_optimizer", **with_evaluator(_pass), hitl=runs._hitl())

    def test_the_file_defaults_are_the_defaults_of_the_package(self):
        options = pf.load_envelope("evaluator_optimizer").body.options

        assert options["max_refinements"] == 3
        assert options["evaluation_context_keys"] == []

    def test_one_state_calls_the_literal_tool_and_the_reply_cannot_see_the_record(self):
        states = fsm_for_run(_agent(), "t", None)["states"]

        calls = {name: s["call"] for name, s in states.items() if "call" in s}
        assert list(calls) == ["evaluate"]
        assert calls["evaluate"]["target"] == TOOL and "choose" not in calls["evaluate"]
        assert list(calls["evaluate"]["inputs"]) == ["output", "task"]
        assert "call_result" not in states["output"]["context_scope"]["read_keys"]


class TestTheEvaluatorIsANamedTool:
    """Plan 156336e1 step 5: the evaluator is a tool of the agent's registry that an option names."""

    def test_the_removed_evaluation_fn_keyword_is_refused_by_name(self):
        with pytest.raises(
            AgentError, match=r"takes no evaluation_fn.*evaluator='NAME'"
        ):
            Agent(
                "evaluator_optimizer",
                evaluation_fn=_pass,
                llm_interface=runs.ScriptedModel(),
            )

    def test_the_option_names_the_tool_and_only_that_tool_is_reachable(self):
        registry = evaluator_tools(_pass, name="judge")
        registry.register_function(lambda: "x", name="other", description="Other")
        agent = Agent(
            "evaluator_optimizer",
            tools=registry,
            evaluator="judge",
            llm_interface=runs.ScriptedModel(),
        )

        run_registry = graph_api_kwargs(agent)["tools"]

        assert [t.name for t in run_registry.list_tools()] == ["judge"]
        assert (
            fsm_for_run(agent, "t", None)["states"]["evaluate"]["call"]["target"]
            == "judge"
        )

    def test_a_dict_of_the_declared_fields_is_a_verdict(self):
        result, _ = _run(lambda output, context: {"passed": True, "feedback": "fine"})

        assert result.success and result.outputs[ContextKeys.EVALUATION_RESULT] == {
            "passed": True,
            "score": 0.0,
            "feedback": "fine",
            "criteria_met": [],
        }

    @pytest.mark.parametrize("tools", [None, ToolRegistry()], ids=["none", "empty"])
    def test_a_registry_that_lacks_the_named_tool_is_refused_at_construction(
        self, tools
    ):
        with pytest.raises(AgentError, match=r"applies the tools \['evaluator'\]"):
            Agent("evaluator_optimizer", tools, llm_interface=runs.ScriptedModel())

    @pytest.mark.parametrize("bad", ["", None, 3, ["evaluator"]])
    def test_an_evaluator_option_that_is_no_tool_name_is_refused(self, bad):
        with pytest.raises(Exception, match="evaluator"):
            Agent(
                "evaluator_optimizer",
                **with_evaluator(_pass),
                evaluator=bad,
                llm_interface=runs.ScriptedModel(),
            )

    def test_the_timeout_of_the_tool_itself_bounds_it_and_a_timeout_is_a_failed_verdict(
        self, stuck
    ):
        agent = Agent(
            "evaluator_optimizer",
            tools=evaluator_tools(stuck, timeout_seconds=0.1),
            model="mock-model",
            max_refinements=1,
            llm_interface=_model(),
        )

        result = agent.run("Find the thing")

        assert not result.success and result.detail["stop_reason"] == "forced_pass"
        entries = result.outputs[ContextKeys.AGENT_TRACE]
        assert [(e["passed"], e["score"]) for e in entries] == [(False, 0.0)] * 2

    def test_the_tool_of_the_host_keeps_its_own_timeout_over_the_handler_timeout(self):
        registry = evaluator_tools(_pass, timeout_seconds=7.0)
        agent = Agent(
            "evaluator_optimizer",
            tools=registry,
            handler_timeout=1.0,
            llm_interface=runs.ScriptedModel(),
        )

        assert graph_api_kwargs(agent)["tools"].get(TOOL).timeout_seconds == 7.0
        assert (
            registry.get(TOOL).timeout_seconds == 7.0
        )  # the host's own copy is untouched


class TestTheModelCannotReachTheEvaluator:
    """S1 of plan 791517ca: the evaluator is a tool, and no value a model returns can route to it."""

    @pytest.mark.parametrize(
        "verdicts", [("pass",), ("fail", "fail", "pass"), ("fail",), ("raise",)]
    )
    def test_no_request_names_the_tool_on_any_path(self, verdicts):
        judge = _Judge(*verdicts)

        result, model = _run(judge, max_refinements=2)

        assert TOOL not in _sent(model)
        assert tool_calls(result) == []
        assert [s["type"] for s in result.outputs["agent_trace"]] == [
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
        assert len(judge.calls) == 2 and tool_calls(result) == []
        assert result.outputs[ContextKeys.REFINEMENT_COUNT] == 1

    def test_the_registry_of_the_run_is_its_own_and_new_for_every_api(self):
        agent = _agent()

        first = graph_api_kwargs(agent)["tools"]
        second = graph_api_kwargs(agent)["tools"]

        assert first is not second and first is not agent.tools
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

        result = Agent(
            "react",
            registry,
            model="mock-model",
            max_iterations=4,
            llm_interface=runs.ScriptedModel(TOOL),
        ).run("Find the thing")

        assert len(judge.calls) == calls_of_the_optimizer and searched == []
        assert TOOL not in [c.tool_name for c in tool_calls(result)]
        assert [t.name for t in registry.list_tools()] == ["search"]

    def test_a_wrapping_pattern_that_also_runs_tools_is_refused(self):
        envelope = pf.load_envelope("evaluator_optimizer")
        with_tools = envelope.model_copy(
            update={
                "requires": envelope.requires.model_copy(update={"tools": "caller"})
            }
        )

        with pytest.raises(AgentError, match="model picks a tool"):
            host_tools.check_host_tools(
                with_tools, {"evaluator": TOOL}, evaluator_tools(_pass)
            )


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

        assert result.outputs["task"] == "Find the thing"
        assert result.outputs["limits"] == {"words": 5}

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
            Agent(
                "evaluator_optimizer",
                **with_evaluator(_pass),
                evaluation_context_keys=bad,
            )

    def test_a_refused_name_given_by_id_is_refused_too(self):
        with pytest.raises(AgentError, match="evaluation_context_keys"):
            Agent(
                pf.load_envelope("evaluator_optimizer"),
                options={"evaluation_context_keys": ["api_key"]},
                **with_evaluator(_pass),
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
        value = result.outputs["call_result"]["value"]

        assert result.success and value["passed"] is True
        size = len(json.dumps(value, ensure_ascii=False, separators=(",", ":")))
        assert size <= MAX_RETURN_VALUE_CHARS
        assert value["feedback"] == '"\\' * (len(value["feedback"]) // 2)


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


class TestTheVerdictIsBounded:
    """``_bounded_verdict`` ends for every verdict a host can return (review of step 9.1)."""

    def test_a_subclass_with_a_huge_extra_field_ends_the_run(self):
        def detailed(output: str, context: dict[str, Any]) -> EvaluationResult:
            return _Detailed(
                passed=True, score=1.0, feedback="fine", details={"log": "x" * 20_000}
            )

        result, _ = _returns(lambda: _run(detailed))

        assert result.success
        assert result.outputs["evaluation_result"] == {
            "passed": True,
            "score": 1.0,
            "feedback": "fine",
            "criteria_met": [],
        }

    @pytest.mark.parametrize(
        "fields",
        [
            {"feedback": "x" * 20_000},
            {"feedback": '"\\' * 20_000},
            {"criteria_met": ["c" * 20_000]},
            {"criteria_met": ["c" * 100] * 500},
            {"criteria_met": [""] * 200_000},
        ],
        ids=[
            "long",
            "escaped",
            "one-huge-criterion",
            "many-criteria",
            "empty-criteria",
        ],
    )
    def test_a_huge_verdict_is_cut_and_stays_the_verdict_it_was(self, fields):
        value = _returns(lambda: host_tools._verdict({"passed": True, **fields}))

        assert set(value) == _DECLARED and value["passed"] is True
        assert _size(value) <= MAX_RETURN_VALUE_CHARS

    @pytest.mark.parametrize(
        "fields",
        [
            {"feedback": {"log": "x" * 20_000}},
            {"feedback": ["x" * 100] * 1_000},
            {"feedback": 10**6_000},
            {"criteria_met": {str(n): "x" * 100 for n in range(1_000)}},
            {"criteria_met": "x" * 20_000},
            {"criteria_met": [10**6_000, {"a": "x" * 20_000}]},
            {"passed": "yes"},
            {"passed": 1},
        ],
        ids=[
            "dict",
            "list",
            "huge-int",
            "criteria-dict",
            "criteria-str",
            "criteria-not-text",
            "passed-text",
            "passed-int",
        ],
    )
    def test_a_value_of_the_wrong_type_is_a_failed_verdict(self, fields):
        value = _returns(lambda: host_tools._verdict({"passed": True, **fields}))

        assert set(value) == _DECLARED and value["passed"] is False
        assert value["feedback"].startswith("Evaluation error: ")
        assert _size(value) <= MAX_RETURN_VALUE_CHARS

    def test_a_score_that_is_no_finite_number_is_zero(self, subtests):
        for score in [float("nan"), float("inf"), float("-inf"), 10**400, "high", None]:
            with subtests.test(score=score):
                value = host_tools._verdict(_Loose(passed=False, score=score))

                assert value["score"] == 0.0 and _size(value) <= MAX_RETURN_VALUE_CHARS

    @pytest.mark.parametrize("returned", [True, "passed", None, [1], 3])
    def test_a_return_that_is_no_mapping_is_a_failed_verdict(self, returned):
        value = host_tools._verdict(returned)

        assert value["passed"] is False and value["score"] == 0.0

    def test_what_cannot_be_cut_to_size_is_the_pass_and_the_score(self, monkeypatch):
        monkeypatch.setattr(host_tools, "MAX_RETURN_VALUE_CHARS", 10)
        verdict = EvaluationResult(
            passed=True, score=0.5, feedback="f" * 100, criteria_met=["c"] * 100
        )

        value = _returns(lambda: host_tools._verdict(verdict))

        assert value == {
            "passed": True,
            "score": 0.5,
            "feedback": "",
            "criteria_met": [],
        }


@pytest.fixture
def stuck() -> Iterator[Callable[..., EvaluationResult]]:
    """An evaluator that passes, but only once the test is over."""
    release = threading.Event()

    def evaluate(output: str, context: dict[str, Any]) -> EvaluationResult:
        release.wait(5.0)
        return EvaluationResult(passed=True, score=1.0, feedback="too late")

    yield evaluate
    release.set()


class TestHandlerTimeoutLimitsTheEvaluator:
    """D-016 of plan 791517ca: a timed out evaluation is a failing verdict, like a raise."""

    # ``Agent`` has no ``handler_error_mode``: a graph has no handler (D-023 of plan f2de25c6), so the one
    # mode left is ``continue`` and it is not a keyword
    def test_a_slow_evaluator_is_a_failing_verdict(self, stuck):
        result, _ = _run(stuck, max_refinements=1, handler_timeout=0.1)

        assert not result.success and result.detail["stop_reason"] == "forced_pass"
        entries = result.outputs[ContextKeys.AGENT_TRACE]
        assert [(e["passed"], e["score"]) for e in entries] == [(False, 0.0)] * 2
        assert all("tool_timeout" in e["feedback"] for e in entries)

    def test_no_limit_and_a_limit_past_what_a_wait_takes_apply_the_verdict(
        self, subtests
    ):
        for limit in [None, float("inf"), 1e20, 10**400, 30]:
            with subtests.test(limit=limit):
                result, _ = _run(_pass, handler_timeout=limit)

                assert result.success and result.detail["stop_reason"] == "answered"

    def test_a_limit_that_is_no_positive_number_is_refused_at_construction(
        self, subtests
    ):
        for limit in [0, -1, float("nan"), True, "5"]:
            with subtests.test(limit=limit):
                with pytest.raises(AgentError, match="handler_timeout"):
                    _agent(handler_timeout=limit)


class TestDuplicateExtraKeysGivenById:
    def test_they_are_passed_once_as_the_class_passes_them(self):
        judge = _Judge("pass")

        result = Agent(
            pf.load_envelope("evaluator_optimizer"),
            **runs._config(),
            options={"evaluation_context_keys": ["audience", "audience"]},
            llm_interface=runs.ScriptedModel(),
            **with_evaluator(judge),
        ).run("the task", {"audience": "kids"})

        assert result.success
        assert judge.calls[0][1] == {"task": "the task", "audience": "kids"}


class TestTheRulesOfTheGraph:
    """The rules the removed handlers held (plan 791517ca step 6), on real runs."""

    def test_every_refinement_is_judged_once_and_counted(self):
        judge = _Judge("fail", "fail", "pass")

        result, _ = _run(judge, max_refinements=5)

        assert judge.outputs == ["gen-1", "gen-2", "gen-3"]
        assert result.answer == "gen-3" and result.success
        assert result.outputs[ContextKeys.AGENT_TRACE] == [
            {
                "type": "evaluation",
                "refinement_count": n,
                "passed": n == 2,
                "score": 0.5,
                "feedback": f"feedback-{n + 1}",
            }
            for n in range(3)
        ]
        assert result.outputs[ContextKeys.REFINEMENT_COUNT] == 2
        assert result.outputs[ContextKeys.ITERATION_COUNT] == 6
        assert type(result.outputs[ContextKeys.ITERATION_COUNT]) is int
        assert type(result.detail["iterations_used"]) is int
        # a genuine pass is never forced, and its feedback does not replace the last one
        assert ContextKeys.FORCED_STOP_REASON not in result.outputs
        assert result.outputs[ContextKeys.REFINEMENT_FEEDBACK] == "feedback-2"

    def test_the_cap_forces_the_last_judged_output(self, subtests):
        for cap in [0, 1, 3]:
            with subtests.test(cap=cap):
                judge = _Judge("fail")

                result, _ = _run(judge, max_refinements=cap)

                assert judge.outputs == [f"gen-{n}" for n in range(1, cap + 2)]
                assert result.answer == f"gen-{cap + 1}"
                assert (
                    result.detail["stop_reason"] == "forced_pass" and not result.success
                )
                assert result.outputs[ContextKeys.REFINEMENT_COUNT] == cap
                assert result.outputs[ContextKeys.EVALUATION_PASSED] is True

    def test_the_turn_budget_forces_the_output_it_just_judged(self, subtests):
        for budget, evaluations in [(1, 1), (2, 1), (3, 2), (6, 3)]:
            with subtests.test(budget=budget, evaluations=evaluations):
                judge = _Judge("fail")

                result, _ = _run(judge, max_iterations=budget, max_refinements=99)

                assert len(judge.calls) == evaluations
                assert result.answer == f"gen-{evaluations}"
                assert result.detail["stop_reason"] == "forced_pass"
                assert result.outputs[ContextKeys.MAX_ITERATIONS_REACHED] is True

    @pytest.mark.parametrize("verdict", ["raise", "bad"])
    def test_a_broken_evaluator_is_a_failed_verdict_on_every_visit(self, verdict):
        judge = _Judge(verdict)

        result, _ = _run(judge, max_refinements=2)

        assert len(judge.calls) == 3 and result.detail["stop_reason"] == "forced_pass"
        entry = result.outputs[ContextKeys.AGENT_TRACE][-1]
        assert entry["passed"] is False and entry["score"] == 0.0
        assert entry["feedback"].startswith("Evaluation error: ")
        # a raise is a call the engine ends failed; a return that is no verdict is a failed verdict of an ok call
        expected = "failed" if verdict == "raise" else "ok"
        assert result.outputs["call_result"]["status"] == expected
        assert result.outputs[ContextKeys.EVALUATION_RESULT]["passed"] is False

    def test_a_refinement_that_produced_nothing_judges_the_old_output_again(self):
        judge = _Judge("fail", "pass")

        result, _ = _run(judge, model=_model(lambda n: "first" if n == 1 else None))

        assert judge.outputs == ["first", "first"] and result.answer == "first"
        assert ContextKeys.PREVIOUS_OUTPUT not in result.outputs

    def test_the_step_ceiling_holds_the_longest_run(self):
        result, _ = _run(_Judge("fail"), max_iterations=40, max_refinements=999)

        assert pf.load_envelope("evaluator_optimizer").body.agent_block.step_budget == 2
        assert result.outputs[ContextKeys.ITERATION_COUNT] == 40


class TestTheEvaluatorOptimizerExecutableIsTheFile:
    def _exe(self):
        registry = ExecutableRegistry()
        registry.load_sources()
        return registry.get("evaluator_optimizer")

    def test_the_row_keeps_its_id_and_requires_the_tools_that_hold_the_evaluator(self):
        executable = self._exe()

        assert executable.template_identity
        assert list(executable.requires.callables) == ["tools"]
        assert executable.requires.tools == "none"
        assert set(executable.optional_callables) == set()
        assert executable.impl == "fsm_llm.agents.agent.Agent"
