"""What a pattern document says of a run when no ``Agent`` judges it.

The engine runs the instantiated document as a plain graph executable: no verdict, no
upkeep between the steps. ``Agent`` only builds the definition and its private tools.
"""

from __future__ import annotations

import time
from typing import Any

import pytest
from pydantic import BaseModel

from fsm_llm import API
from fsm_llm.agents import Agent, ToolRegistry
from fsm_llm.agents.run_guards import RunScope
from fsm_llm.core.codes import Status
from fsm_llm.core.definitions import (
    CompletionResponse,
    FSMDefinition,
    ModelToolCall,
    definition_digest,
)
from fsm_llm.core.results import RunResult
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.executables.adapters import FsmInstance, GraphExecutable
from fsm_llm.engine.kinds.primitives import NoTargets
from fsm_llm.engine.kinds.targets import ResolvedTarget
from fsm_llm.testing import ScriptedLLM
from tests import pattern_runs as runs


def _plain(agent: Agent, llm: Any) -> tuple[str, str | None]:
    """``(status, reason)`` the document itself gives the run of *agent*."""
    scope = RunScope(task="q", deadline=time.monotonic() + 60)
    plan = agent._for_attempt(scope)._prepare_run("q", None)
    instance = FsmInstance(
        GraphExecutable(agent.envelope),
        plan.definition,
        plan.record,
        definition_digest(plan.definition),
    )
    result = instance.run(
        {"task": "q"},
        context=RunContext(
            llm_interface=llm, tools=plan.graph_kwargs.get("tools"), max_steps=60
        ),
        seed=plan.seed,
    )
    return result.status.value, result.reason and result.reason.value


def _agrees(agent: Agent, llm: Any) -> str:
    """The one status the document and ``Agent`` give the same run."""
    status, _ = _plain(agent, llm)
    assert status == agent.run("q").status.value
    return status


def _vote(monkeypatch, *samples: str | Exception, aggregate: Any = None) -> str:
    """The status of a ``self_consistency`` run whose samples are *samples*."""

    def take(context, **_kw):
        sample = samples[round((context["temperature"] - 0.5) * 2)]
        if isinstance(sample, Exception):
            raise sample
        return {"sample": sample}

    monkeypatch.setattr("fsm_llm.agents.pattern_primitives.take_sample", take)
    llm = ScriptedLLM()
    extra = {} if aggregate is None else {"aggregation_fn": aggregate}
    agent = Agent("self_consistency", num_samples=2, llm_interface=llm, **extra)
    return _agrees(agent, llm)


class TestSelfConsistency:
    def test_a_vote_with_an_answer_is_ok(self, monkeypatch):
        assert _vote(monkeypatch, "Paris", RuntimeError("one is lost")) == "ok"

    def test_no_sample_at_all_is_a_failed_run(self, monkeypatch):
        lost = RuntimeError("lost")
        assert _vote(monkeypatch, lost, lost) == "failed"

    @pytest.mark.parametrize("answer", ["", "  \n", None, 7])
    def test_an_empty_or_bad_aggregate_is_a_failed_run(self, monkeypatch, answer):
        status = _vote(monkeypatch, "a", "b", aggregate=lambda samples: answer)
        assert status == "failed"

    def test_the_failed_vote_gives_the_run_its_reason(self, monkeypatch):
        def broken(samples):
            raise RuntimeError("no vote")

        monkeypatch.setattr(
            "fsm_llm.agents.pattern_primitives.take_sample",
            lambda context, **_kw: {"sample": "a"},
        )
        llm = ScriptedLLM()
        agent = Agent(
            "self_consistency", num_samples=2, llm_interface=llm, aggregation_fn=broken
        )
        assert _plain(agent, llm) == ("failed", "unexpected_error")


def _final(text: str, **kw: Any) -> CompletionResponse:
    return CompletionResponse(kind="final", text=text, **kw)


def _call() -> CompletionResponse:
    call = ModelToolCall(id="c1", name="search", arguments={"query": "x"})
    return CompletionResponse(kind="calls", calls=(call,))


class TestNativeFunctionCalling:
    @staticmethod
    def _status(*replies: CompletionResponse, **settings: Any) -> str:
        tools = ToolRegistry().register_function(
            lambda query: "found", name="search", description="Search"
        )

        def llm() -> ScriptedLLM:
            return ScriptedLLM(list(replies))

        plain = Agent("native_fc", tools, llm_interface=(first := llm()), **settings)
        status, _ = _plain(plain, first)
        agent = Agent("native_fc", tools, llm_interface=llm(), **settings)
        assert status == agent.run("q").status.value
        return status

    def test_an_answer_is_ok(self):
        assert self._status(_final("Paris")) == "ok"

    def test_a_blank_answer_and_a_malformed_turn_are_failed_runs(self):
        assert self._status(_final("  ")) == "failed"
        assert self._status(CompletionResponse(kind="malformed")) == "failed"

    def test_an_answer_cut_at_max_tokens_is_a_failed_run(self):
        assert self._status(_final("Par", finish_reason="length")) == "failed"

    def test_a_whole_forced_turn_after_a_cut_answer_is_ok(self):
        cut = _final("Par", finish_reason="length")
        assert self._status(cut, _call(), force_final_tool="search") == "ok"

    def test_a_spent_turn_budget_is_an_aborted_run(self):
        assert self._status(_call(), _call(), max_iterations=2) == "aborted"


class _Cut(runs.ScriptedModel):
    """Every reply and every extracted answer is cut off at ``max_tokens``."""

    def generate_response(self, request):
        return super().generate_response(request).model_copy(update={"truncated": True})

    def extract_field(self, request):
        found = super().extract_field(request)
        cut = request.field_name in (
            "attempt_result",
            "chain_step_result",
            "draft_output",
            "generated_output",
        )
        return found.model_copy(update={"truncated": cut})


class _CutOnce(runs.ScriptedModel):
    """Ask *nth* of one field was cut off; every reply is whole."""

    def __init__(self, field: str, nth: int = 1) -> None:
        super().__init__()
        self.field, self.nth = field, nth

    def extract_field(self, request):
        found = super().extract_field(request)
        cut = request.field_name == self.field and self.counts[self.field] == self.nth
        return found.model_copy(update={"truncated": cut})


class _OnePattern(NoTargets):
    """The document of one agent as a ``call`` target, beside its private tools."""

    def __init__(self, definition: Any) -> None:
        self.definition = definition

    def resolve_target(self, target_id: str, *, conversation_id: str | None = None):
        if target_id != "the.pattern":
            return None
        return ResolvedTarget(self.definition, "template", "instance")


def _called(agent: Agent, llm: Any) -> tuple[str, str | None]:
    """``(status, reason)`` on the record of a ``call`` state that runs the document."""
    scope = RunScope(task=runs._TASK, deadline=time.monotonic() + 60)
    plan = agent._for_attempt(scope)._prepare_run(runs._TASK, None)
    # a call hands over no internal key and no trace
    seed = {k: v for k, v in plan.seed.items() if k[0] != "_" and k != "agent_trace"}
    seed["task"] = runs._TASK
    ended = {"in": [{"var": "call_result.status"}, ["ok", "failed", "aborted"]]}
    parent = {
        "name": "parent",
        "description": "calls the document",
        "initial_state": "work",
        "states": {
            "work": {
                "id": "work",
                "description": "call it",
                "call": {
                    "target": "the.pattern",
                    "inputs": {name: {"var": name} for name in seed},
                    "on_failure": "done",
                    "max_steps": 60,
                },
                "transitions": [
                    {
                        "target_state": "done",
                        "description": "it ended",
                        "conditions": [{"description": "ended", "logic": ended}],
                    }
                ],
            },
            "done": {"id": "done", "description": "over"},
        },
    }
    # nor may a call set a handler-only key: the document binds the default itself
    document = plan.definition.model_dump(mode="json", exclude_none=True)
    first = document["states"][document["initial_state"]]
    first["set"] = {
        **{k: {"var": [k, v]} for k, v in seed.items() if k != "task"},
        **first.get("set", {}),
    }
    targets = _OnePattern(FSMDefinition.model_validate(document))
    api = API.from_definition(
        parent, llm_interface=llm, tools=plan.graph_kwargs.get("tools"), targets=targets
    )
    try:
        cid, _ = api.start_conversation(seed)
        api.run_until_terminal(cid, max_steps=80)
        record = api.get_data(cid)["call_result"]
    finally:
        api.close()
    return record["status"], record["reason"]


def _react(name: str, **settings: Any) -> Any:
    return lambda llm: Agent(name, runs._tools(), llm_interface=llm, **settings)


class _Schema(BaseModel):
    answer: str


_BUILDS = {
    **{
        name: runs.agent_cases()[name].build
        for name in (
            "adapt",
            "adapt_one_level",
            "debate",
            "evaluator_optimizer",
            "maker_checker",
            "orchestrator",
            "plan_execute",
            "prompt_chain",
            "prompt_chain_ungated",
            "rewoo",
        )
    },
    "react": _react("react"),
    "react_schema": _react("react", output_schema=_Schema),
    "react_spent": _react("react", max_iterations=1),
    "react_schema_spent": _react("react", output_schema=_Schema, max_iterations=2),
    "parallel_react": _react("parallel_react"),
    "parallel_react_schema": _react("parallel_react", output_schema=_Schema),
    "reflexion": _react("reflexion"),
    "verified_react": lambda llm: runs._verified_on_agent(llm, accept_from=1),
}


@pytest.mark.parametrize("name", sorted(_BUILDS))
def test_a_failed_run_of_a_document_is_a_failure_for_a_plain_call(name):
    """No ``Agent`` judges it: the record of the call says what ``Agent`` says of the run."""
    build = _BUILDS[name]
    status, reason = _called(build(first := _Cut()), first)
    judged = build(_Cut()).run(runs._TASK)
    assert status in ("failed", "aborted")
    assert (status, reason) == (
        judged.status.value,
        judged.reason and judged.reason.value,
    )


@pytest.mark.parametrize(
    "name",
    [
        "debate",
        "evaluator_optimizer",
        "maker_checker",
        "plan_execute",
        "prompt_chain",
        "react",
        "react_schema",
        "rewoo",
    ],
)
def test_a_whole_run_of_a_document_is_ok_for_a_plain_call(name):
    build = _BUILDS[name]
    llm = runs.ScriptedModel()
    assert _called(build(llm), llm) == ("ok", None)


def test_a_cut_plan_does_not_fail_the_work_that_was_done_and_told_whole():
    def build(llm):
        return Agent(
            "orchestrator",
            worker_factory=lambda subtask: RunResult(status=Status.OK, answer="done"),
            llm_interface=llm,
        )

    assert _called(build(llm := _CutOnce("subtasks")), llm) == ("ok", None)
    assert (
        build(_CutOnce("subtasks")).run(runs._TASK).detail["stop_reason"] == "evidence"
    )


@pytest.mark.parametrize(
    ("name", "field", "nth"),
    [
        ("debate", "proposition", 2),
        ("debate", "consensus_reached", 2),
        ("maker_checker", "draft_output", 1),
        ("evaluator_optimizer", "generated_output", 1),
        ("prompt_chain", "chain_step_result", 2),
        ("react", "should_terminate", 2),
    ],
)
def test_a_cut_of_what_the_answer_rests_on_is_truncated(name, field, nth):
    build = _BUILDS[name]
    assert _called(build(llm := _CutOnce(field, nth)), llm) == ("failed", None)
    result = build(_CutOnce(field, nth)).run(runs._TASK)
    assert (result.status.value, result.detail["stop_reason"]) == (
        "failed",
        "truncated",
    )


@pytest.mark.parametrize(
    ("name", "field", "nth"),
    [
        ("debate", "proposition", 1),
        ("debate", "critique", 2),
        ("react", "tool_input", 1),
        ("reflexion", "evaluation_feedback", 1),
        ("reflexion", "reflection", 1),
    ],
)
def test_a_cut_of_what_was_replaced_or_only_noted_fails_nothing(name, field, nth):
    result = _BUILDS[name](_CutOnce(field, nth)).run(runs._TASK)
    assert (result.status.value, result.detail["stop_reason"]) == ("ok", "answered")


@pytest.mark.parametrize(
    ("name", "field"),
    [
        ("evaluator_optimizer", "generated_output"),
        ("maker_checker", "draft_output"),
        ("prompt_chain", "chain_step_result"),
        ("debate", "proposition"),
    ],
)
def test_a_blank_artifact_is_no_result(name, field):
    class Blank(runs.ScriptedModel):
        def extract_field(self, request):
            found = super().extract_field(request)
            return (
                found.model_copy(update={"value": " \n"})
                if request.field_name == field
                else found
            )

    build = _BUILDS[name]
    assert _called(build(llm := Blank()), llm) == ("failed", None)
    assert build(Blank()).run(runs._TASK).detail["stop_reason"] == "no_result"
