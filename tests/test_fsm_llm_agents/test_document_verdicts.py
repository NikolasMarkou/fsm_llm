"""What a pattern document says of a run when no ``Agent`` judges it.

The engine runs the instantiated document as a plain graph executable: no verdict, no
upkeep between the steps. ``Agent`` only builds the definition and its private tools.
"""

from __future__ import annotations

import time
from typing import Any

import pytest

from fsm_llm.agents import Agent, ToolRegistry
from fsm_llm.agents.run_guards import RunScope
from fsm_llm.core.definitions import (
    CompletionResponse,
    ModelToolCall,
    definition_digest,
)
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.executables.adapters import FsmInstance, GraphExecutable
from fsm_llm.testing import ScriptedLLM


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

    def test_a_spent_turn_budget_is_an_aborted_run(self):
        assert self._status(_call(), _call(), max_iterations=2) == "aborted"
