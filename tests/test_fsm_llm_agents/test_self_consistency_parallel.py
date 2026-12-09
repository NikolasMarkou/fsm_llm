"""Parallel sampling of SelfConsistencyAgent: a ``parallel`` state of the graph ``patterns/self_consistency.json``.

The fan-out is the engine's (``aoffload_all``, plan e2f26d0e step 10.1). Parallel sampling must be
deterministic and identical to serial: the join record holds the samples in sample-index order whatever
the completion order. ``take_sample`` (the body of the private ``self_consistency_sample`` primitive) is
replaced by a double here; its own behavior is in ``test_self_consistency.py``.
"""

from __future__ import annotations

import contextvars
import threading

import pytest

from fsm_llm.agents import AgentConfig, SelfConsistencyAgent
from fsm_llm.core.definitions import AgentError
from fsm_llm.testing import PromptGroundedLLM

_TAKE = "fsm_llm.agents.pattern_primitives.take_sample"


def _make_agent(num_samples, max_workers):
    return SelfConsistencyAgent(
        config=AgentConfig(model="mock/model"),
        num_samples=num_samples,
        max_workers=max_workers,
        llm_interface=PromptGroundedLLM(),
    )


def _answer_encodes_temperature(monkeypatch):
    """Make the sample deterministic: the answer encodes the temperature."""
    monkeypatch.setattr(
        _TAKE, lambda context, **_kw: {"sample": f"t{context['temperature']:.4f}"}
    )


class TestParallelSelfConsistency:
    def test_max_workers_validation(self):
        with pytest.raises(AgentError):
            SelfConsistencyAgent(num_samples=3, max_workers=0)

    def test_max_workers_has_an_upper_bound(self):
        with pytest.raises(AgentError):
            SelfConsistencyAgent(num_samples=3, max_workers=33)

    def test_default_is_serial(self):
        agent = _make_agent(3, 1)
        assert agent.max_workers == 1

    def test_parallel_matches_serial(self, monkeypatch):
        _answer_encodes_temperature(monkeypatch)
        r_serial = _make_agent(5, 1).run("q")
        r_parallel = _make_agent(5, 4).run("q")

        # Samples assembled in identical (index) order, so the aggregation is the same.
        assert r_serial.final_context["samples"] == r_parallel.final_context["samples"]
        assert r_serial.answer == r_parallel.answer

    def test_parallel_runs_all_samples(self, monkeypatch):
        _answer_encodes_temperature(monkeypatch)
        result = _make_agent(6, 3).run("q")
        assert len(result.final_context["samples"]) == 6

    def test_parallel_actually_concurrent(self, monkeypatch):
        """Two samples are in flight together when max_workers > 1: a two-party Barrier is passed
        only when both branches wait at once (a serial fan-out times it out)."""
        barrier = threading.Barrier(2, timeout=5)
        passed: list[int] = []

        def fake(context, **_kw):
            barrier.wait()  # BrokenBarrierError (a failed sample) when the other branch never comes
            passed.append(1)
            return {"sample": "ans"}

        monkeypatch.setattr(_TAKE, fake)
        result = _make_agent(2, 2).run("q")

        assert len(passed) == 2
        assert result.final_context["samples"] == ["ans", "ans"]

    def test_serial_never_overlaps(self, monkeypatch):
        active = {"now": 0, "max": 0}
        lock = threading.Lock()

        def fake(context, **_kw):
            with lock:
                active["now"] += 1
                active["max"] = max(active["max"], active["now"])
            with lock:
                active["now"] -= 1
            return {"sample": "ans"}

        monkeypatch.setattr(_TAKE, fake)
        _make_agent(4, 1).run("q")
        assert active["max"] == 1

    def test_parallel_drops_failed_samples(self, monkeypatch):
        def fake(context, **_kw):
            if context["temperature"] < 0.7:
                raise RuntimeError("boom")
            return {"sample": "ok"}

        monkeypatch.setattr(_TAKE, fake)
        result = _make_agent(5, 5).run("q")
        # Some samples dropped, but survivors aggregate fine.
        assert result.success
        assert result.final_context["samples"]
        assert all(s == "ok" for s in result.final_context["samples"])
        assert len(result.final_context["samples"]) < 5

    def test_every_sample_failing_is_an_agent_error(self, monkeypatch):
        def fake(context, **_kw):
            raise RuntimeError("boom")

        monkeypatch.setattr(_TAKE, fake)
        with pytest.raises(AgentError, match="All samples failed"):
            _make_agent(3, 3).run("q")


class TestParallelContextAndBudget:
    """A branch runs in a copy of the caller's context and starts nothing after the clock ran out."""

    def test_caller_contextvar_is_visible_in_every_worker(self, monkeypatch):
        marker: contextvars.ContextVar[str] = contextvars.ContextVar(
            "sc_marker", default="unset"
        )
        monkeypatch.setattr(_TAKE, lambda context, **_kw: {"sample": marker.get()})
        token = marker.set("caller")
        try:
            result = _make_agent(4, 4).run("q")
        finally:
            marker.reset(token)
        assert result.final_context["samples"] == ["caller"] * 4

    def test_a_spent_clock_before_any_sample_raises(self):
        from fsm_llm.agents.exceptions import AgentTimeoutError
        from fsm_llm.agents.run_guards import RunEndingErrorHolder
        from fsm_llm.agents.self_consistency_steps import take_sample

        holder = RunEndingErrorHolder()
        started = []
        with pytest.raises(AgentTimeoutError):
            take_sample(
                {"task": "q", "temperature": 0.5},
                create_api=lambda fsm: started.append(fsm),
                seed={},
                deadline=0.0,
                timeout_seconds=0.1,
                holder=holder,
            )
        assert started == []
        assert isinstance(holder.error, AgentTimeoutError)

    def test_a_timeout_in_a_sample_ends_the_run(self, monkeypatch):
        """The clock check of a sample is a run-ending error, not a dropped sample."""
        from fsm_llm.agents.exceptions import AgentTimeoutError

        agent = SelfConsistencyAgent(
            config=AgentConfig(model="mock/model", timeout_seconds=1e-9),
            num_samples=4,
            max_workers=2,
            llm_interface=PromptGroundedLLM(),
        )
        with pytest.raises(AgentTimeoutError):
            agent.run("q")


class TestLargeSamples:
    """Plan e2f26d0e completion fix 9.4a: samples whose joined size passed the cap of a merged
    return (1,000,000 characters) ended the run as "All samples failed"."""

    def test_three_samples_of_400000_characters_are_voted_on_but_the_run_is_truncated(
        self, monkeypatch
    ):
        monkeypatch.setattr(
            _TAKE, lambda context, **_kw: {"sample": "s" * 400_000 + "\nAnswer: 42"}
        )
        result = _make_agent(3, 3).run("q")

        assert len(result.final_context["samples"]) == 3
        assert "Answer: 42" in result.answer  # the end of a cut sample stays
        # the answer the engine cut in the middle is no ok answer (step 9.5, D-053)
        assert not result.success
        assert result.stop_reason == "truncated"
        assert result.final_context["answer_truncated"] is True

    def test_three_samples_that_fit_the_cap_whole_are_an_ok_answer(self, monkeypatch):
        text = "s" * 300_000 + "\nAnswer: 42"
        monkeypatch.setattr(_TAKE, lambda context, **_kw: {"sample": text})
        result = _make_agent(3, 3).run("q")

        assert result.success
        assert result.answer == text
        assert result.final_context["answer_truncated"] is False

    def test_sixty_four_long_samples_are_not_an_ok_answer(self, monkeypatch):
        text = ("Reasoning line. " * 1250) + "\nAnswer: 42"  # about 20,000 characters
        monkeypatch.setattr(_TAKE, lambda context, **_kw: {"sample": text})
        result = _make_agent(64, 8).run("q")

        assert not result.success and result.stop_reason == "truncated"
        assert result.answer.rstrip().endswith("Answer: 42")
