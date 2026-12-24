"""Parallel sampling of self_consistency agent: a ``parallel`` state of the graph ``patterns/self_consistency.json``.

The fan-out is the engine's (``aoffload_all``, plan e2f26d0e step 10.1). Parallel sampling must be
deterministic and identical to serial: the join record holds the samples in sample-index order whatever
the completion order. ``take_sample`` (the body of the private ``self_consistency_sample`` primitive) is
replaced by a double here; its own behavior is in ``test_self_consistency.py``.
"""

from __future__ import annotations

import pytest

from fsm_llm.agents import Agent
from fsm_llm.testing import PromptGroundedLLM

_TAKE = "fsm_llm.agents.pattern_primitives.take_sample"


def _make_agent(num_samples, max_workers):
    return Agent(
        "self_consistency",
        model="mock/model",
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
    def test_parallel_drops_failed_samples(self, monkeypatch):
        def fake(context, **_kw):
            if context["temperature"] < 0.7:
                raise RuntimeError("boom")
            return {"sample": "ok"}

        monkeypatch.setattr(_TAKE, fake)
        result = _make_agent(5, 5).run("q")
        # Some samples dropped, but survivors aggregate fine.
        assert result.success
        assert result.outputs["samples"]
        assert all(s == "ok" for s in result.outputs["samples"])
        assert len(result.outputs["samples"]) < 5

    def test_every_sample_failing_is_a_failed_run(self, monkeypatch):
        def fake(context, **_kw):
            raise RuntimeError("boom")

        monkeypatch.setattr(_TAKE, fake)
        result = _make_agent(3, 3).run("q")
        assert (result.status.value, result.detail["stop_reason"]) == (
            "failed",
            "no_result",
        )
        assert result.outputs["call_result"]["reason"] == "unexpected_error"


class TestParallelContextAndBudget:
    """A branch runs in a copy of the caller's context and starts nothing after the clock ran out."""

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


class TestLargeSamples:
    """Plan e2f26d0e completion fix 9.4a: samples whose joined size passed the cap of a merged
    return (1,000,000 characters) ended the run as "All samples failed"."""
