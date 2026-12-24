"""Plan 51fde95b step 12.2: LLM usage on ``MetricSnapshot`` (read-only meter reads, never
``reset_usage``).
"""

from __future__ import annotations

from unittest import mock

from fsm_llm import LLMCallCounts, LLMUsage
from fsm_llm.testing import MockLLM2Interface
from fsm_llm_monitor.instance_manager.managed import (
    ManagedFSM,
    api_usage,
)
from tests.test_fsm_llm_monitor.support import _manager


def _usage(calls: int = 1, tokens: int = 10, kind: str = "complete") -> LLMUsage:
    counts = LLMCallCounts(
        calls=calls,
        errors=1,
        usage_missing=2,
        prompt_tokens=tokens - 1,
        completion_tokens=1,
        total_tokens=tokens,
    )
    return LLMUsage(**counts.model_dump(), by_kind={kind: counts})


class _Meter:
    """An interface double with a meter; counts what the monitor does to it."""

    def __init__(self, usage: LLMUsage) -> None:
        self._usage, self.reads, self.resets = usage, 0, 0

    def usage(self) -> LLMUsage:
        self.reads += 1
        return self._usage

    def reset_usage(self) -> LLMUsage:
        self.resets += 1
        return self._usage


def _api(llm) -> mock.MagicMock:
    api = mock.MagicMock()
    api.get_llm_interface.return_value = llm
    api.list_active_conversations.return_value = []
    return api


def _with_fsm(mgr, instance_id: str, llm) -> mock.MagicMock:
    api = _api(llm)
    mgr._instances[instance_id] = ManagedFSM(instance_id=instance_id, api=api)
    return api


class TestUsageHelpers:
    def test_an_interface_without_usage_reports_none(self):
        assert api_usage(_api(MockLLM2Interface())) is None
        assert api_usage(_api(object())) is None

    def test_a_usage_that_is_not_a_usage_or_raises_reports_none(self):
        class Raises:
            def usage(self):
                raise RuntimeError("no")

        assert api_usage(_api(mock.MagicMock())) is None
        assert api_usage(_api(Raises())) is None


class TestTheTotalOnTheMetrics:
    def test_an_interface_that_fails_leaves_the_others_counted(self):
        mgr = _manager()
        _with_fsm(mgr, "f1", mock.MagicMock())
        _with_fsm(mgr, "f2", _Meter(_usage(2, 20)))
        usage = mgr.get_metrics().usage
        assert usage is not None and usage.calls == 2
