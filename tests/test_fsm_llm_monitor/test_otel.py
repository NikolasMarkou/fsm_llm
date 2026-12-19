from __future__ import annotations

"""Tests for fsm_llm.monitor.otel module."""

import sys
from types import ModuleType
from unittest.mock import MagicMock

import pytest

# --- OTEL mock setup ---
# opentelemetry is an optional dependency. We mock the entire package tree
# so tests run without it installed.


def _build_otel_mocks():
    """Build mock modules for the opentelemetry package tree."""
    trace_mod = ModuleType("opentelemetry.trace")
    trace_mod.StatusCode = MagicMock()
    trace_mod.StatusCode.ERROR = "ERROR"
    trace_mod.set_tracer_provider = MagicMock()
    trace_mod.get_tracer = MagicMock()
    trace_mod.set_span_in_context = MagicMock(return_value=MagicMock())

    sdk_trace_mod = ModuleType("opentelemetry.sdk.trace")
    sdk_trace_mod.TracerProvider = MagicMock

    export_mod = ModuleType("opentelemetry.sdk.trace.export")
    export_mod.BatchSpanProcessor = MagicMock()
    export_mod.ConsoleSpanExporter = MagicMock()

    context_mod = ModuleType("opentelemetry.context")
    context_mod.Context = MagicMock

    return {
        "opentelemetry": ModuleType("opentelemetry"),
        "opentelemetry.context": context_mod,
        "opentelemetry.trace": trace_mod,
        "opentelemetry.sdk": ModuleType("opentelemetry.sdk"),
        "opentelemetry.sdk.trace": sdk_trace_mod,
        "opentelemetry.sdk.trace.export": export_mod,
    }


@pytest.fixture(autouse=True)
def _mock_otel():
    """Inject mock opentelemetry modules before every test."""
    mocks = _build_otel_mocks()
    saved = {}
    for name, mod in mocks.items():
        saved[name] = sys.modules.get(name)
        sys.modules[name] = mod

    # Force reimport of otel module so it picks up the mocked packages
    mod_key = "fsm_llm.monitor.otel"
    saved_otel = sys.modules.pop(mod_key, None)

    yield mocks

    # Restore original state
    sys.modules.pop(mod_key, None)
    if saved_otel is not None:
        sys.modules[mod_key] = saved_otel
    for name, original in saved.items():
        if original is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = original


def _import_otel():
    """Import the otel module (must be called after fixture injects mocks)."""
    from fsm_llm.monitor.otel import OTELExporter

    return OTELExporter


def _make_event(event_type="conversation_start", conv_id="conv-1", **kwargs):
    from fsm_llm.monitor.definitions import MonitorEvent

    return MonitorEvent(
        event_type=event_type,
        conversation_id=conv_id,
        **kwargs,
    )


# =============================================================================
# Tests
# =============================================================================


class TestOTELEnableOrder:
    """F8 (monitor audit 1.5b): ``enable()`` takes the collector's
    ``record_event`` BEFORE it marks itself enabled, so a bad collector leaves
    the exporter disabled and without a collector."""


class TestOTELExporterDisable:
    def test_disable_restores_original(self):
        cls = _import_otel()
        exporter = cls()
        collector = MagicMock()
        original_fn = collector.record_event

        exporter.enable(collector)
        assert collector.record_event is not original_fn

        exporter.disable()
        assert collector.record_event is original_fn
        assert exporter.is_enabled is False


class TestOTELEventRouting:
    def _make_exporter_with_collector(self):
        cls = _import_otel()
        exporter = cls()
        collector = MagicMock()
        exporter.enable(collector)
        return exporter, collector

    def test_error_event_sets_span_status(self):
        exporter, _collector = self._make_exporter_with_collector()
        mock_span = MagicMock()
        exporter._conversation_spans["conv-1"] = mock_span

        event = _make_event("error", "conv-1", message="test error")
        exporter._route_event(event)

        mock_span.set_status.assert_called_once()

    def test_an_agent_cancelled_event_becomes_a_lifecycle_span(self):
        """F8 (monitor audit 1.5a): the agent's cancel event is exported like
        the workflow's, not dropped."""
        exporter, _collector = self._make_exporter_with_collector()
        exporter._tracer = MagicMock()

        exporter._route_event(_make_event("agent_cancelled", "conv-1"))

        calls = exporter._tracer.start_as_current_span.call_args_list
        assert [call.args[0] for call in calls] == ["lifecycle.agent_cancelled"]

    def test_unknown_event_type_ignored(self):
        exporter, _collector = self._make_exporter_with_collector()
        event = _make_event("unknown_event", "conv-1")
        exporter._route_event(event)  # Should not raise
