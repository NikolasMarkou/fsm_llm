"""
OpenTelemetry (OTEL) Observability Adapter.

Wraps EventCollector events into OTEL spans and metrics using the adapter
pattern. Does not modify the existing EventCollector — observes its events
and exports them to OTEL-compatible backends (Jaeger, Datadog, Langfuse, etc.).
"""

from __future__ import annotations

import threading
from typing import Any

from fsm_llm.logging import logger

from .constants import (
    EVENT_AGENT_CANCELLED,
    EVENT_AGENT_COMPLETED,
    EVENT_AGENT_FAILED,
    EVENT_AGENT_STARTED,
    EVENT_CONVERSATION_END,
    EVENT_CONVERSATION_START,
    EVENT_ERROR,
    EVENT_POST_PROCESSING,
    EVENT_PRE_PROCESSING,
    EVENT_STATE_TRANSITION,
    EVENT_WORKFLOW_ADVANCED,
    EVENT_WORKFLOW_CANCELLED,
    EVENT_WORKFLOW_COMPLETED,
    EVENT_WORKFLOW_EVENT_DELIVERED,
    EVENT_WORKFLOW_FAILED,
    EVENT_WORKFLOW_STARTED,
    MAX_ERROR_TEXT,
    MAX_OPEN_CONVERSATION_SPANS,
)
from .definitions import MonitorEvent

try:
    from opentelemetry import trace
    from opentelemetry.context import Context
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import (
        BatchSpanProcessor,
        ConsoleSpanExporter,
    )
    from opentelemetry.trace import StatusCode

    _HAS_OTEL = True
except ImportError:
    _HAS_OTEL = False

# ``Context()`` is an empty OTEL context: a span without a conversation parent
# starts from it instead of attaching to whatever span is current in this thread.


def _error_text(message: str) -> str:
    """First line of an error message, truncated (provider errors can echo
    request details)."""
    first = (message or "").splitlines()[0] if message else ""
    return first[:MAX_ERROR_TEXT]


def _add_role(attrs: dict[str, Any], data: dict[str, Any]) -> None:
    """Add ``fsm_llm.role`` (the role NAME, a plain identifier) when the event carries one."""
    role = data.get("role")
    if isinstance(role, str) and role:
        attrs["fsm_llm.role"] = role


def _require_otel() -> None:
    if not _HAS_OTEL:
        raise ImportError(
            "OTEL support requires opentelemetry packages. "
            'Install it with: pip install "llm-fsm[otel]" or '
            "pip install opentelemetry-api opentelemetry-sdk"
        )


class OTELExporter:
    """Exports EventCollector events to OpenTelemetry spans and metrics.

    Wraps the existing monitoring infrastructure without modifying it.
    Events are converted to spans with appropriate attributes.

    Example::

        from fsm_llm.monitor import EventCollector
        from fsm_llm.monitor.otel import OTELExporter

        collector = EventCollector()
        otel = OTELExporter(service_name="my-chatbot")
        otel.enable(collector)

        # Events recorded by the collector are now also exported as OTEL spans
    """

    def __init__(
        self,
        service_name: str = "fsm-llm",
        exporter: Any | None = None,
    ) -> None:
        _require_otel()
        self._service_name = service_name
        self._enabled = False
        self._collector = None

        # Set up tracer
        provider = TracerProvider()
        if exporter is not None:
            provider.add_span_processor(BatchSpanProcessor(exporter))
        else:
            provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
        # Use this provider directly rather than registering it as the process
        # GLOBAL tracer provider. Constructing an OTELExporter must not hijack
        # the host application's OpenTelemetry configuration.
        # (plan_2026-05-29_0c00a594 finding otel F-01)
        self._tracer = provider.get_tracer(service_name)
        self._provider = provider

        # Active spans by conversation_id (protected by _spans_lock)
        self._conversation_spans: dict[str, Any] = {}
        self._spans_lock = threading.Lock()
        # Guards enable/disable state transitions (the record_event swap).
        self._state_lock = threading.Lock()

        # Original record_event method (stored on enable, restored on disable)
        self._original_record_event: Any = None
        self._wrapper: Any = None

        logger.info(f"OTELExporter initialized for service '{service_name}'")

    def enable(self, collector: Any) -> None:
        """Enable OTEL export for an EventCollector.

        Wraps the collector's record_event method to also emit OTEL spans.
        Calling enable() multiple times on the same collector is safe — the
        original method is stored only once and previous wrapping is replaced.
        """
        _require_otel()
        with self._state_lock:
            if self._enabled and self._collector is collector:
                return  # Already enabled on this collector
            if self._enabled:
                self._disable_locked()  # Disable previous collector first

            # Store the original method before wrapping; a collector without
            # one raises here, with the exporter still disabled.
            original_record = collector.record_event
            self._collector = collector
            self._enabled = True
            self._original_record_event = original_record

            # NOTE: This closure captures a strong reference to `self` (the
            # OTELExporter), preventing garbage collection in CPython. Callers
            # must keep a strong reference to the OTELExporter instance; otherwise,
            # under non-CPython runtimes without reference-counting GC, the next
            # event call would invoke a dead method reference.
            def wrapped_record(event: MonitorEvent) -> None:
                original_record(event)
                # A wrapper that another exporter or a later enable() has
                # superseded stays a pass-through, else a re-enable exports
                # every event twice.
                if self._wrapper is wrapped_record:
                    self._export_event(event)

            self._wrapper = wrapped_record
            collector.record_event = wrapped_record
        logger.info("OTEL export enabled")

    def disable(self) -> None:
        """Disable OTEL export and restore the original record_event method."""
        with self._state_lock:
            self._disable_locked()
        logger.info("OTEL export disabled")

    def _disable_locked(self) -> None:
        """Disable export. Caller must hold ``self._state_lock``."""
        self._enabled = False
        # Restore the original record_event on the collector, but only if our
        # wrapper is still the outermost one: if another exporter wrapped us
        # since, restoring would silently drop its wrapper. Ours stays in the
        # chain as a pass-through (``_enabled`` is False).
        if (
            self._collector is not None
            and self._original_record_event is not None
            and getattr(self._collector, "record_event", None) is self._wrapper
        ):
            self._collector.record_event = self._original_record_event
        self._original_record_event = None
        self._wrapper = None
        self._collector = None
        # End any active conversation spans
        with self._spans_lock:
            for _conv_id, span in list(self._conversation_spans.items()):
                span.end()
            self._conversation_spans.clear()

    def shutdown(self) -> None:
        """Shutdown the OTEL provider, flushing pending spans."""
        self.disable()
        self._provider.shutdown()

    def _export_event(self, event: MonitorEvent) -> None:
        """Convert a MonitorEvent to OTEL spans."""
        if not self._enabled:
            return

        try:
            self._route_event(event)
        except Exception as e:
            logger.debug(f"OTEL export error (non-fatal): {e}")

    def _route_event(self, event: MonitorEvent) -> None:
        """Route event to the appropriate span handler."""
        event_type = event.event_type

        if event_type == EVENT_CONVERSATION_START:
            self._on_conversation_start(event)
        elif event_type == EVENT_CONVERSATION_END:
            self._on_conversation_end(event)
        elif event_type == EVENT_STATE_TRANSITION:
            self._on_state_transition(event)
        elif event_type == EVENT_PRE_PROCESSING:
            self._on_processing(event, EVENT_PRE_PROCESSING)
        elif event_type == EVENT_POST_PROCESSING:
            self._on_processing(event, EVENT_POST_PROCESSING)
        elif event_type == EVENT_ERROR:
            self._on_error(event)
        elif event_type in (
            EVENT_AGENT_STARTED,
            EVENT_AGENT_CANCELLED,
            EVENT_AGENT_COMPLETED,
            EVENT_AGENT_FAILED,
            EVENT_WORKFLOW_STARTED,
            EVENT_WORKFLOW_ADVANCED,
            EVENT_WORKFLOW_EVENT_DELIVERED,
            EVENT_WORKFLOW_COMPLETED,
            EVENT_WORKFLOW_FAILED,
            EVENT_WORKFLOW_CANCELLED,
        ):
            self._on_lifecycle_event(event)

    def _on_conversation_start(self, event: MonitorEvent) -> None:
        """Start a conversation-level span.

        Span names are fixed ("conversation", "transition", ...); ids go in
        attributes, so backends do not see one span name per conversation.
        """
        conv_id = event.conversation_id or "unknown"
        span = self._tracer.start_span(
            "conversation",
            context=Context(),
            attributes={
                "fsm_llm.conversation_id": conv_id,
                "fsm_llm.event_type": event.event_type,
                "fsm_llm.service": self._service_name,
            },
        )
        evicted = []
        with self._spans_lock:
            if not self._enabled:
                # disable() ran meanwhile: do not leak an unowned span.
                evicted.append(span)
            else:
                previous = self._conversation_spans.pop(conv_id, None)
                if previous is not None:
                    evicted.append(previous)
                self._conversation_spans[conv_id] = span
                while len(self._conversation_spans) > MAX_OPEN_CONVERSATION_SPANS:
                    oldest = next(iter(self._conversation_spans))
                    evicted.append(self._conversation_spans.pop(oldest))
        for stale in evicted:
            stale.end()

    def _on_conversation_end(self, event: MonitorEvent) -> None:
        """End the conversation-level span."""
        conv_id = event.conversation_id or "unknown"
        with self._spans_lock:
            span = self._conversation_spans.pop(conv_id, None)
        if span:
            span.set_attribute("fsm_llm.final_state", event.data.get("state", ""))
            span.end()

    def _on_state_transition(self, event: MonitorEvent) -> None:
        """Record a state transition as a child span."""
        conv_id = event.conversation_id or "unknown"
        attrs: dict[str, Any] = {
            "fsm_llm.conversation_id": conv_id,
            "fsm_llm.source_state": event.source_state or "",
            "fsm_llm.target_state": event.target_state or "",
            "fsm_llm.event_type": "state_transition",
        }
        _add_role(attrs, event.data)
        # Hold the lock across child-span creation so a concurrent
        # _on_conversation_end cannot end() the parent between read and use.
        with self._spans_lock:
            parent = self._conversation_spans.get(conv_id)
            ctx = trace.set_span_in_context(parent) if parent else Context()
            with self._tracer.start_as_current_span(
                "transition",
                context=ctx,
                attributes=attrs,
            ):
                pass  # Span auto-ends on context exit

    def _on_processing(self, event: MonitorEvent, phase: str) -> None:
        """Record a processing event as a span."""
        conv_id = event.conversation_id or "unknown"
        attrs: dict[str, Any] = {
            "fsm_llm.conversation_id": conv_id,
            "fsm_llm.event_type": phase,
        }
        # Optional LLM attributes (set when an event carries them); a bad
        # value skips that attribute instead of dropping the span.
        data = event.data
        for key, attr, cast in (
            ("model", "fsm_llm.model", str),
            ("tokens", "fsm_llm.tokens", int),
            ("latency_ms", "fsm_llm.latency_ms", float),
        ):
            if key in data:
                try:
                    attrs[attr] = cast(data[key])
                except (TypeError, ValueError):
                    pass
        _add_role(attrs, data)

        # Hold the lock across child-span creation so a concurrent
        # _on_conversation_end cannot end() the parent between read and use.
        with self._spans_lock:
            parent = self._conversation_spans.get(conv_id)
            ctx = trace.set_span_in_context(parent) if parent else Context()
            with self._tracer.start_as_current_span(
                f"processing.{phase}",
                context=ctx,
                attributes=attrs,
            ):
                pass

    def _on_error(self, event: MonitorEvent) -> None:
        """Record an error event."""
        conv_id = event.conversation_id or "unknown"
        # Set status/attribute under the lock so a concurrent
        # _on_conversation_end cannot end() the parent between read and use.
        with self._spans_lock:
            parent = self._conversation_spans.get(conv_id)
            if parent:
                text = _error_text(event.message)
                parent.set_status(StatusCode.ERROR, text)
                parent.set_attribute("fsm_llm.error", text)

    def _on_lifecycle_event(self, event: MonitorEvent) -> None:
        """Record agent/workflow lifecycle events."""
        # Only ids (instance, run, step) and the event type: messages can carry
        # agent task text or provider error text, and the event type of a
        # delivered workflow event is caller text.
        attrs: dict[str, Any] = {
            "fsm_llm.event_type": event.event_type,
            "fsm_llm.conversation_id": event.conversation_id or "",
        }
        for key in ("instance_id", "workflow_instance_id", "step_id"):
            value = event.data.get(key)
            if isinstance(value, str) and value:
                attrs[f"fsm_llm.{key}"] = value
        with self._tracer.start_as_current_span(
            f"lifecycle.{event.event_type}",
            context=Context(),
            attributes=attrs,
        ):
            pass

    @property
    def is_enabled(self) -> bool:
        """Check if OTEL export is enabled."""
        return self._enabled

    @property
    def active_conversations(self) -> list[str]:
        """Return conversation IDs with active spans."""
        with self._spans_lock:
            return list(self._conversation_spans.keys())
