"""``WaitExecutor``: the wait kind. Pass 1 decides, ``settle`` applies.

A state with ``State.wait`` stops the run until a NOTICE of its name arrives (``API.notify``). As
for the call kind (``call.py``), Pass 1 and the arrival only DECIDE: they write the ``running``
record ``{status, state, mode: wait}`` and read no notice (the inbox is the ``API``'s).
``settle_wait`` (``engine/api/notices.py``) takes a matching queued notice after the turn
committed.

A wait with a ``timeout_seconds`` carries ``deadline`` in its ``running`` record, a wall-clock
instant, so a snapshot and the event log keep it. ``now()`` is the one clock of a wait deadline
(tests bind ``time`` of this module). Nothing here watches the clock: ``settle_wait`` and the
``Runner`` ask, whenever the run is touched.
"""

from __future__ import annotations

import math
import time
from typing import Any

from fsm_llm.core.codes import Status
from fsm_llm.core.definitions import (
    DataExtractionResponse,
    FSMInstance,
    State,
    WaitStateConfig,
)
from fsm_llm.core.definitions.results import form_record

from .base import RecordExecutor
from .call_records import record_response
from .services import _PipelineServices

__all__ = ["WAIT_MODE", "WaitExecutor", "deadline_of", "expired"]

#: The ``mode`` of the ``running`` record of a wait state.
WAIT_MODE = "wait"


def now() -> float:
    """The wall clock a wait deadline is measured on (seconds since the epoch)."""
    return time.time()


def deadline_of(record: Any) -> float | None:
    """The ``deadline`` of a wait record: a finite number, else ``None`` (a record is evidence)."""
    value = record.get("deadline") if isinstance(record, dict) else None
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if math.isfinite(value) else None


def expired(deadline: float | None) -> bool:
    """True once ``now()`` reached *deadline* (``None``: never)."""
    return deadline is not None and now() >= deadline


class WaitExecutor(RecordExecutor):
    """The wait kind: Pass 1 writes the ``running`` record of the state, and nothing else."""

    kind = _field = "wait"
    _who = "WaitExecutor"

    def _decide(
        self,
        pipeline: _PipelineServices,
        instance: FSMInstance,
        conversation_id: str,
        state: State,
        config: WaitStateConfig,
    ) -> DataExtractionResponse:
        extra: dict[str, Any] = {}
        if config.timeout_seconds is not None:
            extra["deadline"] = now() + config.timeout_seconds
        record = form_record(state.id, Status.RUNNING, mode=WAIT_MODE, **extra)
        return record_response(config.result_key, record)
