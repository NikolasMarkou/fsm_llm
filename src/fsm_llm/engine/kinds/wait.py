"""``WaitExecutor``: the wait kind. Pass 1 decides, ``settle`` applies.

A state with ``State.wait`` stops the run until a NOTICE of its name arrives (``API.notify``). As
for the call and parallel kinds, Pass 1 (and the arrival in the state) only DECIDES: it writes the
handler-only ``running`` record ``{status, state, mode: wait}``, which rolls back with the turn,
and reads no notice (the inbox is the ``API``'s). ``settle`` (``engine/api/notices.py``,
``settle_wait``) takes a matching queued notice after the turn committed.

Interface contract: ``WAIT_MODE`` is the ``mode`` of the record. ``WaitExecutor`` skips a record
that belongs to the state (``record_belongs``, any status) and otherwise writes the running record
in Pass 1 and on arrival (``commit_arrival``), so the end settle of the turn that enters the state
can take a notice sent before it. No model call, no frame request; ``FSMError`` for a state with
no wait config.

The deadline of a wait with a ``timeout_seconds`` (plan b437dce8 step 7, D-003): the ``running``
record carries ``deadline``, a wall-clock instant (``now()`` plus the timeout), so a snapshot and
the event log keep it. ``now()`` is the one clock of a wait deadline (tests bind ``time`` of this
module); ``deadline_of(record)`` reads a record's deadline (a finite number or ``None``, never
trusted further than that) and ``expired(deadline)`` is True once ``now()`` reached it. Nothing
here watches the clock: ``settle_wait`` and the ``Runner`` ask, whenever the run is touched.
"""

from __future__ import annotations

import math
import time
from typing import Any

from fsm_llm.core.codes import Status
from fsm_llm.core.definitions import (
    DataExtractionResponse,
    FSMError,
    FSMInstance,
    State,
    WaitStateConfig,
)
from fsm_llm.core.definitions.results import form_record

from .base import AsyncExecutor
from .call_records import commit_arrival, record_belongs, record_response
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


class WaitExecutor(AsyncExecutor):
    """The wait kind: Pass 1 writes the ``running`` record of the state, and nothing else."""

    # Why False: the record is the one typed result of the state, committed as is (see CallExecutor).
    cleans_extracted = False
    kind = "wait"

    async def aextract(
        self,
        pipeline: _PipelineServices,
        instance: FSMInstance,
        user_message: str | None,
        conversation_id: str,
        state: State,
    ) -> DataExtractionResponse:
        config = _config_of(state)
        if record_belongs(instance.context.data.get(config.result_key), state.id):
            response = DataExtractionResponse(extracted_data={}, confidence=1.0)
        else:
            response = _running(state.id, config)
        instance.last_extraction_response = response
        return response

    async def aafter_transition(
        self,
        pipeline: _PipelineServices,
        instance: FSMInstance,
        user_message: str | None,
        conversation_id: str,
        extraction_response: DataExtractionResponse,
        previous_state: str | None,
        new_state: State,
    ) -> None:
        """Decide ON ARRIVAL, as ``CallExecutor`` does (see the module docstring)."""
        config = _config_of(new_state)
        if record_belongs(instance.context.data.get(config.result_key), new_state.id):
            return
        decided = _running(new_state.id, config)
        commit_arrival(pipeline, instance, decided.extracted_data, new_state.id)


def _config_of(state: State) -> WaitStateConfig:
    if state.wait is None:
        raise FSMError(
            f"WaitExecutor needs a state with a wait config; state '{state.id}' has none"
        )
    return state.wait


def _running(state_id: str, config: WaitStateConfig) -> DataExtractionResponse:
    """The ``running`` record of the state, as the one extracted key."""
    extra: dict[str, Any] = {}
    if config.timeout_seconds is not None:
        extra["deadline"] = now() + config.timeout_seconds
    record = form_record(state_id, Status.RUNNING, mode=WAIT_MODE, **extra)
    return record_response(config.result_key, record)
