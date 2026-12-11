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
"""

from __future__ import annotations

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

__all__ = ["WAIT_MODE", "WaitExecutor"]

#: The ``mode`` of the ``running`` record of a wait state.
WAIT_MODE = "wait"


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
    record = form_record(state_id, Status.RUNNING, mode=WAIT_MODE)
    return record_response(config.result_key, record)
