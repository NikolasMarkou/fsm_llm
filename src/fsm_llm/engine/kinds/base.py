"""``StateExecutor``, the base class of what a state's kind does in Pass 1 of a turn, and
``RecordExecutor``, the base of the kinds whose state owns one result record.
"""

from __future__ import annotations

from typing import Any

from fsm_llm.core.definitions import (
    DataExtractionResponse,
    FSMError,
    FSMInstance,
    LLMResponseError,
    State,
)

from .call_records import record_belongs
from .services import _PipelineServices


class ModelCallFailed(Exception):
    """The model call of a form failed in a state that routes on its record.

    ``response`` holds the ``failed`` record to commit. ``error`` is what the turn raises,
    with nothing committed, when no transition takes that record.
    """

    def __init__(self, error: LLMResponseError, response: DataExtractionResponse):
        super().__init__(type(error).__name__)
        self.error = error
        self.response = response


class StateExecutor:
    """What the turn pipeline calls for a state of one kind.

    ``aextract`` is the Pass-1 extraction of the instance's current state. ``pipeline`` is the
    calling ``MessagePipeline`` seen through ``_PipelineServices``: read the members listed
    there and nothing else. It must set ``instance.last_extraction_response`` to what it
    returns and take no snapshot of its own. ``aafter_transition`` is called once after a
    transition INTO a state of the kind (not for an agent-managed FSM). A sync turn steps the
    same two bodies.
    """

    # Whether the extracted data is passed through ``clean_context_keys`` before
    # it is committed (it drops None values and internal-prefixed keys).
    cleans_extracted: bool = True

    async def aextract(
        self,
        pipeline: _PipelineServices,
        instance: FSMInstance,
        user_message: str | None,
        conversation_id: str,
        state: State,
    ) -> DataExtractionResponse:
        raise NotImplementedError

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
        """Nothing runs after a transition into this kind of state."""


class RecordExecutor(StateExecutor):
    """The Pass 1 and the arrival of a kind whose state owns one result record.

    For ``call``, ``parallel`` and ``wait``. A subclass names the ``State`` field of its
    config in ``_field`` and defines ``_decide``, which returns the record as extracted data,
    writes nothing and runs nothing. A record that belongs to the state (``record_belongs``)
    is never decided again.
    """

    # The record is the one typed result of the state and is committed as is:
    # ``clean_context_keys`` drops None values at every depth (``target: None`` and the
    # ``reason`` of a refusal are part of the shape).
    cleans_extracted = False
    _field: str
    _who: str

    def _decide(
        self,
        pipeline: _PipelineServices,
        instance: FSMInstance,
        conversation_id: str,
        state: State,
        config: Any,
    ) -> DataExtractionResponse:
        raise NotImplementedError

    def _config_of(self, state: State, hook: str) -> Any:
        config = getattr(state, self._field)
        if config is None:
            raise FSMError(
                f"{self._who.format(hook)} needs a state with a {self._field} config; "
                f"state '{state.id}' has none"
            )
        return config

    async def aextract(
        self,
        pipeline: _PipelineServices,
        instance: FSMInstance,
        user_message: str | None,
        conversation_id: str,
        state: State,
    ) -> DataExtractionResponse:
        config = self._config_of(state, "extract")
        if record_belongs(instance.context.data.get(config.result_key), state.id):
            response = DataExtractionResponse(extracted_data={}, confidence=1.0)
        else:
            response = self._decide(pipeline, instance, conversation_id, state, config)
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
        """Decide ON ARRIVAL: the record is written in the turn that enters the state, so the
        end-of-entry ``settle`` applies it in that turn (a call's child is pushed then and the
        user's next message goes to it)."""
        config = self._config_of(new_state, "after_transition")
        if record_belongs(instance.context.data.get(config.result_key), new_state.id):
            return
        decided = self._decide(pipeline, instance, conversation_id, new_state, config)
        instance.context.update(decided.extracted_data)
