"""``StateExecutor``, the base class of what a state's kind does in Pass 1 of a turn, and its
async-first bases.
"""

from __future__ import annotations

from typing import Any

from fsm_llm.aio import aoffload, run_sync
from fsm_llm.core.definitions import (
    DataExtractionResponse,
    FSMError,
    FSMInstance,
    State,
)

from .call_records import commit_arrival, record_belongs
from .services import _PipelineServices


class StateExecutor:
    """What the turn pipeline calls for a state of one kind. Subclass it and register the
    instance.

    ``extract`` is the Pass-1 extraction of the instance's current state. ``pipeline`` is the
    calling ``MessagePipeline`` seen through ``_PipelineServices``: read the members listed
    there and nothing else. It must set ``instance.last_extraction_response`` to what it
    returns and take no snapshot of its own. ``after_transition`` is called once after a
    transition INTO a state of the kind (not for an agent-managed FSM).

    The async turn calls ``aextract`` and ``aafter_transition``. An executor with only the
    sync methods works in both modes (the default twin runs the sync one on a worker thread),
    with two limits. After a cancel that thread runs on and may still write into the
    conversation, so a cancel-safe executor overrides ``aextract``. A subclass of
    ``ConversationExecutor`` or ``LLMExecutor`` that overrides only a sync method is bypassed
    by the async turn: override the ``a`` twin too.
    """

    # The kind name this executor serves, read by the list form of ``executors=``. ``None``
    # is enough for an executor that is only ever given in a ``{kind_name: executor}`` mapping.
    kind: str | None = None

    # Whether the extracted data is passed through ``clean_context_keys`` before
    # it is committed (it drops None values and internal-prefixed keys).
    cleans_extracted: bool = True

    def extract(
        self,
        pipeline: _PipelineServices,
        instance: FSMInstance,
        user_message: str | None,
        conversation_id: str,
        state: State,
    ) -> DataExtractionResponse:
        name = type(self).__name__
        if type(self).aextract is not StateExecutor.aextract:
            raise NotImplementedError(
                f"{name} does not override extract: a sync converse needs extract "
                "(aextract serves async callers only)"
            )
        raise NotImplementedError(
            f"{name} overrides neither extract (sync callers) nor aextract (async callers): "
            "override one of them"
        )

    async def aextract(
        self,
        pipeline: _PipelineServices,
        instance: FSMInstance,
        user_message: str | None,
        conversation_id: str,
        state: State,
    ) -> DataExtractionResponse:
        """The async twin of ``extract``. The default runs ``extract`` on a worker thread in
        async mode, so an executor with only the sync method keeps working (a cancel returns
        at once and the thread runs on)."""
        # The default twin runs the sync ``extract`` through ``aoffload``: never abstract, never inline (blocks the loop), never ``acall`` (it finds itself).
        response: DataExtractionResponse = await aoffload(
            self.extract, pipeline, instance, user_message, conversation_id, state
        )
        return response

    def after_transition(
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
        return None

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
        """The async twin of ``after_transition``, with the same default as ``aextract``."""
        await aoffload(
            self.after_transition,
            pipeline,
            instance,
            user_message,
            conversation_id,
            extraction_response,
            previous_state,
            new_state,
        )


class AsyncExtractExecutor(StateExecutor):
    """A ``StateExecutor`` whose Pass 1 is its ``aextract``: ``extract`` is ``run_sync`` of it.

    A subclass with no ``aextract`` recurses (the default ``aextract`` runs ``extract``).
    ``ConversationExecutor`` keeps its own sync route and is not one.
    """

    def extract(
        self,
        pipeline: _PipelineServices,
        instance: FSMInstance,
        user_message: str | None,
        conversation_id: str,
        state: State,
    ) -> DataExtractionResponse:
        return run_sync(
            self.aextract(pipeline, instance, user_message, conversation_id, state)
        )


class AsyncExecutor(AsyncExtractExecutor):
    """``AsyncExtractExecutor`` that also has an ``aafter_transition`` body (``call``).

    The sync ``extract`` and ``after_transition`` are ``run_sync`` of the two async bodies. A
    subclass with no ``aafter_transition`` recurses.
    """

    def after_transition(
        self,
        pipeline: _PipelineServices,
        instance: FSMInstance,
        user_message: str | None,
        conversation_id: str,
        extraction_response: DataExtractionResponse,
        previous_state: str | None,
        new_state: State,
    ) -> None:
        run_sync(
            self.aafter_transition(
                pipeline,
                instance,
                user_message,
                conversation_id,
                extraction_response,
                previous_state,
                new_state,
            )
        )


class RecordExecutor(AsyncExecutor):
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
        commit_arrival(pipeline, instance, decided.extracted_data, new_state.id)
