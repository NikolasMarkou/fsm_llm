"""``StateExecutor``, the base class of what a state's kind does in Pass 1 of a turn, and its
two async-first bases.

The contract is the package docstring of ``fsm_llm.engine.kinds``.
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
    instance; the contract is the package docstring of ``fsm_llm.engine.kinds``.
    """

    # The kind name this executor serves, read by the list form of ``executors=``
    # (``check_executors``): a list entry is registered under it. ``None`` on the base class: an
    # executor that is only ever given in a ``{kind_name: executor}`` mapping needs no ``kind``.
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
        # DECISION plan-2026-11-19T193704-f150ec28/D-003
        # The default twin runs the SYNC ``extract`` through ``aoffload``. Do NOT make it
        # abstract (the custom executors of the suite override only ``extract``), do NOT run
        # ``extract`` inline in async mode (it would block the loop), and do NOT write it as
        # ``acall(self, "extract", ...)``: ``acall`` looks up ``aextract`` on ``self`` first,
        # which is this method. ``aafter_transition`` follows the same rule.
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

    Interface contract: a subclass defines ``aextract`` (the one body) and inherits the sync
    ``extract`` that drives it with no event loop. A subclass with no ``aextract`` recurses (the
    default ``aextract`` runs ``extract``). ``ConversationExecutor`` keeps its own sync route and
    is not one.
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

    Interface contract: a subclass defines ``aextract`` and ``aafter_transition``; the sync
    ``extract`` and ``after_transition`` are ``run_sync`` of them. A subclass with no
    ``aafter_transition`` recurses, like ``AsyncExtractExecutor`` without ``aextract``.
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

    Interface contract (``call``, ``parallel``, ``wait``): a subclass names the ``State`` field
    of its config in ``_field``, the start of the refusal of a state without it in ``_who``
    (``{}`` is the hook that was asked) and defines ``_decide``, which returns the record as
    extracted data and writes nothing. A record that belongs to the state is never decided again.
    """

    # Why False: the record is the one typed result of the state and is committed as is:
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
